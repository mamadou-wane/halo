"""Modular fused LoRA linear fast path: vectorized 4-wide stateless Philox dropout (zero bool-mask HBM traffic),
in-place ``addmm_`` epilogue for ``lora_B * scaling + base``, bottleneck ``[M, R]`` scaling in backward, and fused
in-place stateless Philox ``dx += dropout_bwd(dh @ A)``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_BLOCK4 = 1024
_U32_SCALE = 4294967296.0


def uses_fused_lora() -> bool:
    return env_flag("HALO_FUSED_LORA", True)


@triton.jit
def _philox4x_keep(seed, offs4, p_thresh_f32, BLOCK4: tl.constexpr):
    """4-wide Philox4x32-10 keep mask for indices ``[offs4*4 .. offs4*4 + 3]``, packed into ``[BLOCK4 * 4]``."""
    r0, r1, r2, r3 = tl.randint4x(seed, offs4.to(tl.uint32), n_rounds=10)
    k0 = r0.to(tl.uint32).to(tl.float32) >= p_thresh_f32
    k1 = r1.to(tl.uint32).to(tl.float32) >= p_thresh_f32
    k2 = r2.to(tl.uint32).to(tl.float32) >= p_thresh_f32
    k3 = r3.to(tl.uint32).to(tl.float32) >= p_thresh_f32
    return tl.reshape(tl.join(tl.join(k0, k1), tl.join(k2, k3)), [BLOCK4 * 4])


@triton.jit(do_not_specialize=["n_elems", "p_thresh_f32", "inv_keep", "seed"])
def _philox4x_dropout_fwd_kernel(x_ptr, out_ptr, n_elems, p_thresh_f32, inv_keep, seed, BLOCK4: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs4 = pid * BLOCK4 + tl.arange(0, BLOCK4)
    keep = _philox4x_keep(seed, offs4, p_thresh_f32, BLOCK4)
    offs = pid * (BLOCK4 * 4) + tl.arange(0, BLOCK4 * 4)
    m = offs < n_elems
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, tl.where(keep, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype), mask=m)


@triton.jit(do_not_specialize=["n_elems", "p_thresh_f32", "inv_keep", "seed"])
def _philox4x_masked_add_kernel(dx_ptr, dxl_ptr, n_elems, p_thresh_f32, inv_keep, seed, BLOCK4: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs4 = pid * BLOCK4 + tl.arange(0, BLOCK4)
    keep = _philox4x_keep(seed, offs4, p_thresh_f32, BLOCK4)
    offs = pid * (BLOCK4 * 4) + tl.arange(0, BLOCK4 * 4)
    m = offs < n_elems
    dx = tl.load(dx_ptr + offs, mask=m, other=0.0)
    dxl = tl.load(dxl_ptr + offs, mask=m, other=0.0)
    out = dx.to(tl.float32) + tl.where(keep, dxl.to(tl.float32) * inv_keep, 0.0)
    tl.store(dx_ptr + offs, out.to(dx.dtype), mask=m)


def _philox_dropout_fwd(x2d: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    out = torch.empty_like(x2d)
    n_elems = x2d.numel()
    if n_elems > 0:
        grid = (triton.cdiv(triton.cdiv(n_elems, 4), _BLOCK4),)
        _philox4x_dropout_fwd_kernel[grid](
            x2d, out, n_elems, float(p * _U32_SCALE), float(1.0 / (1.0 - p)), int(seed), BLOCK4=_BLOCK4, num_warps=8
        )
    return out


def _philox_masked_add_(dx: torch.Tensor, dxl: torch.Tensor, p: float, seed: int) -> None:
    n_elems = dx.numel()
    if n_elems > 0:
        grid = (triton.cdiv(triton.cdiv(n_elems, 4), _BLOCK4),)
        _philox4x_masked_add_kernel[grid](
            dx, dxl, n_elems, float(p * _U32_SCALE), float(1.0 / (1.0 - p)), int(seed), BLOCK4=_BLOCK4, num_warps=8
        )


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        base_b: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
    ) -> torch.Tensor:
        shape = x.shape
        K = shape[-1]
        N = base_w.shape[0]
        x2d = x.reshape(-1, K)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = x2d.shape[0]
        if M == 0:
            out = torch.empty((0, N), device=x.device, dtype=x.dtype)
            x_drop = x2d
            h = torch.empty((0, lora_a.shape[0]), device=x.device, dtype=x.dtype)
            seed = 0
        else:
            out = torch.addmm(base_b, x2d, base_w.t()) if base_b is not None else torch.mm(x2d, base_w.t())
            if dropout_p > 0.0:
                seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
                x_drop = _philox_dropout_fwd(x2d, dropout_p, seed)
            else:
                seed = 0
                x_drop = x2d
            h = torch.mm(x_drop, lora_a.t())
            out.addmm_(h, lora_b.t(), beta=1.0, alpha=float(scaling))
        need_w = base_w.requires_grad
        ctx.save_for_backward(x2d if need_w else None, x_drop, base_w, lora_a, lora_b, h)
        ctx.meta = (shape, float(scaling), float(dropout_p), seed, base_b is not None)
        return out.view(*shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d_orig, x_drop, base_w, lora_a, lora_b, h = ctx.saved_tensors
        shape, scaling, dropout_p, seed, has_bias = ctx.meta
        N, K = base_w.shape
        M = x_drop.shape[0]
        dout = grad_out.reshape(-1, N)
        if not dout.is_contiguous():
            dout = dout.contiguous()
        need_x, need_w, need_b, need_a, need_lb = ctx.needs_input_grad[:5]
        dx = dw = db = da = dlb = None
        if M == 0:
            if need_x:
                dx = torch.empty((0, K), device=x_drop.device, dtype=x_drop.dtype)
            if need_w:
                dw = torch.zeros_like(base_w)
            if has_bias and need_b:
                db = torch.zeros((N,), device=x_drop.device, dtype=x_drop.dtype)
            if need_a:
                da = torch.zeros_like(lora_a)
            if need_lb:
                dlb = torch.zeros_like(lora_b)
        else:
            if need_lb:
                dlb = torch.mm(dout.t(), h * scaling)
            dh = None
            if need_a or need_x:
                dh = torch.mm(dout, lora_b)
                dh.mul_(scaling)
            if need_a:
                da = torch.mm(dh.t(), x_drop)
            if need_x:
                dx = torch.mm(dout, base_w)
                if dropout_p > 0.0:
                    dxl = torch.mm(dh, lora_a)
                    _philox_masked_add_(dx, dxl, dropout_p, seed)
                else:
                    dx.addmm_(dh, lora_a, beta=1.0, alpha=1.0)
            if need_w:
                dw = torch.mm(dout.t(), x2d_orig)
            if has_bias and need_b:
                db = dout.sum(dim=0)
        return (dx.view(shape) if dx is not None else None), dw, db, da, dlb, None, None


def fused_lora_linear(
    x: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
) -> torch.Tensor:
    return _FusedLoraLinear.apply(x, base_w, base_b, lora_a, lora_b, float(scaling), float(dropout_p))


def warm_fused_lora_kernels(*, device: torch.device, dtype: torch.dtype) -> None:
    """Precompile the two 1D Philox dropout-LoRA binaries (shape-invariant across all M, K, N, R)."""
    if not uses_fused_lora() or device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return
    x = torch.randn((4, 16), device=device, dtype=dtype, requires_grad=True)
    bw = torch.randn((16, 16), device=device, dtype=dtype)
    la = torch.randn((8, 16), device=device, dtype=dtype, requires_grad=True)
    lb = torch.zeros((16, 8), device=device, dtype=dtype, requires_grad=True)
    fused_lora_linear(x, bw, None, la, lb, 2.0, 0.05).sum().backward()
