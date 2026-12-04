"""Triton kernels for Gemma 4's decoder-layer sandwich RMSNorms and residual merges.

Provides ``gemma4_rmsnorm``, ``gemma4_post_attn_split_pre_ffn``, and ``gemma4_post_ffn_sandwich`` with persistent
atomic-free ``dX``/``dW`` backward passes to reduce HBM traffic and activation memory across each MoE block."""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_sm_counts: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 8
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_counts.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_counts[idx] = count
    return count


def _device_ctx(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _ensure_last_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _num_warps_for_block(block_h: int, *, heavy: bool = False) -> int:
    if block_h <= 256:
        return 4
    if block_h <= 1024:
        return 8 if heavy else 4
    if block_h <= 2048:
        return 8
    return 16


@triton.jit
def _gemma4_rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    stride_xr,
    stride_or,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    valid = offs < HIDDEN

    x = tl.load(x_ptr + row * stride_xr + offs, mask=valid, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x * x, axis=0), HIDDEN) + eps))
    tl.store(rstd_ptr + row, rstd)
    y = (x * rstd) * w
    tl.store(out_ptr + row * stride_or + offs, y.to(out_ptr.dtype.element_ty), mask=valid)


@triton.jit(do_not_specialize=["num_rows", "num_programs"])
def _gemma4_rmsnorm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    stride_gr,
    stride_xr,
    stride_dxr,
    num_rows,
    num_programs,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    valid = offs < HIDDEN

    w = tl.load(w_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    inv_h = 1.0 / HIDDEN
    dx_dtype = dx_ptr.dtype.element_ty

    row = pid
    while row < num_rows:
        dy = tl.load(dy_ptr + row * stride_gr + offs, mask=valid, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        n = tl.load(x_ptr + row * stride_xr + offs, mask=valid, other=0.0).to(tl.float32) * rstd

        if COMPUTE_DW:
            dw_acc += dy * n

        g = dy * w
        dot = tl.sum(g * n, axis=0) * inv_h
        dx = (g - n * dot) * rstd
        tl.store(dx_ptr + row * stride_dxr + offs, dx.to(dx_dtype), mask=valid)
        row += num_programs

    if COMPUTE_DW:
        tl.store(partial_dw_ptr + pid * HIDDEN + offs, dw_acc, mask=valid)


@triton.jit
def _post_attn_split_pre_ffn_fwd_kernel(
    res_ptr,
    attn_ptr,
    w_pa_ptr,
    w_ff1_ptr,
    w_ff2_ptr,
    w_r_ptr,
    res2_ptr,
    h_mlp_ptr,
    h_moe_ptr,
    h_router_ptr,
    rstd_attn_ptr,
    rstd_res2_ptr,
    stride_res,
    stride_attn,
    stride_out,
    router_root_size,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    valid = offs < HIDDEN
    out_dtype = res2_ptr.dtype.element_ty

    res = tl.load(res_ptr + row * stride_res + offs, mask=valid, other=0.0).to(tl.float32)
    attn = tl.load(attn_ptr + row * stride_attn + offs, mask=valid, other=0.0).to(tl.float32)
    w_pa = tl.load(w_pa_ptr + offs, mask=valid, other=0.0).to(tl.float32)

    rstd_a = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(attn * attn, axis=0), HIDDEN) + eps))
    tl.store(rstd_attn_ptr + row, rstd_a)

    # Match stock intermediate out_dtype roundings: post_attention_layernorm(attn), then residual + normed.
    pa_val = ((attn * rstd_a) * w_pa).to(out_dtype).to(tl.float32)
    res2_val = (res + pa_val).to(out_dtype)
    row_off = row * stride_out
    tl.store(res2_ptr + row_off + offs, res2_val, mask=valid)

    res2_f = res2_val.to(tl.float32)
    rstd_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(res2_f * res2_f, axis=0), HIDDEN) + eps))
    tl.store(rstd_res2_ptr + row, rstd_r)

    n_res2 = res2_f * rstd_r
    w_ff1 = tl.load(w_ff1_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    tl.store(h_mlp_ptr + row_off + offs, (n_res2 * w_ff1).to(out_dtype), mask=valid)
    w_ff2 = tl.load(w_ff2_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    tl.store(h_moe_ptr + row_off + offs, (n_res2 * w_ff2).to(out_dtype), mask=valid)
    w_r = tl.load(w_r_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    # Match stock Gemma4TextRouter's three out_dtype roundings (norm -> *scale -> *router_root_size).
    n_r_q = n_res2.to(out_dtype).to(tl.float32)
    ns_q = (n_r_q * w_r).to(out_dtype).to(tl.float32)
    h_r_q = (ns_q * router_root_size).to(out_dtype)
    tl.store(h_router_ptr + row_off + offs, h_r_q, mask=valid)


@triton.jit(do_not_specialize=["num_rows", "num_programs"])
def _post_attn_split_pre_ffn_bwd_kernel(
    d_res2_ptr,
    d_mlp_ptr,
    d_moe_ptr,
    d_router_ptr,
    attn_ptr,
    res2_ptr,
    rstd_attn_ptr,
    rstd_res2_ptr,
    w_pa_ptr,
    w_ff1_ptr,
    w_ff2_ptr,
    w_r_ptr,
    d_res_out_ptr,
    d_attn_out_ptr,
    partial_dw_ptr,
    stride_dr2,
    stride_dmlp,
    stride_dmoe,
    stride_drouter,
    stride_attn,
    stride_res2,
    stride_dres_out,
    stride_dattn_out,
    num_rows,
    num_programs,
    router_root_size,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_D_RES2: tl.constexpr,
    HAS_D_MLP: tl.constexpr,
    HAS_D_MOE: tl.constexpr,
    HAS_D_ROUTER: tl.constexpr,
    COMPUTE_DW_PA: tl.constexpr,
    COMPUTE_DW_FF1: tl.constexpr,
    COMPUTE_DW_FF2: tl.constexpr,
    COMPUTE_DW_R: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    valid = offs < HIDDEN
    inv_h = 1.0 / HIDDEN

    # Reload the 5.6 KB weight vectors from L1 inside the loop and compute RMSNorm bwd in normalized n = x * rstd form
    # so 4x BLOCK_H=4096 accumulators fit under SM103's 128-reg cap with 0 spills and no rstd^2 overflow.
    dw_pa_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw_ff1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw_ff2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw_r_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row = pid
    while row < num_rows:
        if HAS_D_MLP or HAS_D_MOE or HAS_D_ROUTER:
            rstd_r = tl.load(rstd_res2_ptr + row)
            n_res2 = tl.load(res2_ptr + row * stride_res2 + offs, mask=valid, other=0.0).to(tl.float32) * rstd_r

            g_pre = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if HAS_D_MLP:
                d_mlp = tl.load(d_mlp_ptr + row * stride_dmlp + offs, mask=valid, other=0.0).to(tl.float32)
                if COMPUTE_DW_FF1:
                    dw_ff1_acc += d_mlp * n_res2
                w_ff1 = tl.load(w_ff1_ptr + offs, mask=valid, other=0.0).to(tl.float32)
                g_pre += d_mlp * w_ff1
            if HAS_D_MOE:
                d_moe = tl.load(d_moe_ptr + row * stride_dmoe + offs, mask=valid, other=0.0).to(tl.float32)
                if COMPUTE_DW_FF2:
                    dw_ff2_acc += d_moe * n_res2
                w_ff2 = tl.load(w_ff2_ptr + offs, mask=valid, other=0.0).to(tl.float32)
                g_pre += d_moe * w_ff2
            if HAS_D_ROUTER:
                d_router = tl.load(d_router_ptr + row * stride_drouter + offs, mask=valid, other=0.0).to(tl.float32)
                if COMPUTE_DW_R:
                    dw_r_acc += d_router * n_res2
                w_r_eff = tl.load(w_r_ptr + offs, mask=valid, other=0.0).to(tl.float32) * router_root_size
                g_pre += d_router * w_r_eff

            dot_pre = tl.sum(g_pre * n_res2, axis=0) * inv_h
            d_res2_tot = (g_pre - n_res2 * dot_pre) * rstd_r
        else:
            d_res2_tot = tl.zeros((BLOCK_H,), dtype=tl.float32)

        if HAS_D_RES2:
            d_res2_tot += tl.load(d_res2_ptr + row * stride_dr2 + offs, mask=valid, other=0.0).to(tl.float32)

        tl.store(
            d_res_out_ptr + row * stride_dres_out + offs,
            d_res2_tot.to(d_res_out_ptr.dtype.element_ty),
            mask=valid,
        )

        rstd_a = tl.load(rstd_attn_ptr + row)
        n_attn = tl.load(attn_ptr + row * stride_attn + offs, mask=valid, other=0.0).to(tl.float32) * rstd_a
        if COMPUTE_DW_PA:
            dw_pa_acc += d_res2_tot * n_attn

        w_pa = tl.load(w_pa_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        g_attn = d_res2_tot * w_pa
        dot_a = tl.sum(g_attn * n_attn, axis=0) * inv_h
        d_attn = (g_attn - n_attn * dot_a) * rstd_a
        tl.store(
            d_attn_out_ptr + row * stride_dattn_out + offs,
            d_attn.to(d_attn_out_ptr.dtype.element_ty),
            mask=valid,
        )

        row += num_programs

    base = pid * (4 * HIDDEN)
    if COMPUTE_DW_PA:
        tl.store(partial_dw_ptr + base + offs, dw_pa_acc, mask=valid)
    if COMPUTE_DW_FF1:
        tl.store(partial_dw_ptr + base + HIDDEN + offs, dw_ff1_acc, mask=valid)
    if COMPUTE_DW_FF2:
        tl.store(partial_dw_ptr + base + 2 * HIDDEN + offs, dw_ff2_acc, mask=valid)
    if COMPUTE_DW_R:
        tl.store(partial_dw_ptr + base + 3 * HIDDEN + offs, dw_r_acc * router_root_size, mask=valid)


@triton.jit
def _post_ffn_sandwich_fwd_kernel(
    res2_ptr,
    mlp_ptr,
    moe_ptr,
    w_ff1_ptr,
    w_ff2_ptr,
    w_ff_ptr,
    layer_scalar_ptr,
    out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstdc_ptr,
    stride_res2,
    stride_mlp,
    stride_moe,
    stride_out,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    valid = offs < HIDDEN
    out_dtype = out_ptr.dtype.element_ty

    mlp = tl.load(mlp_ptr + row * stride_mlp + offs, mask=valid, other=0.0).to(tl.float32)
    w_ff1 = tl.load(w_ff1_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    r1 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(mlp * mlp, axis=0), HIDDEN) + eps))
    tl.store(rstd1_ptr + row, r1)
    h1 = ((mlp * r1) * w_ff1).to(out_dtype).to(tl.float32)

    moe = tl.load(moe_ptr + row * stride_moe + offs, mask=valid, other=0.0).to(tl.float32)
    w_ff2 = tl.load(w_ff2_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    r2 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(moe * moe, axis=0), HIDDEN) + eps))
    tl.store(rstd2_ptr + row, r2)
    h2 = ((moe * r2) * w_ff2).to(out_dtype).to(tl.float32)

    comb = (h1 + h2).to(out_dtype).to(tl.float32)
    rc = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(comb * comb, axis=0), HIDDEN) + eps))
    tl.store(rstdc_ptr + row, rc)

    w_ff = tl.load(w_ff_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    res2 = tl.load(res2_ptr + row * stride_res2 + offs, mask=valid, other=0.0).to(tl.float32)
    lscale = tl.load(layer_scalar_ptr).to(tl.float32)

    hp = ((comb * rc) * w_ff).to(out_dtype).to(tl.float32)
    hs = (res2 + hp).to(out_dtype).to(tl.float32)
    out = (hs * lscale).to(out_dtype)
    tl.store(out_ptr + row * stride_out + offs, out, mask=valid)


@triton.jit(do_not_specialize=["num_rows", "num_programs"])
def _post_ffn_sandwich_bwd_kernel(
    d_out_ptr,
    mlp_ptr,
    moe_ptr,
    rstd1_ptr,
    rstd2_ptr,
    rstdc_ptr,
    w_ff1_ptr,
    w_ff2_ptr,
    w_ff_ptr,
    layer_scalar_ptr,
    d_res2_out_ptr,
    d_mlp_out_ptr,
    d_moe_out_ptr,
    partial_dw_ptr,
    stride_dout,
    stride_mlp,
    stride_moe,
    stride_dres2,
    stride_dmlp,
    stride_dmoe,
    num_rows,
    num_programs,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    COMPUTE_DW_FF1: tl.constexpr,
    COMPUTE_DW_FF2: tl.constexpr,
    COMPUTE_DW_FF: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    valid = offs < HIDDEN
    inv_h = 1.0 / HIDDEN

    lscale = tl.load(layer_scalar_ptr).to(tl.float32)

    dw_ff1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw_ff2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw_ff_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row = pid
    while row < num_rows:
        d_unscaled = tl.load(d_out_ptr + row * stride_dout + offs, mask=valid, other=0.0).to(tl.float32) * lscale
        tl.store(
            d_res2_out_ptr + row * stride_dres2 + offs,
            d_unscaled.to(d_res2_out_ptr.dtype.element_ty),
            mask=valid,
        )

        r1 = tl.load(rstd1_ptr + row)
        n1 = tl.load(mlp_ptr + row * stride_mlp + offs, mask=valid, other=0.0).to(tl.float32) * r1
        w_ff1 = tl.load(w_ff1_ptr + offs, mask=valid, other=0.0).to(tl.float32)

        r2 = tl.load(rstd2_ptr + row)
        n2 = tl.load(moe_ptr + row * stride_moe + offs, mask=valid, other=0.0).to(tl.float32) * r2
        w_ff2 = tl.load(w_ff2_ptr + offs, mask=valid, other=0.0).to(tl.float32)

        rc = tl.load(rstdc_ptr + row)
        out_dtype = d_res2_out_ptr.dtype.element_ty
        h1_q = (n1 * w_ff1).to(out_dtype).to(tl.float32)
        h2_q = (n2 * w_ff2).to(out_dtype).to(tl.float32)
        comb_q = (h1_q + h2_q).to(out_dtype).to(tl.float32)
        nc = comb_q * rc
        if COMPUTE_DW_FF:
            dw_ff_acc += d_unscaled * nc

        w_ff = tl.load(w_ff_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        gc = d_unscaled * w_ff
        dot_c = tl.sum(gc * nc, axis=0) * inv_h
        d_comb = (gc - nc * dot_c) * rc

        if COMPUTE_DW_FF1:
            dw_ff1_acc += d_comb * n1
        g1 = d_comb * w_ff1
        dot_1 = tl.sum(g1 * n1, axis=0) * inv_h
        d_mlp = (g1 - n1 * dot_1) * r1
        tl.store(
            d_mlp_out_ptr + row * stride_dmlp + offs,
            d_mlp.to(d_mlp_out_ptr.dtype.element_ty),
            mask=valid,
        )

        if COMPUTE_DW_FF2:
            dw_ff2_acc += d_comb * n2
        g2 = d_comb * w_ff2
        dot_2 = tl.sum(g2 * n2, axis=0) * inv_h
        d_moe = (g2 - n2 * dot_2) * r2
        tl.store(
            d_moe_out_ptr + row * stride_dmoe + offs,
            d_moe.to(d_moe_out_ptr.dtype.element_ty),
            mask=valid,
        )

        row += num_programs

    base = pid * (3 * HIDDEN)
    if COMPUTE_DW_FF1:
        tl.store(partial_dw_ptr + base + offs, dw_ff1_acc, mask=valid)
    if COMPUTE_DW_FF2:
        tl.store(partial_dw_ptr + base + HIDDEN + offs, dw_ff2_acc, mask=valid)
    if COMPUTE_DW_FF:
        tl.store(partial_dw_ptr + base + 2 * HIDDEN + offs, dw_ff_acc, mask=valid)


class _Gemma4RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if x.ndim < 1:
            raise ValueError(f"expected tensor with ndim >= 1, got shape {tuple(x.shape)}")
        orig_shape = x.shape
        hidden = orig_shape[-1]
        if hidden <= 0:
            raise ValueError(f"hidden size must be positive, got {hidden}")
        if weight.shape != (hidden,):
            raise ValueError(f"weight must have shape ({hidden},), got {tuple(weight.shape)}")
        x2d = _ensure_last_contiguous(x).reshape(-1, hidden)
        weight = weight.contiguous()
        num_rows = x2d.shape[0]
        block_h = triton.next_power_of_2(hidden)

        out = torch.empty_like(x2d)
        rstd = torch.empty((num_rows,), device=x.device, dtype=torch.float32)
        if num_rows > 0:
            with _device_ctx(x.device):
                _gemma4_rmsnorm_fwd_kernel[(num_rows,)](
                    x2d,
                    weight,
                    out,
                    rstd,
                    x2d.stride(0),
                    out.stride(0),
                    eps,
                    HIDDEN=hidden,
                    BLOCK_H=block_h,
                    num_warps=_num_warps_for_block(block_h),
                )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.orig_shape = orig_shape
        return out.reshape(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        num_rows, hidden = x2d.shape
        block_h = triton.next_power_of_2(hidden)
        compute_dw = bool(ctx.needs_input_grad[1])

        dx = torch.empty_like(x2d)
        if num_rows == 0:
            dw = torch.zeros_like(weight) if compute_dw else None
            return dx.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None, dw, None

        dy2d = _ensure_last_contiguous(grad_out).reshape(-1, hidden)
        num_programs = min(num_rows, _sm_count(x2d.device) * 2)
        partial_dw = (
            torch.empty((num_programs, hidden), device=x2d.device, dtype=torch.float32)
            if compute_dw
            else torch.empty((1,), device=x2d.device, dtype=torch.float32)
        )
        with _device_ctx(x2d.device):
            _gemma4_rmsnorm_bwd_kernel[(num_programs,)](
                dy2d,
                x2d,
                weight,
                rstd,
                dx,
                partial_dw,
                dy2d.stride(0),
                x2d.stride(0),
                dx.stride(0),
                num_rows,
                num_programs,
                HIDDEN=hidden,
                BLOCK_H=block_h,
                COMPUTE_DW=compute_dw,
                num_warps=_num_warps_for_block(block_h),
            )
        dw = partial_dw.sum(dim=0).to(weight.dtype) if compute_dw else None
        return dx.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None, dw, None


class _Gemma4PostAttnSplitPreFFNFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre_ff1: torch.Tensor,
        w_pre_ff2: torch.Tensor,
        w_router_scale: torch.Tensor,
        router_root_size: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if residual.ndim < 1 or residual.shape != attn_out.shape:
            raise ValueError(f"residual {tuple(residual.shape)} and attn_out {tuple(attn_out.shape)} shapes differ")
        orig_shape = residual.shape
        hidden = orig_shape[-1]
        if hidden <= 0:
            raise ValueError(f"hidden size must be positive, got {hidden}")
        for w in (w_post_attn, w_pre_ff1, w_pre_ff2, w_router_scale):
            if w.shape != (hidden,):
                raise ValueError(f"norm/scale weight must have shape ({hidden},), got {tuple(w.shape)}")
        res2d = _ensure_last_contiguous(residual).reshape(-1, hidden)
        attn2d = _ensure_last_contiguous(attn_out).reshape(-1, hidden)
        w_pa = w_post_attn.contiguous()
        w_ff1 = w_pre_ff1.contiguous()
        w_ff2 = w_pre_ff2.contiguous()
        w_r = w_router_scale.contiguous()

        num_rows = res2d.shape[0]
        block_h = triton.next_power_of_2(hidden)

        res2 = torch.empty_like(res2d)
        h_mlp = torch.empty_like(res2d)
        h_moe = torch.empty_like(res2d)
        h_router = torch.empty_like(res2d)
        rstd_attn = torch.empty((num_rows,), device=residual.device, dtype=torch.float32)
        rstd_res2 = torch.empty((num_rows,), device=residual.device, dtype=torch.float32)

        if num_rows > 0:
            with _device_ctx(residual.device):
                _post_attn_split_pre_ffn_fwd_kernel[(num_rows,)](
                    res2d,
                    attn2d,
                    w_pa,
                    w_ff1,
                    w_ff2,
                    w_r,
                    res2,
                    h_mlp,
                    h_moe,
                    h_router,
                    rstd_attn,
                    rstd_res2,
                    res2d.stride(0),
                    attn2d.stride(0),
                    res2.stride(0),
                    router_root_size,
                    eps,
                    HIDDEN=hidden,
                    BLOCK_H=block_h,
                    num_warps=_num_warps_for_block(block_h, heavy=True),
                )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(attn2d, res2, rstd_attn, rstd_res2, w_pa, w_ff1, w_ff2, w_r)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.router_root_size = router_root_size
        return res2.reshape(orig_shape), h_mlp.reshape(orig_shape), h_moe, h_router

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        d_res2: torch.Tensor | None,
        d_mlp: torch.Tensor | None,
        d_moe: torch.Tensor | None,
        d_router: torch.Tensor | None,
    ):
        if d_res2 is None and d_mlp is None and d_moe is None and d_router is None:
            return None, None, None, None, None, None, None, None

        attn2d, res2, rstd_attn, rstd_res2, w_pa, w_ff1, w_ff2, w_r = ctx.saved_tensors
        num_rows, hidden = attn2d.shape
        block_h = triton.next_power_of_2(hidden)

        c_pa = bool(ctx.needs_input_grad[2])
        c_ff1 = bool(ctx.needs_input_grad[3]) and d_mlp is not None
        c_ff2 = bool(ctx.needs_input_grad[4]) and d_moe is not None
        c_r = bool(ctx.needs_input_grad[5]) and d_router is not None

        d_res_out = torch.empty((num_rows, hidden), device=attn2d.device, dtype=ctx.res_dtype)
        d_attn_out = torch.empty_like(attn2d)
        if num_rows == 0:
            return (
                d_res_out.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None,
                d_attn_out.reshape(ctx.orig_shape) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(w_pa) if c_pa else None,
                torch.zeros_like(w_ff1) if c_ff1 else None,
                torch.zeros_like(w_ff2) if c_ff2 else None,
                torch.zeros_like(w_r) if c_r else None,
                None,
                None,
            )

        dummy = torch.empty((1,), device=attn2d.device, dtype=attn2d.dtype)
        dr2_t = _ensure_last_contiguous(d_res2).reshape(-1, hidden) if d_res2 is not None else dummy
        dmlp_t = _ensure_last_contiguous(d_mlp).reshape(-1, hidden) if d_mlp is not None else dummy
        dmoe_t = _ensure_last_contiguous(d_moe).reshape(-1, hidden) if d_moe is not None else dummy
        drouter_t = _ensure_last_contiguous(d_router).reshape(-1, hidden) if d_router is not None else dummy

        num_programs = min(num_rows, _sm_count(attn2d.device))
        any_dw = c_pa or c_ff1 or c_ff2 or c_r
        partial_dw = (
            torch.empty((num_programs, 4, hidden), device=attn2d.device, dtype=torch.float32)
            if any_dw
            else torch.empty((1,), device=attn2d.device, dtype=torch.float32)
        )
        with _device_ctx(attn2d.device):
            _post_attn_split_pre_ffn_bwd_kernel[(num_programs,)](
                dr2_t,
                dmlp_t,
                dmoe_t,
                drouter_t,
                attn2d,
                res2,
                rstd_attn,
                rstd_res2,
                w_pa,
                w_ff1,
                w_ff2,
                w_r,
                d_res_out,
                d_attn_out,
                partial_dw,
                dr2_t.stride(0) if d_res2 is not None else 0,
                dmlp_t.stride(0) if d_mlp is not None else 0,
                dmoe_t.stride(0) if d_moe is not None else 0,
                drouter_t.stride(0) if d_router is not None else 0,
                attn2d.stride(0),
                res2.stride(0),
                d_res_out.stride(0),
                d_attn_out.stride(0),
                num_rows,
                num_programs,
                ctx.router_root_size,
                HIDDEN=hidden,
                BLOCK_H=block_h,
                HAS_D_RES2=d_res2 is not None,
                HAS_D_MLP=d_mlp is not None,
                HAS_D_MOE=d_moe is not None,
                HAS_D_ROUTER=d_router is not None,
                COMPUTE_DW_PA=c_pa,
                COMPUTE_DW_FF1=c_ff1,
                COMPUTE_DW_FF2=c_ff2,
                COMPUTE_DW_R=c_r,
                num_warps=_num_warps_for_block(block_h, heavy=True),
            )
        dw_sum = partial_dw.sum(dim=0) if any_dw else None
        dw_pa = dw_sum[0].to(w_pa.dtype) if c_pa else None
        dw_ff1 = dw_sum[1].to(w_ff1.dtype) if c_ff1 else None
        dw_ff2 = dw_sum[2].to(w_ff2.dtype) if c_ff2 else None
        dw_r = dw_sum[3].to(w_r.dtype) if c_r else None
        return (
            d_res_out.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None,
            d_attn_out.reshape(ctx.orig_shape) if ctx.needs_input_grad[1] else None,
            dw_pa,
            dw_ff1,
            dw_ff2,
            dw_r,
            None,
            None,
        )


class _Gemma4PostFFNSandwichFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual_2: torch.Tensor,
        mlp_out: torch.Tensor,
        moe_out: torch.Tensor,
        w_post_ff1: torch.Tensor,
        w_post_ff2: torch.Tensor,
        w_post_ff: torch.Tensor,
        layer_scalar: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        if residual_2.ndim < 1 or residual_2.shape != mlp_out.shape or residual_2.shape != moe_out.shape:
            raise ValueError(
                f"shapes must match: residual_2={tuple(residual_2.shape)}, "
                f"mlp_out={tuple(mlp_out.shape)}, moe_out={tuple(moe_out.shape)}"
            )
        if layer_scalar.requires_grad:
            raise ValueError("layer_scalar must not require gradients")
        if layer_scalar.numel() != 1:
            raise ValueError(f"layer_scalar must have exactly 1 element, got {layer_scalar.numel()}")
        orig_shape = residual_2.shape
        hidden = orig_shape[-1]
        if hidden <= 0:
            raise ValueError(f"hidden size must be positive, got {hidden}")
        for w in (w_post_ff1, w_post_ff2, w_post_ff):
            if w.shape != (hidden,):
                raise ValueError(f"norm weight must have shape ({hidden},), got {tuple(w.shape)}")
        res2_2d = _ensure_last_contiguous(residual_2).reshape(-1, hidden)
        mlp_2d = _ensure_last_contiguous(mlp_out).reshape(-1, hidden)
        moe_2d = _ensure_last_contiguous(moe_out).reshape(-1, hidden)
        w1 = w_post_ff1.contiguous()
        w2 = w_post_ff2.contiguous()
        wf = w_post_ff.contiguous()
        lscale = layer_scalar.contiguous()

        num_rows = res2_2d.shape[0]
        block_h = triton.next_power_of_2(hidden)

        out = torch.empty_like(res2_2d)
        rstd1 = torch.empty((num_rows,), device=residual_2.device, dtype=torch.float32)
        rstd2 = torch.empty((num_rows,), device=residual_2.device, dtype=torch.float32)
        rstdc = torch.empty((num_rows,), device=residual_2.device, dtype=torch.float32)

        if num_rows > 0:
            with _device_ctx(residual_2.device):
                _post_ffn_sandwich_fwd_kernel[(num_rows,)](
                    res2_2d,
                    mlp_2d,
                    moe_2d,
                    w1,
                    w2,
                    wf,
                    lscale,
                    out,
                    rstd1,
                    rstd2,
                    rstdc,
                    res2_2d.stride(0),
                    mlp_2d.stride(0),
                    moe_2d.stride(0),
                    out.stride(0),
                    eps,
                    HIDDEN=hidden,
                    BLOCK_H=block_h,
                    num_warps=_num_warps_for_block(block_h, heavy=True),
                )
        ctx.save_for_backward(mlp_2d, moe_2d, rstd1, rstd2, rstdc, w1, w2, wf, lscale)
        ctx.orig_shape = orig_shape
        ctx.res2_dtype = residual_2.dtype
        return out.reshape(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        mlp_2d, moe_2d, rstd1, rstd2, rstdc, w1, w2, wf, lscale = ctx.saved_tensors
        num_rows, hidden = mlp_2d.shape
        block_h = triton.next_power_of_2(hidden)

        c1 = bool(ctx.needs_input_grad[3])
        c2 = bool(ctx.needs_input_grad[4])
        cf = bool(ctx.needs_input_grad[5])

        d_res2 = torch.empty((num_rows, hidden), device=mlp_2d.device, dtype=ctx.res2_dtype)
        d_mlp = torch.empty_like(mlp_2d)
        d_moe = torch.empty_like(moe_2d)
        if num_rows == 0:
            return (
                d_res2.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None,
                d_mlp.reshape(ctx.orig_shape) if ctx.needs_input_grad[1] else None,
                d_moe.reshape(ctx.orig_shape) if ctx.needs_input_grad[2] else None,
                torch.zeros_like(w1) if c1 else None,
                torch.zeros_like(w2) if c2 else None,
                torch.zeros_like(wf) if cf else None,
                None,
                None,
            )

        dout_2d = _ensure_last_contiguous(grad_out).reshape(-1, hidden)
        num_programs = min(num_rows, _sm_count(mlp_2d.device))
        any_dw = c1 or c2 or cf
        partial_dw = (
            torch.empty((num_programs, 3, hidden), device=mlp_2d.device, dtype=torch.float32)
            if any_dw
            else torch.empty((1,), device=mlp_2d.device, dtype=torch.float32)
        )
        with _device_ctx(mlp_2d.device):
            _post_ffn_sandwich_bwd_kernel[(num_programs,)](
                dout_2d,
                mlp_2d,
                moe_2d,
                rstd1,
                rstd2,
                rstdc,
                w1,
                w2,
                wf,
                lscale,
                d_res2,
                d_mlp,
                d_moe,
                partial_dw,
                dout_2d.stride(0),
                mlp_2d.stride(0),
                moe_2d.stride(0),
                d_res2.stride(0),
                d_mlp.stride(0),
                d_moe.stride(0),
                num_rows,
                num_programs,
                HIDDEN=hidden,
                BLOCK_H=block_h,
                COMPUTE_DW_FF1=c1,
                COMPUTE_DW_FF2=c2,
                COMPUTE_DW_FF=cf,
                num_warps=_num_warps_for_block(block_h, heavy=True),
            )
        dw_sum = partial_dw.sum(dim=0) if any_dw else None
        dw1 = dw_sum[0].to(w1.dtype) if c1 else None
        dw2 = dw_sum[1].to(w2.dtype) if c2 else None
        dwf = dw_sum[2].to(wf.dtype) if cf else None
        return (
            d_res2.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None,
            d_mlp.reshape(ctx.orig_shape) if ctx.needs_input_grad[1] else None,
            d_moe.reshape(ctx.orig_shape) if ctx.needs_input_grad[2] else None,
            dw1,
            dw2,
            dwf,
            None,
            None,
        )


def gemma4_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass Gemma-4 weighted RMSNorm with persistent atomic-free ``dX``/``dW`` backward."""
    return _Gemma4RMSNormFn.apply(x, weight, eps)


def gemma4_post_attn_split_pre_ffn(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_ff1: torch.Tensor,
    w_pre_ff2: torch.Tensor,
    w_router_scale: torch.Tensor,
    router_root_size: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-attention RMSNorm + residual add + triple pre-FFN/router RMSNorm split."""
    return _Gemma4PostAttnSplitPreFFNFn.apply(
        residual, attn_out, w_post_attn, w_pre_ff1, w_pre_ff2, w_router_scale, router_root_size, eps
    )


def gemma4_post_ffn_sandwich(
    residual_2: torch.Tensor,
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    w_post_ff1: torch.Tensor,
    w_post_ff2: torch.Tensor,
    w_post_ff: torch.Tensor,
    layer_scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused post-FFN dual-branch RMSNorm + sum + post-FFN RMSNorm + residual add + ``layer_scalar``."""
    return _Gemma4PostFFNSandwichFn.apply(
        residual_2, mlp_out, moe_out, w_post_ff1, w_post_ff2, w_post_ff, layer_scalar, eps
    )


def warm_gemma4_norm_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    layer_scalar_dtype: torch.dtype,
    hidden_size: int,
    eps: float,
    *,
    weights_require_grad: bool = True,
    warm_router_branch: bool = True,
) -> None:
    """Compile forward and backward Gemma-4 sandwich-norm kernels for one ``(hidden_size, dtype, weight_dtype)``."""
    x = torch.zeros(1, 2, hidden_size, device=device, dtype=dtype, requires_grad=True)
    attn = torch.zeros(1, 2, hidden_size, device=device, dtype=dtype, requires_grad=True)
    mlp = torch.zeros(1, 2, hidden_size, device=device, dtype=dtype, requires_grad=True)
    moe = torch.zeros(1, 2, hidden_size, device=device, dtype=dtype, requires_grad=True)
    ws = [
        torch.ones(hidden_size, device=device, dtype=weight_dtype, requires_grad=weights_require_grad)
        for _ in range(8)
    ]
    lscale = torch.ones(1, device=device, dtype=layer_scalar_dtype)

    h = gemma4_rmsnorm(x, ws[0], eps)
    targets_a = [x, *([ws[0]] if weights_require_grad else [])]
    torch.autograd.grad(h.sum(), targets_a)

    res2, h_mlp, h_moe, h_router = gemma4_post_attn_split_pre_ffn(
        x, attn, ws[1], ws[2], ws[3], ws[4], hidden_size**-0.5, eps
    )
    if warm_router_branch:
        targets_b = [x, attn, *(ws[1:5] if weights_require_grad else [])]
        torch.autograd.grad(res2.sum() + h_mlp.sum() + h_moe.sum() + h_router.sum(), targets_b)
    else:
        targets_b = [x, attn, *(ws[1:4] if weights_require_grad else [])]
        torch.autograd.grad(res2.sum() + h_mlp.sum() + h_moe.sum(), targets_b)

    out = gemma4_post_ffn_sandwich(x, mlp, moe, ws[5], ws[6], ws[7], lscale, eps)
    targets_c = [x, mlp, moe, *(ws[5:8] if weights_require_grad else [])]
    torch.autograd.grad(out.sum(), targets_c)
