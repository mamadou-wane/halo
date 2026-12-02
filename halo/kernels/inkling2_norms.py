"""Fused Triton kernels for Inkling 2 per-head norms, L2 clipping, log scaling, and gated output
projection: single-pass kernels eliminating eager fp32 casts and intermediate buffers across
``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip``, ``UnweightedRMSNorm``, and ``GatedOutputProjection``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_L2_EPS = tl.constexpr(1e-6)
_SCALE_GRAD_ROWS = 4096


@triton.jit(do_not_specialize=["n_rows", "seq_len", "num_heads", "pos_stride_b"])
def _head_l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    n_rows,
    seq_len,
    num_heads,
    head_dim,
    pos_stride_b,
    threshold,
    log_alpha,
    log_n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    BD: tl.constexpr,
):
    """Single-pass per-head (optional scale) -> L2 clip -> (optional log scale) -> cast."""
    row = tl.program_id(0).to(tl.int64)
    h = row % num_heads
    ds = tl.arange(0, BD)
    mask = ds < head_dim

    x = tl.load(x_ptr + row * head_dim + ds, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + ds, mask=mask, other=0.0).to(tl.float32)
        u = x * sc
    else:
        u = x

    norm = tl.sqrt(tl.sum(u * u, axis=0))
    clip = tl.minimum(1.0, threshold / (norm + _L2_EPS))

    if HAS_LOG_SCALE:
        tok = row // num_heads
        b = tok // seq_len
        t = tok % seq_len
        pos = tl.load(pos_ptr + b * pos_stride_b + t).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / log_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        y = u * (clip * tau)
    else:
        y = u * clip

    tl.store(out_ptr + row * head_dim + ds, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "seq_len", "num_heads", "pos_stride_b", "store_gu"])
def _head_l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    dy_ptr,
    dx_ptr,
    gu_ptr,
    n_rows,
    seq_len,
    num_heads,
    head_dim,
    pos_stride_b,
    threshold,
    log_alpha,
    log_n_floor,
    store_gu,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    BD: tl.constexpr,
):
    """Exact single-pass backward for (optional scale) -> L2 clip -> (optional log scale)."""
    row = tl.program_id(0).to(tl.int64)
    h = row % num_heads
    ds = tl.arange(0, BD)
    mask = ds < head_dim

    x = tl.load(x_ptr + row * head_dim + ds, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * head_dim + ds, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + ds, mask=mask, other=0.0).to(tl.float32)
        u = x * sc
    else:
        u = x

    if HAS_LOG_SCALE:
        tok = row // num_heads
        b = tok // seq_len
        t = tok % seq_len
        pos = tl.load(pos_ptr + b * pos_stride_b + t).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / log_n_floor, 1.0)
        dy = dy * (1.0 + log_alpha * tl.log(ratio))

    norm = tl.sqrt(tl.sum(u * u, axis=0))
    clipped = (norm + _L2_EPS) > threshold
    clip = threshold / (norm + _L2_EPS)
    dot = tl.sum(dy * u, axis=0)
    proj = (clip * clip / (threshold * tl.maximum(norm, 1e-12))) * dot
    gu = tl.where(clipped, clip * dy - proj * u, dy)

    if store_gu != 0:
        tl.store(gu_ptr + row * head_dim + ds, gu, mask=mask)
    if HAS_SCALE:  # noqa: SIM108
        dx = gu * sc
    else:
        dx = gu
    tl.store(dx_ptr + row * head_dim + ds, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedHeadL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_c = x.contiguous()
        sc_c = scale.float().contiguous() if scale is not None else None
        pos_c = position_ids.to(torch.int64).contiguous() if position_ids is not None else None

        head_dim = orig_shape[-1]
        if sc_c is None and pos_c is None:
            n_rows = x_c.numel() // head_dim
            batch, seq_len, num_heads = 1, 1, max(n_rows, 1)
        else:
            batch, seq_len, num_heads, _ = orig_shape
            n_rows = batch * seq_len * num_heads
        pos_stride_b = pos_c.stride(0) if (pos_c is not None and pos_c.shape[0] > 1) else 0
        out = torch.empty_like(x_c)

        if n_rows > 0:
            bd = triton.next_power_of_2(head_dim)
            warps = 4 if bd >= 128 else (2 if bd >= 64 else 1)
            _head_l2_clip_fwd_kernel[(n_rows,)](
                x_c,
                sc_c if sc_c is not None else x_c,
                pos_c if pos_c is not None else x_c,
                out,
                n_rows,
                seq_len,
                num_heads,
                head_dim,
                pos_stride_b,
                threshold,
                log_alpha,
                log_n_floor,
                HAS_SCALE=sc_c is not None,
                HAS_LOG_SCALE=pos_c is not None,
                BD=bd,
                num_warps=warps,
            )

        ctx.save_for_backward(x_c, sc_c, pos_c)
        ctx.params = (
            orig_shape,
            batch,
            seq_len,
            num_heads,
            head_dim,
            n_rows,
            threshold,
            log_alpha,
            log_n_floor,
            pos_stride_b,
            scale.dtype if scale is not None else None,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sc_c, pos_c = ctx.saved_tensors
        (
            orig_shape,
            batch,
            seq_len,
            num_heads,
            head_dim,
            n_rows,
            threshold,
            log_alpha,
            log_n_floor,
            pos_stride_b,
            scale_dtype,
        ) = ctx.params
        dy = grad_out.contiguous()
        need_dsc = sc_c is not None and ctx.needs_input_grad[1]
        dx = torch.empty_like(x_c)
        # Keep gu_ptr's dtype invariant (fp32 whenever HAS_SCALE=True) so trained vs frozen scale share one binary.
        gu = (
            torch.empty((batch * seq_len, num_heads, head_dim), device=x_c.device, dtype=torch.float32)
            if need_dsc
            else (sc_c if sc_c is not None else dx)
        )

        if n_rows > 0:
            bd = triton.next_power_of_2(head_dim)
            warps = 4 if bd >= 128 else (2 if bd >= 64 else 1)
            _head_l2_clip_bwd_kernel[(n_rows,)](
                x_c,
                sc_c if sc_c is not None else x_c,
                pos_c if pos_c is not None else x_c,
                dy,
                dx,
                gu,
                n_rows,
                seq_len,
                num_heads,
                head_dim,
                pos_stride_b,
                threshold,
                log_alpha,
                log_n_floor,
                1 if need_dsc else 0,
                HAS_SCALE=sc_c is not None,
                HAS_LOG_SCALE=pos_c is not None,
                BD=bd,
                num_warps=warps,
            )

        d_scale = None
        if need_dsc:
            x_tok = x_c.view(batch * seq_len, num_heads, head_dim)
            d_scale_fp32 = torch.zeros((num_heads, head_dim), device=x_c.device, dtype=torch.float32)
            for s in range(0, batch * seq_len, _SCALE_GRAD_ROWS):
                e = min(s + _SCALE_GRAD_ROWS, batch * seq_len)
                d_scale_fp32 += (gu[s:e] * x_tok[s:e].float()).sum(dim=0)
            d_scale = d_scale_fp32.to(scale_dtype)
        return dx.view(orig_shape), d_scale, None, None, None, None


def fused_head_l2_clip(
    hidden_states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_alpha: float = 0.0,
    log_n_floor: float = 1.0,
) -> torch.Tensor:
    """Fused per-head optional scale + L2 clip + optional log scaling over ``[B, T, H, D]``."""
    return _FusedHeadL2Clip.apply(
        hidden_states, scale, position_ids, float(threshold), float(log_alpha), float(log_n_floor)
    )


@triton.jit(do_not_specialize=["n_rows"])
def _unweighted_rmsnorm_fwd_kernel(x_ptr, out_ptr, r_ptr, n_rows, width, eps, BD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ds = tl.arange(0, BD)
    mask = ds < width
    x = tl.load(x_ptr + row * width + ds, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(r_ptr + row, r)
    tl.store(out_ptr + row * width + ds, (x * r).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _unweighted_rmsnorm_bwd_kernel(x_ptr, r_ptr, dy_ptr, dx_ptr, n_rows, width, BD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ds = tl.arange(0, BD)
    mask = ds < width
    x = tl.load(x_ptr + row * width + ds, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * width + ds, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row)
    coeff = r * r * r * tl.sum(dy * x, axis=0) / width
    tl.store(dx_ptr + row * width + ds, (dy * r - x * coeff).to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedUnweightedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        n_rows = x.numel() // width
        x2d = x.contiguous().view(n_rows, width)
        out = torch.empty_like(x2d)
        r = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)
        if n_rows > 0:
            bd = triton.next_power_of_2(width)
            _unweighted_rmsnorm_fwd_kernel[(n_rows,)](
                x2d, out, r, n_rows, width, eps, BD=bd, num_warps=4 if bd >= 64 else 2
            )
        ctx.save_for_backward(x2d, r)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, r = ctx.saved_tensors
        n_rows, width = x2d.shape
        dy = grad_out.contiguous().view(n_rows, width)
        dx = torch.empty_like(x2d)
        if n_rows > 0:
            bd = triton.next_power_of_2(width)
            _unweighted_rmsnorm_bwd_kernel[(n_rows,)](
                x2d, r, dy, dx, n_rows, width, BD=bd, num_warps=4 if bd >= 64 else 2
            )
        return dx.view(ctx.shape), None


def fused_unweighted_rmsnorm(hidden_states: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Single-pass unweighted RMSNorm for narrow head/vector dims (``width <= 256``)."""
    return _FusedUnweightedRMSNorm.apply(hidden_states, float(eps))


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, out_ptr, n_rows, width, BLOCK: tl.constexpr, ROWS: tl.constexpr):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        off = row * width + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + off, (x * tl.sigmoid(g)).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_mul_bwd_kernel(
    x_ptr, g_ptr, dy_ptr, dx_ptr, dg_ptr, n_rows, width, BLOCK: tl.constexpr, ROWS: tl.constexpr
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        off = row * width + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        tl.store(dx_ptr + off, (dy * s).to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dg_ptr + off, (dy * x * s * (1.0 - s)).to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_logit: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        n_rows = x.numel() // width
        x2d = x.contiguous().view(n_rows, width)
        g2d = gate_logit.contiguous().view(n_rows, width)
        out = torch.empty_like(x2d)
        if n_rows > 0:
            block, rows = 512, 4
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block))
            _sigmoid_mul_fwd_kernel[grid](x2d, g2d, out, n_rows, width, BLOCK=block, ROWS=rows)
        ctx.save_for_backward(x2d, g2d)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, g2d = ctx.saved_tensors
        n_rows, width = x2d.shape
        dy = grad_out.contiguous().view(n_rows, width)
        dx = torch.empty_like(x2d)
        dg = torch.empty_like(g2d)
        if n_rows > 0:
            block, rows = 512, 4
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block))
            _sigmoid_mul_bwd_kernel[grid](x2d, g2d, dy, dx, dg, n_rows, width, BLOCK=block, ROWS=rows)
        return dx.view(ctx.shape), dg.view(ctx.shape)


def fused_sigmoid_mul(x: torch.Tensor, gate_logit: torch.Tensor) -> torch.Tensor:
    """Fused ``(x.float() * sigmoid(gate_logit.float())).to(x.dtype)``."""
    return _FusedSigmoidMul.apply(x, gate_logit)


def warm_head_l2_clip_kernels(
    device: torch.device, dtype: torch.dtype, head_dim: int, has_scale: bool, has_log: bool
) -> None:
    """Compile the L2-clip kernels at ``head_dim`` (no-op above 256), forward and backward."""
    if head_dim > 256:
        return
    x = torch.zeros(1, 4, 2, head_dim, device=device, dtype=dtype, requires_grad=True)
    sc = torch.ones(2, head_dim, device=device, dtype=dtype, requires_grad=True) if has_scale else None
    pos = torch.arange(4, device=device, dtype=torch.int64).unsqueeze(0) if has_log else None
    out = fused_head_l2_clip(x, 1.0, scale=sc, position_ids=pos, log_alpha=0.1, log_n_floor=1.0)
    inputs = (x, sc) if sc is not None else (x,)
    torch.autograd.grad(out, inputs, torch.ones_like(out))


def warm_unweighted_rmsnorm_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the unweighted RMSNorm kernels at ``width`` (no-op above 256), forward and backward."""
    if width > 256:
        return
    x = torch.zeros(1, 4, 2, width, device=device, dtype=dtype, requires_grad=True)
    out = fused_unweighted_rmsnorm(x, 1e-6)
    torch.autograd.grad(out, (x,), torch.ones_like(out))


def warm_sigmoid_mul_kernels(device: torch.device, dtype: torch.dtype, gate_dtype: torch.dtype, width: int) -> None:
    """Compile the sigmoid-mul output-gate kernels at ``width``, forward and backward."""
    x = torch.zeros(1, 8, width, device=device, dtype=dtype, requires_grad=True)
    g = torch.zeros(1, 8, width, device=device, dtype=gate_dtype, requires_grad=True)
    out = fused_sigmoid_mul(x, g)
    torch.autograd.grad(out, (x, g), torch.ones_like(out))
