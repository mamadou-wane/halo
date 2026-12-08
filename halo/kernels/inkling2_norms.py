"""Fused Triton kernels for Inkling 2 per-head norms, L2 clipping, log scaling, and gated output
projection: row-batched 2D-tiled kernels eliminating eager fp32 casts and tiny 1-warp launches across
``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip``, ``UnweightedRMSNorm``, and ``GatedOutputProjection``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import CachedTritonLauncher

_L2_EPS = tl.constexpr(1e-6)
_SCALE_GRAD_ROWS = 4096
_WRMS_SINGLE_MAX = 4096
_WRMS_LOOP_BD = 1024
# One-element per-(device, dtype) placeholders so optional Triton pointer args keep fixed pointer dtypes.
_placeholders: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def device_placeholder(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    tensor = _placeholders.get(key)
    if tensor is None:
        tensor = torch.zeros(1, device=device, dtype=dtype)
        _placeholders[key] = tensor
    return tensor


def _clip_rows(bd: int) -> int:
    """Rows per CTA: batch narrow heads (e.g. d_rel=16) to avoid tiny 1-warp launches."""
    return 16 if bd <= 32 else 8 if bd <= 64 else 4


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
    ROWS: tl.constexpr,
    BD: tl.constexpr,
):
    """Row-batched single-pass per-head (optional scale) -> L2 clip -> (optional log scale) -> cast."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    rs = row0 + tl.arange(0, ROWS)
    ds = tl.arange(0, BD)
    r_in = rs < n_rows
    d_in = ds < head_dim
    mask = r_in[:, None] & d_in[None, :]
    offs = rs[:, None] * head_dim + ds[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        hs = rs % num_heads
        sc = tl.load(scale_ptr + hs[:, None] * head_dim + ds[None, :], mask=mask, other=0.0).to(tl.float32)
        u = x * sc
    else:
        u = x

    norm = tl.sqrt(tl.sum(u * u, axis=1))
    clip = tl.minimum(1.0, threshold / (norm + _L2_EPS))

    if HAS_LOG_SCALE:
        tok = rs // num_heads
        b = tok // seq_len
        t = tok % seq_len
        pos = tl.load(pos_ptr + b * pos_stride_b + t, mask=r_in, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / log_n_floor, 1.0)
        tau = 1.0 + log_alpha * tl.log(ratio)
        y = u * (clip * tau)[:, None]
    else:
        y = u * clip[:, None]

    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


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
    ROWS: tl.constexpr,
    BD: tl.constexpr,
):
    """Exact row-batched single-pass backward for (optional scale) -> L2 clip -> (optional log scale)."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    rs = row0 + tl.arange(0, ROWS)
    ds = tl.arange(0, BD)
    r_in = rs < n_rows
    d_in = ds < head_dim
    mask = r_in[:, None] & d_in[None, :]
    offs = rs[:, None] * head_dim + ds[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        hs = rs % num_heads
        sc = tl.load(scale_ptr + hs[:, None] * head_dim + ds[None, :], mask=mask, other=0.0).to(tl.float32)
        u = x * sc
    else:
        u = x

    if HAS_LOG_SCALE:
        tok = rs // num_heads
        b = tok // seq_len
        t = tok % seq_len
        pos = tl.load(pos_ptr + b * pos_stride_b + t, mask=r_in, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / log_n_floor, 1.0)
        dy = dy * (1.0 + log_alpha * tl.log(ratio))[:, None]

    norm = tl.sqrt(tl.sum(u * u, axis=1))
    clipped = (norm + _L2_EPS) > threshold
    clip = threshold / (norm + _L2_EPS)
    dot = tl.sum(dy * u, axis=1)
    proj = (clip * clip / (threshold * tl.maximum(norm, 1e-12))) * dot
    gu = tl.where(clipped[:, None], clip[:, None] * dy - proj[:, None] * u, dy)

    if store_gu != 0:
        tl.store(gu_ptr + offs, gu, mask=mask)
    if HAS_SCALE:  # noqa: SIM108
        dx = gu * sc
    else:
        dx = gu
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


_launch_head_l2_clip_fwd = CachedTritonLauncher(_head_l2_clip_fwd_kernel)
_launch_head_l2_clip_bwd = CachedTritonLauncher(_head_l2_clip_bwd_kernel)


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
        x_c = x.contiguous()
        sc_c = scale.contiguous() if scale is not None else None
        if position_ids is None or (position_ids.dtype is torch.int64 and position_ids.is_contiguous()):
            pos_c = position_ids
        else:
            pos_c = position_ids.to(torch.int64).contiguous()
        head_dim = x.shape[-1]
        if sc_c is None and pos_c is None:
            n_rows = x_c.numel() // head_dim
            batch, seq_len, num_heads = 1, 1, max(n_rows, 1)
        else:
            batch, seq_len, num_heads, _ = x.shape
            n_rows = batch * seq_len * num_heads
        pos_stride_b = pos_c.stride(0) if (pos_c is not None and pos_c.shape[0] > 1) else 0
        bd = triton.next_power_of_2(head_dim)
        dims = (n_rows, seq_len, num_heads, head_dim, pos_stride_b, threshold, log_alpha, log_n_floor)
        consts = (sc_c is not None, pos_c is not None, _clip_rows(bd), bd)
        out = torch.empty_like(x_c)
        if n_rows > 0:
            sc_arg = sc_c if sc_c is not None else x_c
            pos_arg = pos_c if pos_c is not None else x_c
            _launch_head_l2_clip_fwd(
                x_c.device.index or 0,
                (triton.cdiv(n_rows, consts[2]),),
                (x_c.dtype, sc_arg.dtype, pos_arg.dtype, head_dim, *consts),
                (x_c, sc_arg, pos_arg, out, *dims, *consts),
            )
        ctx.save_for_backward(x_c, sc_c, pos_c)
        ctx.params = (x.shape, batch * seq_len, dims, consts)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sc_c, pos_c = ctx.saved_tensors
        shape, n_tokens, dims, consts = ctx.params
        n_rows, _, num_heads, head_dim = dims[:4]
        dy = grad_out.contiguous()
        need_dsc = sc_c is not None and ctx.needs_input_grad[1]
        dx = torch.empty_like(x_c)
        # Keep gu_ptr fixed at fp32* so trained and frozen scale share one compiled binary.
        gu = (
            torch.empty((n_tokens, num_heads, head_dim), device=x_c.device, dtype=torch.float32)
            if need_dsc
            else device_placeholder(x_c.device, torch.float32)
        )
        if n_rows > 0:
            sc_arg = sc_c if sc_c is not None else x_c
            pos_arg = pos_c if pos_c is not None else x_c
            _launch_head_l2_clip_bwd(
                x_c.device.index or 0,
                (triton.cdiv(n_rows, consts[2]),),
                (x_c.dtype, sc_arg.dtype, pos_arg.dtype, dy.dtype, head_dim, *consts),
                (x_c, sc_arg, pos_arg, dy, dx, gu, *dims, int(need_dsc), *consts),
            )
        d_scale = None
        if need_dsc:
            x_tok = x_c.view(n_tokens, num_heads, head_dim)
            d_scale_fp32 = torch.zeros((num_heads, head_dim), device=x_c.device, dtype=torch.float32)
            for s in range(0, n_tokens, _SCALE_GRAD_ROWS):
                e = min(s + _SCALE_GRAD_ROWS, n_tokens)
                d_scale_fp32 += (gu[s:e] * x_tok[s:e].float()).sum(dim=0)
            d_scale = d_scale_fp32.to(sc_c.dtype)
        return dx.view(shape), d_scale, None, None, None, None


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
def _unweighted_rmsnorm_fwd_kernel(x_ptr, out_ptr, r_ptr, n_rows, width, eps, ROWS: tl.constexpr, BD: tl.constexpr):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    rs = row0 + tl.arange(0, ROWS)
    ds = tl.arange(0, BD)
    r_in = rs < n_rows
    mask = r_in[:, None] & (ds < width)[None, :]
    offs = rs[:, None] * width + ds[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / width + eps)
    tl.store(r_ptr + rs, r, mask=r_in)
    tl.store(out_ptr + offs, (x * r[:, None]).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _unweighted_rmsnorm_bwd_kernel(x_ptr, r_ptr, dy_ptr, dx_ptr, n_rows, width, ROWS: tl.constexpr, BD: tl.constexpr):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    rs = row0 + tl.arange(0, ROWS)
    ds = tl.arange(0, BD)
    r_in = rs < n_rows
    mask = r_in[:, None] & (ds < width)[None, :]
    offs = rs[:, None] * width + ds[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + rs, mask=r_in, other=0.0)
    coeff = r * r * r * tl.sum(dy * x, axis=1) / width
    tl.store(dx_ptr + offs, (dy * r[:, None] - x * coeff[:, None]).to(dx_ptr.dtype.element_ty), mask=mask)


_launch_unweighted_rmsnorm_fwd = CachedTritonLauncher(_unweighted_rmsnorm_fwd_kernel)
_launch_unweighted_rmsnorm_bwd = CachedTritonLauncher(_unweighted_rmsnorm_bwd_kernel)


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
            rows = _clip_rows(bd)
            _launch_unweighted_rmsnorm_fwd(
                x2d.device.index or 0,
                (triton.cdiv(n_rows, rows),),
                (x2d.dtype, width),
                (x2d, out, r, n_rows, width, eps, rows, bd),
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
            rows = _clip_rows(bd)
            _launch_unweighted_rmsnorm_bwd(
                x2d.device.index or 0,
                (triton.cdiv(n_rows, rows),),
                (x2d.dtype, dy.dtype, width),
                (x2d, r, dy, dx, n_rows, width, rows, bd),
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


_launch_sigmoid_mul_fwd = CachedTritonLauncher(_sigmoid_mul_fwd_kernel)
_launch_sigmoid_mul_bwd = CachedTritonLauncher(_sigmoid_mul_bwd_kernel)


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
            _launch_sigmoid_mul_fwd(
                x2d.device.index or 0, grid, (x2d.dtype, g2d.dtype, width), (x2d, g2d, out, n_rows, width, block, rows)
            )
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
            _launch_sigmoid_mul_bwd(
                x2d.device.index or 0,
                grid,
                (x2d.dtype, g2d.dtype, dy.dtype, width),
                (x2d, g2d, dy, dx, dg, n_rows, width, block, rows),
            )
        return dx.view(ctx.shape), dg.view(ctx.shape)


# Fused ``(x.float() * sigmoid(gate_logit.float())).to(x.dtype)``.
fused_sigmoid_mul = _FusedSigmoidMul.apply


@triton.jit(do_not_specialize=["n_rows"])
def _weighted_rmsnorm_single_fwd_kernel(x_ptr, w_ptr, out_ptr, r_ptr, n_rows, width, eps, BD: tl.constexpr):
    """Single-pass weighted RMSNorm + output dtype cast for hidden <= 4096 (one load of x, direct bf16 store)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    mask = cols < width
    off = row * width + cols
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(r_ptr + row, r)
    tl.store(out_ptr + off, (x * r * w).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _weighted_rmsnorm_single_bwd_kernel(x_ptr, w_ptr, r_ptr, dy_ptr, dx_ptr, n_rows, width, BD: tl.constexpr):
    """Single-pass weighted RMSNorm input-gradient kernel reading dy at out_dtype and writing dx at x_dtype."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    mask = cols < width
    off = row * width + cols
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row)
    g = dy * w
    coeff = r * r * r * tl.sum(g * x, axis=0) / width
    tl.store(dx_ptr + off, (g * r - x * coeff).to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _weighted_rmsnorm_loop_fwd_kernel(x_ptr, w_ptr, out_ptr, r_ptr, n_rows, width, eps, BD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * width
    acc = tl.zeros((BD,), dtype=tl.float32)
    for start in range(0, width, BD):
        cols = start + tl.arange(0, BD)
        x = tl.load(x_ptr + base + cols, mask=cols < width, other=0.0).to(tl.float32)
        acc += x * x
    r = tl.rsqrt(tl.sum(acc, axis=0) / width + eps)
    tl.store(r_ptr + row, r)
    for start in range(0, width, BD):
        cols = start + tl.arange(0, BD)
        mask = cols < width
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base + cols, (x * r * w).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _weighted_rmsnorm_loop_bwd_kernel(x_ptr, w_ptr, r_ptr, dy_ptr, dx_ptr, n_rows, width, BD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * width
    r = tl.load(r_ptr + row)
    dot = tl.zeros((BD,), dtype=tl.float32)
    for start in range(0, width, BD):
        cols = start + tl.arange(0, BD)
        mask = cols < width
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        dot += dy * w * x
    coeff = r * r * r * tl.sum(dot, axis=0) / width
    for start in range(0, width, BD):
        cols = start + tl.arange(0, BD)
        mask = cols < width
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_ptr + base + cols, (dy * w * r - x * coeff).to(dx_ptr.dtype.element_ty), mask=mask)


_launch_wrms_single_fwd = CachedTritonLauncher(_weighted_rmsnorm_single_fwd_kernel)
_launch_wrms_single_bwd = CachedTritonLauncher(_weighted_rmsnorm_single_bwd_kernel)
_launch_wrms_loop_fwd = CachedTritonLauncher(_weighted_rmsnorm_loop_fwd_kernel)
_launch_wrms_loop_bwd = CachedTritonLauncher(_weighted_rmsnorm_loop_bwd_kernel)


class _FusedWeightedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype | None) -> torch.Tensor:
        shape = x.shape
        width = shape[-1]
        n_rows = x.numel() // width
        target_dtype = x.dtype if out_dtype is None else out_dtype
        x2d = x.contiguous().view(n_rows, width)
        w_c = weight.contiguous()
        out = torch.empty((n_rows, width), device=x2d.device, dtype=target_dtype)
        r = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32)
        if n_rows > 0:
            if width <= _WRMS_SINGLE_MAX:
                bd = max(64, triton.next_power_of_2(width))
                warps = 8 if bd >= 2048 else 4
                _launch_wrms_single_fwd(
                    x2d.device.index or 0,
                    (n_rows,),
                    (x2d.dtype, w_c.dtype, target_dtype, width, bd, warps),
                    (x2d, w_c, out, r, n_rows, width, eps, bd),
                    {"num_warps": warps},
                )
            else:
                _launch_wrms_loop_fwd(
                    x2d.device.index or 0,
                    (n_rows,),
                    (x2d.dtype, w_c.dtype, target_dtype, width, _WRMS_LOOP_BD),
                    (x2d, w_c, out, r, n_rows, width, eps, _WRMS_LOOP_BD),
                    {"num_warps": 8},
                )
        ctx.save_for_backward(x2d, w_c, r)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w_c, r = ctx.saved_tensors
        n_rows, width = x2d.shape
        dy = grad_out.contiguous().view(n_rows, width)
        dx = torch.empty_like(x2d)
        if n_rows > 0:
            if width <= _WRMS_SINGLE_MAX:
                bd = max(64, triton.next_power_of_2(width))
                warps = 8 if bd >= 2048 else 4
                _launch_wrms_single_bwd(
                    x2d.device.index or 0,
                    (n_rows,),
                    (x2d.dtype, w_c.dtype, dy.dtype, width, bd, warps),
                    (x2d, w_c, r, dy, dx, n_rows, width, bd),
                    {"num_warps": warps},
                )
            else:
                _launch_wrms_loop_bwd(
                    x2d.device.index or 0,
                    (n_rows,),
                    (x2d.dtype, w_c.dtype, dy.dtype, width, _WRMS_LOOP_BD),
                    (x2d, w_c, r, dy, dx, n_rows, width, _WRMS_LOOP_BD),
                    {"num_warps": 8},
                )
        dw = None
        if ctx.needs_input_grad[1]:
            dw_fp32 = torch.zeros((width,), device=x2d.device, dtype=torch.float32)
            for s in range(0, n_rows, _SCALE_GRAD_ROWS):
                e = min(s + _SCALE_GRAD_ROWS, n_rows)
                dw_fp32 += (dy[s:e].float() * x2d[s:e].float() * r[s:e, None]).sum(dim=0)
            dw = dw_fp32.to(w_c.dtype)
        return dx.view(ctx.shape), dw, None, None


def fused_weighted_rmsnorm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused weighted RMSNorm with optional direct output cast (eliminates fp32<->bf16 cast round-trips)."""
    return _FusedWeightedRMSNorm.apply(hidden_states, weight, float(eps), out_dtype)


def warm_weighted_rmsnorm_kernels(
    device: torch.device, in_dtype: torch.dtype, weight_dtype: torch.dtype, out_dtype: torch.dtype, width: int
) -> None:
    """Compile the weighted RMSNorm + cast kernels at ``width``, forward and backward."""
    x = torch.zeros(1, 4, width, device=device, dtype=in_dtype, requires_grad=True)
    w = torch.ones(width, device=device, dtype=weight_dtype)
    out = fused_weighted_rmsnorm(x, w, 1e-6, out_dtype=out_dtype)
    torch.autograd.grad(out, (x,), torch.ones_like(out))


def warm_head_l2_clip_kernels(
    device: torch.device, dtype: torch.dtype, scale_dtype: torch.dtype | None, head_dim: int, has_log: bool
) -> None:
    """Compile the L2-clip kernels at ``head_dim`` (no-op above 256), forward and backward."""
    if head_dim > 256:
        return
    x = torch.zeros(1, 4, 2, head_dim, device=device, dtype=dtype, requires_grad=True)
    sc = torch.ones(2, head_dim, device=device, dtype=scale_dtype, requires_grad=True) if scale_dtype else None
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
