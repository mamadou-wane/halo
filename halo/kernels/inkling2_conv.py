"""Fused Triton kernels for Inkling 2 short depthwise causal convolutions and dynamic short
convolutions: fuses padding masking, packed document-boundary masking, causal taps, residual
addition, scaling, and dtype casting in one streaming pass over ``[B, T, C]``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.inkling2_norms import device_placeholder
from halo.kernels.triton_launch import CachedTritonLauncher

_BT = 16
_BC = 128
_DW_CHUNK_TOKENS = 4096
_LAUNCH_WARPS_4 = {"num_warps": 4}
_CONV_MASK_FP32_ATTR = "_inkling2_conv_mask_fp32"


def _conv_mask_fp32(conv_mask: torch.Tensor | None) -> torch.Tensor | None:
    """Return a contiguous fp32 view of ``conv_mask``, cached on the tensor by ``_version`` so all 48 layers share
    one cast per step."""
    if conv_mask is None:
        return None
    if conv_mask.dtype is torch.float32 and conv_mask.is_contiguous():
        return conv_mask
    if conv_mask.is_inference() or torch.is_inference_mode_enabled():
        return conv_mask.float().contiguous()
    cached = getattr(conv_mask, _CONV_MASK_FP32_ATTR, None)
    ver = conv_mask._version
    if cached is not None and cached[0] == ver:
        return cached[1]
    out = conv_mask.float().contiguous()
    setattr(conv_mask, _CONV_MASK_FP32_ATTR, (ver, out))
    return out


@triton.jit(do_not_specialize=["seq_len", "has_mask", "has_pos"])
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    mask_ptr,
    pos_ptr,
    res_ptr,
    out_ptr,
    seq_len,
    channels,
    inv_scale,
    has_mask,
    has_pos,
    HAS_RES: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """Fused [B, T, C] depthwise causal conv + residual + scale (+ optional post-conv residual add & out_dtype cast)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    ts = pid_t * BT + tl.arange(0, BT)
    cs = pid_c * BC + tl.arange(0, BC)
    t_in = ts < seq_len
    c_in = cs < channels

    batch_base = b * seq_len * channels
    off = batch_base + ts[:, None] * channels + cs[None, :]
    mask_tc = t_in[:, None] & c_in[None, :]
    x_curr = tl.load(x_ptr + off, mask=mask_tc, other=0.0).to(tl.float32)

    acc = x_curr

    cur_pos = tl.zeros((BT,), dtype=tl.int64)
    if has_pos != 0:
        cur_pos = tl.load(pos_ptr + ts, mask=t_in, other=0).to(tl.int64)

    for lag in tl.static_range(K):
        w_lag = tl.load(w_ptr + cs * K + (K - 1 - lag), mask=c_in, other=0.0).to(tl.float32)
        src_t = ts - lag
        valid = t_in & (src_t >= 0)
        if has_pos != 0:
            valid = valid & (cur_pos >= lag)
        if lag == 0:
            x_src = x_curr
        else:
            x_src = tl.load(
                x_ptr + batch_base + src_t[:, None] * channels + cs[None, :],
                mask=valid[:, None] & c_in[None, :],
                other=0.0,
            ).to(tl.float32)
        if has_mask != 0:
            m = tl.load(mask_ptr + b * seq_len + src_t, mask=valid, other=0.0).to(tl.float32)
            x_src = x_src * m[:, None]
        acc += tl.where(valid[:, None], x_src * w_lag[None, :], 0.0)

    # Match upstream's conv-output dtype rounding before optional residual addition / output cast.
    y = (acc * inv_scale).to(x_ptr.dtype.element_ty)
    if HAS_RES:
        r = tl.load(res_ptr + off, mask=mask_tc, other=0.0).to(tl.float32)
        out = (y.to(tl.float32) + r).to(out_ptr.dtype.element_ty)
    else:
        out = y.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + off, out, mask=mask_tc)


@triton.jit(do_not_specialize=["seq_len", "has_mask", "has_pos", "store_dres"])
def _short_conv_bwd_dx_kernel(
    dy_ptr,
    w_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    dres_ptr,
    seq_len,
    channels,
    inv_scale,
    has_mask,
    has_pos,
    store_dres,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """Exact input gradient for fused short conv (+ optional cast store of dy into dres)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    ts = pid_t * BT + tl.arange(0, BT)
    cs = pid_c * BC + tl.arange(0, BC)
    t_in = ts < seq_len
    c_in = cs < channels

    batch_base = b * seq_len * channels
    off = batch_base + ts[:, None] * channels + cs[None, :]
    mask_tc = t_in[:, None] & c_in[None, :]
    dy_curr = tl.load(dy_ptr + off, mask=mask_tc, other=0.0).to(tl.float32)
    if store_dres != 0:
        tl.store(dres_ptr + off, dy_curr.to(dres_ptr.dtype.element_ty), mask=mask_tc)

    conv_acc = tl.zeros((BT, BC), dtype=tl.float32)
    for lag in tl.static_range(K):
        w_lag = tl.load(w_ptr + cs * K + (K - 1 - lag), mask=c_in, other=0.0).to(tl.float32)
        dst_t = ts + lag
        valid = t_in & (dst_t < seq_len)
        if has_pos != 0:
            dst_pos = tl.load(pos_ptr + dst_t, mask=valid, other=0).to(tl.int64)
            valid = valid & (dst_pos >= lag)
        if lag == 0:
            dy_dst = dy_curr
        else:
            dy_dst = tl.load(
                dy_ptr + batch_base + dst_t[:, None] * channels + cs[None, :],
                mask=valid[:, None] & c_in[None, :],
                other=0.0,
            ).to(tl.float32)
        conv_acc += tl.where(valid[:, None], dy_dst * w_lag[None, :], 0.0)

    if has_mask != 0:
        m = tl.load(mask_ptr + b * seq_len + ts, mask=t_in, other=0.0).to(tl.float32)
        conv_acc = conv_acc * m[:, None]

    dx = ((dy_curr + conv_acc) * inv_scale).to(dx_ptr.dtype.element_ty)
    tl.store(dx_ptr + off, dx, mask=mask_tc)


def _short_conv_weight_grad(
    x: torch.Tensor,
    dy: torch.Tensor,
    conv_mask: torch.Tensor | None,
    doc_pos: torch.Tensor | None,
    kernel_size: int,
    inv_scale: float,
) -> torch.Tensor:
    """Deterministic fp32 weight gradient in conv1d's ``[C, K]`` layout, accumulated over token chunks."""
    _, seq_len, channels = x.shape
    dw = torch.zeros((channels, kernel_size), device=x.device, dtype=torch.float32)
    for t0 in range(0, seq_len, _DW_CHUNK_TOKENS):
        t1 = min(t0 + _DW_CHUNK_TOKENS, seq_len)
        dy_c = dy[:, t0:t1, :].float()
        for lag in range(kernel_size):
            s0 = max(t0 - lag, 0)
            if t1 - lag <= s0:
                continue
            # Destination tokens [s0 + lag, t1) read source tokens [s0, t1 - lag).
            x_src = x[:, s0 : t1 - lag, :].float()
            if conv_mask is not None:
                x_src = x_src * conv_mask[:, s0 : t1 - lag, None].float()
            dy_slice = dy_c[:, s0 + lag - t0 :, :]
            if doc_pos is not None:
                dy_slice = dy_slice * (doc_pos[s0 + lag : t1] >= lag).float()[None, :, None]
            dw[:, kernel_size - 1 - lag] += (dy_slice * x_src).sum(dim=(0, 1)) * inv_scale
    return dw


_launch_short_conv_fwd = CachedTritonLauncher(_short_conv_fwd_kernel)
_launch_short_conv_bwd_dx = CachedTritonLauncher(_short_conv_bwd_dx_kernel)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_mask: torch.Tensor | None,
        doc_pos: torch.Tensor | None,
        inv_scale: float,
        residual_add: torch.Tensor | None,
        out_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        m_c = _conv_mask_fp32(conv_mask)
        p_c = doc_pos.to(torch.int64).contiguous() if doc_pos is not None else None
        r_c = residual_add.contiguous() if residual_add is not None else None
        target_dtype = x_c.dtype if out_dtype is None else out_dtype

        batch, seq_len, channels = x_c.shape
        kernel_size = w_c.shape[1]
        out = torch.empty(x_c.shape, device=x_c.device, dtype=target_dtype)

        if batch > 0 and seq_len > 0 and channels > 0:
            bc = min(_BC, triton.next_power_of_2(channels))
            grid = (triton.cdiv(seq_len, _BT), triton.cdiv(channels, bc), batch)
            m_arg = m_c if m_c is not None else device_placeholder(x_c.device, torch.float32)
            p_arg = p_c if p_c is not None else device_placeholder(x_c.device, torch.int64)
            has_res = r_c is not None
            r_arg = r_c if has_res else x_c
            _launch_short_conv_fwd(
                x_c.device.index or 0,
                grid,
                (x_c.dtype, w_c.dtype, r_arg.dtype, target_dtype, channels, kernel_size, has_res, bc),
                (
                    x_c,
                    w_c,
                    m_arg,
                    p_arg,
                    r_arg,
                    out,
                    seq_len,
                    channels,
                    inv_scale,
                    1 if m_c is not None else 0,
                    1 if p_c is not None else 0,
                    has_res,
                    kernel_size,
                    _BT,
                    bc,
                ),
                _LAUNCH_WARPS_4,
            )

        ctx.save_for_backward(x_c if ctx.needs_input_grad[1] else None, w_c, m_c, p_c)
        ctx.meta = (x_c.shape, x_c.dtype, r_c.dtype if r_c is not None else None, inv_scale)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c, m_c, p_c = ctx.saved_tensors
        x_shape, x_dtype, res_dtype, inv_scale = ctx.meta
        dy = grad_out.contiguous()
        batch, seq_len, channels = x_shape
        kernel_size = w_c.shape[1]
        dx = torch.empty(x_shape, device=dy.device, dtype=x_dtype)

        need_dres = res_dtype is not None and ctx.needs_input_grad[5]
        # Zero-copy when residual and grad_out share dtype; else fuse cast store into the dx kernel.
        if need_dres and res_dtype is dy.dtype:
            dres = dy
            store_dres = 0
            dres_arg = dx
        elif need_dres:
            dres = torch.empty(x_shape, device=dy.device, dtype=res_dtype)
            store_dres = 1
            dres_arg = dres
        else:
            dres = None
            store_dres = 0
            dres_arg = dx

        if batch > 0 and seq_len > 0 and channels > 0:
            bc = min(_BC, triton.next_power_of_2(channels))
            grid = (triton.cdiv(seq_len, _BT), triton.cdiv(channels, bc), batch)
            m_arg = m_c if m_c is not None else device_placeholder(dy.device, torch.float32)
            p_arg = p_c if p_c is not None else device_placeholder(dy.device, torch.int64)
            _launch_short_conv_bwd_dx(
                dy.device.index or 0,
                grid,
                (dy.dtype, w_c.dtype, x_dtype, dres_arg.dtype, channels, kernel_size, bc),
                (
                    dy,
                    w_c,
                    m_arg,
                    p_arg,
                    dx,
                    dres_arg,
                    seq_len,
                    channels,
                    inv_scale,
                    1 if m_c is not None else 0,
                    1 if p_c is not None else 0,
                    store_dres,
                    kernel_size,
                    _BT,
                    bc,
                ),
                _LAUNCH_WARPS_4,
            )

        dw = (
            _short_conv_weight_grad(x_c, dy, m_c, p_c, kernel_size, inv_scale).to(w_c.dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return dx, dw, None, None, None, dres, None


def fused_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    conv_mask: torch.Tensor | None,
    doc_pos: torch.Tensor | None,
    inv_scale: float,
    *,
    residual_add: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused ``((causal_conv1d(masked(x), weight) + x) * inv_scale [+ residual_add]).to(out_dtype)`` in ``[B, T, C]``."""
    return _FusedShortConv.apply(hidden_states, weight, conv_mask, doc_pos, float(inv_scale), residual_add, out_dtype)


@triton.jit(do_not_specialize=["seq_len", "num_heads", "has_mask", "has_pos"])
def _dyn_short_conv_fwd_kernel(
    x_ptr,
    sw_ptr,
    dw_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    num_heads,
    head_dim,
    inv_scale,
    has_mask,
    has_pos,
    K: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    """Fused [B, T, H*D] dynamic short conv without materializing 5D unfolded windows."""
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    channels = num_heads * head_dim
    ts = pid_t * BT + tl.arange(0, BT)
    ds = tl.arange(0, BD)
    t_in = ts < seq_len
    d_in = ds < head_dim
    cs = h * head_dim + ds

    batch_base = b * seq_len * channels
    x_curr = tl.load(
        x_ptr + batch_base + ts[:, None] * channels + cs[None, :], mask=t_in[:, None] & d_in[None, :], other=0.0
    ).to(tl.float32)

    acc = x_curr
    cur_pos = tl.zeros((BT,), dtype=tl.int64)
    if has_pos != 0:
        cur_pos = tl.load(pos_ptr + ts, mask=t_in, other=0).to(tl.int64)

    dw_batch_base = b * seq_len * num_heads * K
    for lag in tl.static_range(K):
        w_stat = tl.load(sw_ptr + lag * channels + cs, mask=d_in, other=0.0).to(tl.float32)
        w_dyn = tl.load(dw_ptr + dw_batch_base + (ts * num_heads + h) * K + lag, mask=t_in, other=0.0).to(tl.float32)
        src_t = ts - lag
        valid = t_in & (src_t >= 0)
        if has_pos != 0:
            valid = valid & (cur_pos >= lag)
        if lag == 0:
            x_src = x_curr
        else:
            x_src = tl.load(
                x_ptr + batch_base + src_t[:, None] * channels + cs[None, :],
                mask=valid[:, None] & d_in[None, :],
                other=0.0,
            ).to(tl.float32)
        if has_mask != 0:
            m = tl.load(mask_ptr + b * seq_len + src_t, mask=valid, other=0.0).to(tl.float32)
            x_src = x_src * m[:, None]
        w_eff = w_stat[None, :] + w_dyn[:, None]
        acc += tl.where(valid[:, None], x_src * w_eff, 0.0)

    out = (acc * inv_scale).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + batch_base + ts[:, None] * channels + cs[None, :], out, mask=t_in[:, None] & d_in[None, :])


@triton.jit(do_not_specialize=["seq_len", "num_heads", "has_mask", "has_pos"])
def _dyn_short_conv_bwd_kernel(
    x_ptr,
    sw_ptr,
    dw_ptr,
    mask_ptr,
    pos_ptr,
    dy_ptr,
    dx_ptr,
    ddw_ptr,
    seq_len,
    num_heads,
    head_dim,
    inv_scale,
    has_mask,
    has_pos,
    K: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    """Single-pass atomic-free backward for dynamic short conv: computes dx and d_dynamic_weights."""
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    channels = num_heads * head_dim
    ts = pid_t * BT + tl.arange(0, BT)
    ds = tl.arange(0, BD)
    t_in = ts < seq_len
    d_in = ds < head_dim
    cs = h * head_dim + ds

    batch_base = b * seq_len * channels
    dw_batch_base = b * seq_len * num_heads * K

    dy_curr = tl.load(
        dy_ptr + batch_base + ts[:, None] * channels + cs[None, :], mask=t_in[:, None] & d_in[None, :], other=0.0
    ).to(tl.float32)

    cur_pos = tl.zeros((BT,), dtype=tl.int64)
    if has_pos != 0:
        cur_pos = tl.load(pos_ptr + ts, mask=t_in, other=0).to(tl.int64)

    conv_acc = tl.zeros((BT, BD), dtype=tl.float32)
    for lag in tl.static_range(K):
        w_stat = tl.load(sw_ptr + lag * channels + cs, mask=d_in, other=0.0).to(tl.float32)

        # 1. d_dynamic_weights[b, t, h, lag] = inv_scale * sum_d dy[b, t, h, d] * x_masked[b, t - lag, h, d]
        src_t = ts - lag
        src_valid = t_in & (src_t >= 0)
        if has_pos != 0:
            src_valid = src_valid & (cur_pos >= lag)
        x_src = tl.load(
            x_ptr + batch_base + src_t[:, None] * channels + cs[None, :],
            mask=src_valid[:, None] & d_in[None, :],
            other=0.0,
        ).to(tl.float32)
        if has_mask != 0:
            m_src = tl.load(mask_ptr + b * seq_len + src_t, mask=src_valid, other=0.0).to(tl.float32)
            x_src = x_src * m_src[:, None]
        ddw = tl.sum(tl.where(src_valid[:, None], dy_curr * x_src, 0.0), axis=1) * inv_scale
        tl.store(ddw_ptr + dw_batch_base + (ts * num_heads + h) * K + lag, ddw.to(ddw_ptr.dtype.element_ty), mask=t_in)

        # 2. dx conv contribution from future token dst_t = t + lag
        dst_t = ts + lag
        dst_valid = t_in & (dst_t < seq_len)
        if has_pos != 0:
            dst_pos = tl.load(pos_ptr + dst_t, mask=dst_valid, other=0).to(tl.int64)
            dst_valid = dst_valid & (dst_pos >= lag)
        if lag == 0:
            dy_dst = dy_curr
        else:
            dy_dst = tl.load(
                dy_ptr + batch_base + dst_t[:, None] * channels + cs[None, :],
                mask=dst_valid[:, None] & d_in[None, :],
                other=0.0,
            ).to(tl.float32)
        w_dyn_dst = tl.load(dw_ptr + dw_batch_base + (dst_t * num_heads + h) * K + lag, mask=dst_valid, other=0.0).to(
            tl.float32
        )
        w_eff_dst = w_stat[None, :] + w_dyn_dst[:, None]
        conv_acc += tl.where(dst_valid[:, None], dy_dst * w_eff_dst, 0.0)

    if has_mask != 0:
        m_cur = tl.load(mask_ptr + b * seq_len + ts, mask=t_in, other=0.0).to(tl.float32)
        conv_acc = conv_acc * m_cur[:, None]

    dx = ((dy_curr + conv_acc) * inv_scale).to(dx_ptr.dtype.element_ty)
    tl.store(dx_ptr + batch_base + ts[:, None] * channels + cs[None, :], dx, mask=t_in[:, None] & d_in[None, :])


_launch_dyn_short_conv_fwd = CachedTritonLauncher(_dyn_short_conv_fwd_kernel)
_launch_dyn_short_conv_bwd = CachedTritonLauncher(_dyn_short_conv_bwd_kernel)


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        conv_mask: torch.Tensor | None,
        doc_pos: torch.Tensor | None,
        inv_scale: float,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        sw_c = static_weight.contiguous()
        dw_c = dynamic_weights.contiguous()
        m_c = _conv_mask_fp32(conv_mask)
        p_c = doc_pos.to(torch.int64).contiguous() if doc_pos is not None else None

        batch, seq_len, channels = x_c.shape
        kernel_size = sw_c.shape[0]
        num_heads = dw_c.shape[2]
        head_dim = channels // num_heads
        out = torch.empty_like(x_c)

        if batch > 0 and seq_len > 0 and channels > 0:
            bd = triton.next_power_of_2(head_dim)
            grid = (triton.cdiv(seq_len, _BT), num_heads, batch)
            m_arg = m_c if m_c is not None else device_placeholder(x_c.device, torch.float32)
            p_arg = p_c if p_c is not None else device_placeholder(x_c.device, torch.int64)
            _launch_dyn_short_conv_fwd(
                x_c.device.index or 0,
                grid,
                (x_c.dtype, sw_c.dtype, dw_c.dtype, head_dim, kernel_size, bd),
                (
                    x_c,
                    sw_c,
                    dw_c,
                    m_arg,
                    p_arg,
                    out,
                    seq_len,
                    num_heads,
                    head_dim,
                    inv_scale,
                    1 if m_c is not None else 0,
                    1 if p_c is not None else 0,
                    kernel_size,
                    _BT,
                    bd,
                ),
                _LAUNCH_WARPS_4,
            )

        ctx.save_for_backward(x_c, sw_c, dw_c, m_c, p_c)
        ctx.inv_scale = inv_scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sw_c, dw_c, m_c, p_c = ctx.saved_tensors
        dy = grad_out.contiguous()
        batch, seq_len, channels = x_c.shape
        kernel_size = sw_c.shape[0]
        num_heads = dw_c.shape[2]
        head_dim = channels // num_heads
        dx = torch.empty_like(x_c)
        ddw = torch.empty_like(dw_c)

        if batch > 0 and seq_len > 0 and channels > 0:
            bd = triton.next_power_of_2(head_dim)
            grid = (triton.cdiv(seq_len, _BT), num_heads, batch)
            m_arg = m_c if m_c is not None else device_placeholder(dy.device, torch.float32)
            p_arg = p_c if p_c is not None else device_placeholder(dy.device, torch.int64)
            _launch_dyn_short_conv_bwd(
                dy.device.index or 0,
                grid,
                (x_c.dtype, sw_c.dtype, dw_c.dtype, dy.dtype, head_dim, kernel_size, bd),
                (
                    x_c,
                    sw_c,
                    dw_c,
                    m_arg,
                    p_arg,
                    dy,
                    dx,
                    ddw,
                    seq_len,
                    num_heads,
                    head_dim,
                    ctx.inv_scale,
                    1 if m_c is not None else 0,
                    1 if p_c is not None else 0,
                    kernel_size,
                    _BT,
                    bd,
                ),
                _LAUNCH_WARPS_4,
            )

        dsw = None
        if ctx.needs_input_grad[1]:
            # static_weight is [K, C] ordered by lag directly (transpose + reverse of conv1d layout).
            dw_conv = _short_conv_weight_grad(x_c, dy, m_c, p_c, kernel_size, ctx.inv_scale)
            dsw = dw_conv.flip(-1).transpose(0, 1).contiguous().to(sw_c.dtype)
        return dx, dsw, ddw, None, None, None


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    conv_mask: torch.Tensor | None,
    doc_pos: torch.Tensor | None,
    inv_scale: float,
) -> torch.Tensor:
    """Fused dynamic short causal convolution + residual + scale in ``[B, T, H*D]`` layout."""
    return _FusedDynamicShortConv.apply(
        hidden_states, static_weight, dynamic_weights, conv_mask, doc_pos, float(inv_scale)
    )


def warm_short_conv_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    channels: int,
    kernel_size: int,
    *,
    warm_residual_variants: bool = False,
) -> None:
    """Compile the short-conv forward and input-gradient kernels at ``channels``, forward and backward."""
    x = torch.zeros(1, 8, channels, device=device, dtype=dtype, requires_grad=True)
    w = torch.zeros(channels, kernel_size, device=device, dtype=weight_dtype)
    out = fused_short_conv(x, w, None, None, 1.0)
    torch.autograd.grad(out, (x,), torch.ones_like(out))
    if warm_residual_variants:
        # Site 1a: boundary post_attn_conv -> fp32 (no residual add)
        out_f = fused_short_conv(x, w, None, None, 1.0, out_dtype=torch.float32)
        torch.autograd.grad(out_f, (x,), torch.ones_like(out_f))
        # Site 1b: non-boundary post_attn_conv + dtype block_residual -> fp32
        res_dt = torch.zeros_like(x, requires_grad=True)
        out_r1 = fused_short_conv(x, w, None, None, 1.0, residual_add=res_dt, out_dtype=torch.float32)
        torch.autograd.grad(out_r1, (x, res_dt), torch.ones_like(out_r1))
        # Site 1c (fp32 masters + autocast): bf16 conv + fp32 residual -> fp32
        res_f = torch.zeros(1, 8, channels, device=device, dtype=torch.float32, requires_grad=True)
        if dtype != torch.float32:
            out_r3 = fused_short_conv(x, w, None, None, 1.0, residual_add=res_f, out_dtype=torch.float32)
            torch.autograd.grad(out_r3, (x, res_f), torch.ones_like(out_r3))
        # Site 2: post_mlp_conv + fp32 residual -> dtype
        out_r2 = fused_short_conv(x, w, None, None, 1.0, residual_add=res_f, out_dtype=dtype)
        torch.autograd.grad(out_r2, (x, res_f), torch.ones_like(out_r2))


def warm_dynamic_short_conv_kernels(
    device: torch.device,
    dtype: torch.dtype,
    sw_dtype: torch.dtype,
    dw_dtype: torch.dtype,
    head_dim: int,
    kernel_size: int,
) -> None:
    """Compile the dynamic short-conv kernels at ``head_dim`` (no-op above 256), forward and backward."""
    if head_dim > 256:
        return
    x = torch.zeros(1, 8, head_dim, device=device, dtype=dtype, requires_grad=True)
    sw = torch.zeros(kernel_size, head_dim, device=device, dtype=sw_dtype)
    dw = torch.zeros(1, 8, 1, kernel_size, device=device, dtype=dw_dtype, requires_grad=True)
    out = fused_dynamic_short_conv(x, sw, dw, None, None, 1.0)
    torch.autograd.grad(out, (x, dw), torch.ones_like(out))
