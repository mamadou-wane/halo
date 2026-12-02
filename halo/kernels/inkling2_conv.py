"""Fused Triton kernels for Inkling 2 short depthwise causal convolutions and dynamic short
convolutions: fuses padding masking, packed document-boundary masking, causal taps, residual
addition, scaling, and dtype casting in one streaming pass over ``[B, T, C]``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_BT = 16
_BC = 128
_DW_CHUNK_TOKENS = 4096
# One-element int64 placeholders per device so pos_ptr keeps a fixed pointer dtype when doc_pos is None.
_pos_dummies: dict[torch.device, torch.Tensor] = {}


def _dummy_pos(device: torch.device) -> torch.Tensor:
    tensor = _pos_dummies.get(device)
    if tensor is None:
        tensor = torch.zeros(1, device=device, dtype=torch.int64)
        _pos_dummies[device] = tensor
    return tensor


@triton.jit(do_not_specialize=["seq_len", "has_mask", "has_pos"])
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    channels,
    inv_scale,
    has_mask,
    has_pos,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """Fused [B, T, C] depthwise causal conv + residual + scale without transposing."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    ts = pid_t * BT + tl.arange(0, BT)
    cs = pid_c * BC + tl.arange(0, BC)
    t_in = ts < seq_len
    c_in = cs < channels

    batch_base = b * seq_len * channels
    x_curr = tl.load(
        x_ptr + batch_base + ts[:, None] * channels + cs[None, :],
        mask=t_in[:, None] & c_in[None, :],
        other=0.0,
    ).to(tl.float32)

    acc = x_curr
    if HAS_BIAS:
        bias = tl.load(b_ptr + cs, mask=c_in, other=0.0).to(tl.float32)
        acc += bias[None, :]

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

    out = (acc * inv_scale).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + batch_base + ts[:, None] * channels + cs[None, :],
        out,
        mask=t_in[:, None] & c_in[None, :],
    )


@triton.jit(do_not_specialize=["seq_len", "has_mask", "has_pos"])
def _short_conv_bwd_dx_kernel(
    dy_ptr,
    w_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    seq_len,
    channels,
    inv_scale,
    has_mask,
    has_pos,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """Exact input gradient for fused short conv: residual unmasked, conv taps masked by conv_mask."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    ts = pid_t * BT + tl.arange(0, BT)
    cs = pid_c * BC + tl.arange(0, BC)
    t_in = ts < seq_len
    c_in = cs < channels

    batch_base = b * seq_len * channels
    dy_curr = tl.load(
        dy_ptr + batch_base + ts[:, None] * channels + cs[None, :],
        mask=t_in[:, None] & c_in[None, :],
        other=0.0,
    ).to(tl.float32)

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
    tl.store(
        dx_ptr + batch_base + ts[:, None] * channels + cs[None, :],
        dx,
        mask=t_in[:, None] & c_in[None, :],
    )


def _short_conv_param_grads(
    x: torch.Tensor,
    dy: torch.Tensor,
    conv_mask: torch.Tensor | None,
    doc_pos: torch.Tensor | None,
    kernel_size: int,
    inv_scale: float,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Deterministic FP32 weight/bias gradients (skipped completely when conv params are frozen)."""
    batch, seq_len, channels = x.shape
    dw = torch.zeros((channels, kernel_size), device=x.device, dtype=torch.float32) if need_dw else None
    db = dy.float().sum(dim=(0, 1)) * inv_scale if need_db else None
    if need_dw:
        assert dw is not None
        for t0 in range(0, seq_len, _DW_CHUNK_TOKENS):
            t1 = min(t0 + _DW_CHUNK_TOKENS, seq_len)
            dy_c = dy[:, t0:t1, :].float()
            for lag in range(kernel_size):
                s0 = max(t0 - lag, 0)
                s1 = t1 - lag
                if s1 <= s0:
                    continue
                # Destination indices [s0 + lag, s1 + lag) align with source indices [s0, s1).
                d_start = (s0 + lag) - t0
                d_end = (s1 + lag) - t0
                x_src = x[:, s0:s1, :].float()
                if conv_mask is not None:
                    x_src = x_src * conv_mask[:, s0:s1, None].float()
                dy_slice = dy_c[:, d_start:d_end, :]
                if doc_pos is not None:
                    reach = (doc_pos[s0 + lag : s1 + lag] >= lag).float()[None, :, None]
                    dy_slice = dy_slice * reach
                dw[:, kernel_size - 1 - lag] += (dy_slice * x_src).sum(dim=(0, 1)) * inv_scale
    return dw, db


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        doc_pos: torch.Tensor | None,
        inv_scale: float,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.float().contiguous()
        b_c = bias.float().contiguous() if bias is not None else None
        m_c = conv_mask.float().contiguous() if conv_mask is not None else None
        p_c = doc_pos.to(torch.int64).contiguous() if doc_pos is not None else None

        batch, seq_len, channels = x_c.shape
        kernel_size = w_c.shape[1]
        out = torch.empty_like(x_c)

        if batch > 0 and seq_len > 0 and channels > 0:
            bc = min(_BC, triton.next_power_of_2(channels))
            grid = (triton.cdiv(seq_len, _BT), triton.cdiv(channels, bc), batch)
            _short_conv_fwd_kernel[grid](
                x_c,
                w_c,
                b_c if b_c is not None else w_c,
                m_c if m_c is not None else w_c,
                p_c if p_c is not None else _dummy_pos(x_c.device),
                out,
                seq_len,
                channels,
                inv_scale,
                1 if m_c is not None else 0,
                1 if p_c is not None else 0,
                K=kernel_size,
                HAS_BIAS=b_c is not None,
                BT=_BT,
                BC=bc,
                num_warps=4,
            )

        ctx.save_for_backward(x_c, w_c, m_c, p_c)
        ctx.inv_scale = inv_scale
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c, m_c, p_c = ctx.saved_tensors
        dy = grad_out.contiguous()
        batch, seq_len, channels = x_c.shape
        kernel_size = w_c.shape[1]
        dx = torch.empty_like(x_c)

        if batch > 0 and seq_len > 0 and channels > 0:
            bc = min(_BC, triton.next_power_of_2(channels))
            grid = (triton.cdiv(seq_len, _BT), triton.cdiv(channels, bc), batch)
            _short_conv_bwd_dx_kernel[grid](
                dy,
                w_c,
                m_c if m_c is not None else w_c,
                p_c if p_c is not None else _dummy_pos(dy.device),
                dx,
                seq_len,
                channels,
                ctx.inv_scale,
                1 if m_c is not None else 0,
                1 if p_c is not None else 0,
                K=kernel_size,
                BT=_BT,
                BC=bc,
                num_warps=4,
            )

        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.bias_dtype is not None and ctx.needs_input_grad[2]
        dw, db = (None, None)
        if need_dw or need_db:
            dw_fp32, db_fp32 = _short_conv_param_grads(x_c, dy, m_c, p_c, kernel_size, ctx.inv_scale, need_dw, need_db)
            dw = dw_fp32.to(ctx.weight_dtype) if dw_fp32 is not None else None
            db = db_fp32.to(ctx.bias_dtype) if db_fp32 is not None else None
        return dx, dw, db, None, None, None


def fused_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    doc_pos: torch.Tensor | None,
    inv_scale: float,
) -> torch.Tensor:
    """Fused ``(causal_conv1d(masked(x), weight, bias) + x) * inv_scale`` in ``[B, T, C]`` layout."""
    return _FusedShortConv.apply(hidden_states, weight, bias, conv_mask, doc_pos, float(inv_scale))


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
        x_ptr + batch_base + ts[:, None] * channels + cs[None, :],
        mask=t_in[:, None] & d_in[None, :],
        other=0.0,
    ).to(tl.float32)

    acc = x_curr
    cur_pos = tl.zeros((BT,), dtype=tl.int64)
    if has_pos != 0:
        cur_pos = tl.load(pos_ptr + ts, mask=t_in, other=0).to(tl.int64)

    dw_batch_base = b * seq_len * num_heads * K
    for lag in tl.static_range(K):
        w_stat = tl.load(sw_ptr + lag * channels + cs, mask=d_in, other=0.0).to(tl.float32)
        w_dyn = tl.load(
            dw_ptr + dw_batch_base + (ts * num_heads + h) * K + lag,
            mask=t_in,
            other=0.0,
        ).to(tl.float32)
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
    tl.store(
        out_ptr + batch_base + ts[:, None] * channels + cs[None, :],
        out,
        mask=t_in[:, None] & d_in[None, :],
    )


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
        dy_ptr + batch_base + ts[:, None] * channels + cs[None, :],
        mask=t_in[:, None] & d_in[None, :],
        other=0.0,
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
        tl.store(
            ddw_ptr + dw_batch_base + (ts * num_heads + h) * K + lag,
            ddw.to(ddw_ptr.dtype.element_ty),
            mask=t_in,
        )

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
        w_dyn_dst = tl.load(
            dw_ptr + dw_batch_base + (dst_t * num_heads + h) * K + lag,
            mask=dst_valid,
            other=0.0,
        ).to(tl.float32)
        w_eff_dst = w_stat[None, :] + w_dyn_dst[:, None]
        conv_acc += tl.where(dst_valid[:, None], dy_dst * w_eff_dst, 0.0)

    if has_mask != 0:
        m_cur = tl.load(mask_ptr + b * seq_len + ts, mask=t_in, other=0.0).to(tl.float32)
        conv_acc = conv_acc * m_cur[:, None]

    dx = ((dy_curr + conv_acc) * inv_scale).to(dx_ptr.dtype.element_ty)
    tl.store(
        dx_ptr + batch_base + ts[:, None] * channels + cs[None, :],
        dx,
        mask=t_in[:, None] & d_in[None, :],
    )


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
        sw_c = static_weight.float().contiguous()
        dw_c = dynamic_weights.contiguous()
        m_c = conv_mask.float().contiguous() if conv_mask is not None else None
        p_c = doc_pos.to(torch.int64).contiguous() if doc_pos is not None else None

        batch, seq_len, channels = x_c.shape
        kernel_size = sw_c.shape[0]
        num_heads = dw_c.shape[2]
        head_dim = channels // num_heads
        out = torch.empty_like(x_c)

        if batch > 0 and seq_len > 0 and channels > 0:
            bd = triton.next_power_of_2(head_dim)
            grid = (triton.cdiv(seq_len, _BT), num_heads, batch)
            _dyn_short_conv_fwd_kernel[grid](
                x_c,
                sw_c,
                dw_c,
                m_c if m_c is not None else sw_c,
                p_c if p_c is not None else _dummy_pos(x_c.device),
                out,
                seq_len,
                num_heads,
                head_dim,
                inv_scale,
                1 if m_c is not None else 0,
                1 if p_c is not None else 0,
                K=kernel_size,
                BT=_BT,
                BD=bd,
                num_warps=4,
            )

        ctx.save_for_backward(x_c, sw_c, dw_c, m_c, p_c)
        ctx.inv_scale = inv_scale
        ctx.static_dtype = static_weight.dtype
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
            _dyn_short_conv_bwd_kernel[grid](
                x_c,
                sw_c,
                dw_c,
                m_c if m_c is not None else sw_c,
                p_c if p_c is not None else _dummy_pos(dy.device),
                dy,
                dx,
                ddw,
                seq_len,
                num_heads,
                head_dim,
                ctx.inv_scale,
                1 if m_c is not None else 0,
                1 if p_c is not None else 0,
                K=kernel_size,
                BT=_BT,
                BD=bd,
                num_warps=4,
            )

        dsw = None
        if ctx.needs_input_grad[1]:
            # static_weight is [K, C] ordered by lag directly (transpose + reverse of conv1d layout).
            dw_conv, _ = _short_conv_param_grads(x_c, dy, m_c, p_c, kernel_size, ctx.inv_scale, True, False)
            assert dw_conv is not None
            dsw = dw_conv.flip(-1).transpose(0, 1).contiguous().to(ctx.static_dtype)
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
    device: torch.device, dtype: torch.dtype, channels: int, kernel_size: int, has_bias: bool
) -> None:
    """Compile the short-conv forward and input-gradient kernels at ``channels``, forward and backward."""
    x = torch.zeros(1, 8, channels, device=device, dtype=dtype, requires_grad=True)
    w = torch.zeros(channels, kernel_size, device=device, dtype=dtype)
    b = torch.zeros(channels, device=device, dtype=dtype) if has_bias else None
    out = fused_short_conv(x, w, b, None, None, 1.0)
    torch.autograd.grad(out, (x,), torch.ones_like(out))


def warm_dynamic_short_conv_kernels(
    device: torch.device, dtype: torch.dtype, dw_dtype: torch.dtype, head_dim: int, kernel_size: int
) -> None:
    """Compile the dynamic short-conv kernels at ``head_dim`` (no-op above 256), forward and backward."""
    if head_dim > 256:
        return
    x = torch.zeros(1, 8, head_dim, device=device, dtype=dtype, requires_grad=True)
    sw = torch.zeros(kernel_size, head_dim, device=device, dtype=dtype)
    dw = torch.zeros(1, 8, 1, kernel_size, device=device, dtype=dw_dtype, requires_grad=True)
    out = fused_dynamic_short_conv(x, sw, dw, None, None, 1.0)
    torch.autograd.grad(out, (x, dw), torch.ones_like(out))
