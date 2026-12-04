"""Causal sliding-window grouped-query attention in Triton on SM100/SM103 in bf16, over equal query and key lengths.

Writes ``[B, S, Hq, D]`` directly via 4D TMA and runs K-stationary ``dV``, warp-specialized ``dK``, and
warp-specialized ``dQ`` launches with full-rate ``M=128`` ``tcgen05`` tiles and no atomics, keeping forward and
backward bitwise deterministic without layout-transpose copies."""

from __future__ import annotations

import contextlib
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.tools.tensor_descriptor import TensorDescriptor

SUPPORTED_HEAD_DIMS = (64, 128, 256)
DTYPE = torch.bfloat16
# The tiles are sized to SM100/SM103's 227 KiB of shared memory per block (including warp-specialized TMA buffers).
_SM_MAJOR = 10
# A TMA descriptor's base and row strides sit on 16-byte boundaries.
_TMA_ALIGNMENT = 16
_LOG2E = 1.4426950408889634
_DELTA_ROWS = 16


class LaunchConfig(NamedTuple):
    """Query/key block sizes, pipeline depths, and warp count for the sliding-window TMA kernels."""

    forward_rows: int
    forward_keys: int
    forward_stages: int
    dv_rows: int
    dv_keys: int
    dv_stages: int
    dk_rows: int
    dk_keys: int
    dk_stages: int
    dq_rows: int
    dq_keys: int
    dq_stages: int
    warps: int


# SM100/SM103 verified (ptxas-blackwell + B300 shootout at D=256, GROUP=2, bf16):
# forward 192.6 KiB / 203 regs; dV 192.3 KiB / 189 regs; warp-specialized dK 208.6 KiB / 128 regs;
# warp-specialized dQ 209.1 KiB / 128 regs; all <= 512 TMEM, 0 spills, full-rate M=128 tcgen05 MMAs.
DEFAULT_CONFIG = LaunchConfig(
    forward_rows=128,
    forward_keys=64,
    forward_stages=2,
    dv_rows=64,
    dv_keys=128,
    dv_stages=2,
    dk_rows=32,
    dk_keys=128,
    dk_stages=2,
    dq_rows=128,
    dq_keys=32,
    dq_stages=2,
    warps=8,
)


# Sequence length, window, and head count vary across models and calls; unspecialized, one binary serves them all.
@triton.jit(do_not_specialize=["S", "WINDOW", "H_Q"])
def _sliding_forward_kernel(
    q_desc,
    k_desc,
    v_desc,
    o_desc,
    lse_ptr,
    qk_scale,
    S,
    WINDOW,
    H_Q,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    m0 = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)
    b = bh // H_Q
    h = bh % H_Q
    bkv = bh // GROUP
    offs_m = m0 + tl.arange(0, BLOCK_M)

    q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    k_lo = tl.maximum(0, m0 - WINDOW + 1)
    k_start = (k_lo // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(m0 + BLOCK_M, S)
    # Interior tiles where every (m, n) satisfies n <= m < n + WINDOW and n < S skip masking and -inf guards.
    full_lo = tl.maximum(k_start, tl.cdiv(tl.maximum(0, m0 + BLOCK_M - WINDOW), BLOCK_N) * BLOCK_N)
    full_hi = (m0 // BLOCK_N) * BLOCK_N

    for n0 in tl.range(k_start, k_end, BLOCK_N, num_stages=NUM_STAGES):
        k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
        v = v_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
        s = tl.dot(q, tl.trans(k))
        if n0 >= full_lo and n0 < full_hi:
            m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale)
            p = tl.math.exp2(s * qk_scale - m_new[:, None])
            alpha = tl.math.exp2(m_i - m_new)
        else:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < WINDOW) & (offs_n[None, :] < S)
            s_masked = tl.where(valid, s * qk_scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s_masked, 1))
            has_valid = m_new > float("-inf")
            p = tl.where(has_valid[:, None], tl.math.exp2(s_masked - m_new[:, None]), 0.0)
            alpha = tl.where(has_valid, tl.math.exp2(m_i - m_new), 1.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_desc.store([b, m0, h, 0], acc.to(o_desc.dtype).reshape(1, BLOCK_M, 1, D))
    tl.store(lse_ptr + bh.to(tl.int64) * S + offs_m, m_i + tl.math.log2(l_i), mask=offs_m < S)


@triton.jit(do_not_specialize=["S", "H_Q"])
def _sliding_delta_kernel(o_ptr, do_ptr, delta_ptr, S, H_Q, D: tl.constexpr, BLOCK_M: tl.constexpr):
    bh = tl.program_id(0)
    b = bh // H_Q
    h = bh % H_Q
    offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs_m < S
    row_stride = H_Q.to(tl.int64) * D
    offsets = b.to(tl.int64) * S * row_stride + offs_m[:, None].to(tl.int64) * row_stride + h.to(tl.int64) * D
    offsets = offsets + tl.arange(0, D)[None, :]
    o = tl.load(o_ptr + offsets, mask=mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_ptr + offsets, mask=mask[:, None], other=0.0).to(tl.float32)
    tl.store(delta_ptr + bh.to(tl.int64) * S + offs_m, tl.sum(o * do, 1), mask=mask)


@triton.jit(do_not_specialize=["S", "WINDOW", "H_KV"])
def _sliding_dv_kernel(
    q_desc,
    k_desc,
    do_desc,
    dv_desc,
    lse_ptr,
    qk_scale,
    S,
    WINDOW,
    H_KV,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    n0 = tl.program_id(0) * BLOCK_N
    bkv = tl.program_id(1)
    b = bkv // H_KV
    h_base = (bkv % H_KV) * GROUP
    bh_base = bkv * GROUP
    offs_n = n0 + tl.arange(0, BLOCK_N)

    k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    dv = tl.zeros([BLOCK_N, D], tl.float32)

    q_start = (n0 // BLOCK_M) * BLOCK_M
    q_end = tl.minimum(n0 + BLOCK_N + WINDOW - 1, S)
    q_stop = q_start + tl.cdiv(q_end - q_start, BLOCK_M) * BLOCK_M
    full_lo = tl.maximum(q_start, tl.cdiv(n0 + BLOCK_N - 1, BLOCK_M) * BLOCK_M)
    full_hi = (tl.minimum(n0 + WINDOW, S) // BLOCK_M) * BLOCK_M
    n_tiles = (q_stop - q_start) // BLOCK_M

    for j in tl.range(0, n_tiles * GROUP, num_stages=NUM_STAGES):
        g = j % GROUP
        bh = bh_base + g
        h = h_base + g
        m0 = q_start + (j // GROUP) * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        do = do_desc.load([b, m0, h, 0]).reshape(BLOCK_M, D)
        lse = tl.load(lse_ptr + bh.to(tl.int64) * S + offs_m, mask=offs_m < S, other=0.0)
        s_t = tl.dot(k, tl.trans(q))
        p_t = tl.math.exp2(s_t * qk_scale - lse[None, :])
        if m0 < full_lo or m0 >= full_hi:
            diff_t = offs_m[None, :] - offs_n[:, None]
            valid = (offs_m[None, :] < S) & (diff_t >= 0) & (diff_t < WINDOW)
            p_t = tl.where(valid, p_t, 0.0)
        dv = tl.dot(p_t.to(do.dtype), do, dv)

    dv_desc.store([bkv, n0, 0], dv.to(dv_desc.dtype).reshape(1, BLOCK_N, D))


@triton.jit(do_not_specialize=["S", "WINDOW", "H_KV"])
def _sliding_dk_kernel(
    q_desc,
    k_desc,
    v_desc,
    do_desc,
    dk_desc,
    lse_ptr,
    delta_ptr,
    qk_scale,
    sm_scale,
    S,
    WINDOW,
    H_KV,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    bkv = tl.program_id(0)
    b = bkv // H_KV
    h_base = (bkv % H_KV) * GROUP
    bh_base = bkv * GROUP
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)

    k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    v = v_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    dk = tl.zeros([BLOCK_N, D], tl.float32)

    q_start = (n0 // BLOCK_M) * BLOCK_M
    q_end = tl.minimum(n0 + BLOCK_N + WINDOW - 1, S)
    q_stop = q_start + tl.cdiv(q_end - q_start, BLOCK_M) * BLOCK_M
    full_lo = tl.maximum(q_start, tl.cdiv(n0 + BLOCK_N - 1, BLOCK_M) * BLOCK_M)
    full_hi = (tl.minimum(n0 + WINDOW, S) // BLOCK_M) * BLOCK_M
    n_tiles = (q_stop - q_start) // BLOCK_M

    for j in tl.range(0, n_tiles * GROUP, num_stages=NUM_STAGES, warp_specialize=True):
        g = j % GROUP
        bh = bh_base + g
        h = h_base + g
        m0 = q_start + (j // GROUP) * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        do = do_desc.load([b, m0, h, 0]).reshape(BLOCK_M, D)
        lse = tl.load(lse_ptr + bh.to(tl.int64) * S + offs_m, mask=offs_m < S, other=0.0)
        delta = tl.load(delta_ptr + bh.to(tl.int64) * S + offs_m, mask=offs_m < S, other=0.0)
        s_t = tl.dot(k, tl.trans(q))
        dp_t = tl.dot(v, tl.trans(do))
        p_t = tl.math.exp2(s_t * qk_scale - lse[None, :])
        if m0 < full_lo or m0 >= full_hi:
            diff_t = offs_m[None, :] - offs_n[:, None]
            valid = (offs_m[None, :] < S) & (diff_t >= 0) & (diff_t < WINDOW)
            p_t = tl.where(valid, p_t, 0.0)
        ds_t = (p_t * (dp_t - delta[None, :])).to(q.dtype)
        dk = tl.dot(ds_t, q, dk)

    dk_desc.store([bkv, n0, 0], (dk * sm_scale).to(dk_desc.dtype).reshape(1, BLOCK_N, D))


@triton.jit(do_not_specialize=["S", "WINDOW", "H_Q"])
def _sliding_dq_kernel(
    q_desc,
    k_desc,
    v_desc,
    do_ptr,
    dq_desc,
    lse_ptr,
    delta_ptr,
    qk_scale,
    sm_scale,
    S,
    WINDOW,
    H_Q,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // H_Q
    h = bh % H_Q
    bkv = bh // GROUP
    m0 = tl.program_id(1) * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)

    q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
    # Load dO once directly from [B, S, Hq, D] so warp specialization avoids a pre-loop 4D TMA reshape.
    row_stride = H_Q.to(tl.int64) * D
    do_base = b.to(tl.int64) * S * row_stride + h.to(tl.int64) * D
    do_offs = do_base + offs_m[:, None].to(tl.int64) * row_stride + tl.arange(0, D)[None, :]
    do = tl.load(do_ptr + do_offs, mask=offs_m[:, None] < S, other=0.0)
    lse = tl.load(lse_ptr + bh.to(tl.int64) * S + offs_m, mask=offs_m < S, other=0.0)
    delta = tl.load(delta_ptr + bh.to(tl.int64) * S + offs_m, mask=offs_m < S, other=0.0)
    dq = tl.zeros([BLOCK_M, D], tl.float32)

    k_lo = tl.maximum(0, m0 - WINDOW + 1)
    k_start = (k_lo // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(m0 + BLOCK_M, S)
    full_lo = tl.maximum(k_start, tl.cdiv(tl.maximum(0, m0 + BLOCK_M - WINDOW), BLOCK_N) * BLOCK_N)
    full_hi = (m0 // BLOCK_N) * BLOCK_N
    n_tiles = tl.cdiv(k_end - k_start, BLOCK_N)

    for j in tl.range(0, n_tiles, num_stages=NUM_STAGES, warp_specialize=True):
        n0 = k_start + j * BLOCK_N
        k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
        v = v_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
        s = tl.dot(q, tl.trans(k))
        dp = tl.dot(do, tl.trans(v))
        p = tl.math.exp2(s * qk_scale - lse[:, None])
        if n0 < full_lo or n0 >= full_hi:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < WINDOW) & (offs_n[None, :] < S)
            p = tl.where(valid, p, 0.0)
        ds = (p * (dp - delta[:, None])).to(k.dtype)
        dq = tl.dot(ds, k, dq)

    dq_desc.store([bh, m0, 0], (dq * sm_scale).to(dq_desc.dtype).reshape(1, BLOCK_M, D))


def _tma_ready(tensor: torch.Tensor) -> torch.Tensor:
    """Contiguous on a 16-byte-aligned base: a copy only of a strided view or of a misaligned slice."""
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % _TMA_ALIGNMENT == 0 else tensor.clone()


def _bhsd_descriptor(tensor: torch.Tensor, rows: int) -> TensorDescriptor:
    """``[B, H, S, D]`` as the ``[B * H, S, D]`` 3D TMA view, clipping and zero-filling at ``S``."""
    batch, heads, seq, dim = tensor.shape
    return TensorDescriptor.from_tensor(tensor.view(batch * heads, seq, dim), [1, rows, dim])


def _bshd_descriptor(tensor: torch.Tensor, rows: int) -> TensorDescriptor:
    """``[B, S, H, D]`` as a 4D TMA view reading/writing ``rows`` rows of one head directly without a transpose copy."""
    return TensorDescriptor.from_tensor(tensor, [1, rows, 1, tensor.shape[-1]])


def _device_ctx(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


class _SlidingWindowAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, window: int, scale: float, config: LaunchConfig):
        query, key, value = (_tma_ready(t) for t in (query, key, value))
        batch, heads, seq, dim = query.shape
        out = torch.empty((batch, seq, heads, dim), dtype=query.dtype, device=query.device)
        lse = torch.empty((batch, heads, seq), dtype=torch.float32, device=query.device)
        rows, keys = config.forward_rows, config.forward_keys
        with _device_ctx(query.device):
            _sliding_forward_kernel[(triton.cdiv(seq, rows), batch * heads)](
                _bhsd_descriptor(query, rows),
                _bhsd_descriptor(key, keys),
                _bhsd_descriptor(value, keys),
                _bshd_descriptor(out, rows),
                lse,
                scale * _LOG2E,
                seq,
                window,
                heads,
                GROUP=heads // key.shape[1],
                D=dim,
                BLOCK_M=rows,
                BLOCK_N=keys,
                NUM_STAGES=config.forward_stages,
                num_warps=config.warps,
                num_stages=config.forward_stages,
            )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.window, ctx.scale, ctx.config = window, scale, config
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value, out, lse = ctx.saved_tensors
        needs_query, needs_key, needs_value = ctx.needs_input_grad[:3]
        window, scale, config = ctx.window, ctx.scale, ctx.config
        grad = _tma_ready(grad)
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        qk_scale = scale * _LOG2E

        d_query = d_key = d_value = None
        with _device_ctx(query.device):
            if needs_value:
                d_value = torch.empty_like(value)
                _sliding_dv_kernel[(triton.cdiv(seq, config.dv_keys), batch * kv_heads)](
                    _bhsd_descriptor(query, config.dv_rows),
                    _bhsd_descriptor(key, config.dv_keys),
                    _bshd_descriptor(grad, config.dv_rows),
                    _bhsd_descriptor(d_value, config.dv_keys),
                    lse,
                    qk_scale,
                    seq,
                    window,
                    kv_heads,
                    GROUP=group,
                    D=dim,
                    BLOCK_M=config.dv_rows,
                    BLOCK_N=config.dv_keys,
                    NUM_STAGES=config.dv_stages,
                    num_warps=config.warps,
                    num_stages=config.dv_stages,
                )
            if needs_query or needs_key:
                delta = torch.empty_like(lse)
                _sliding_delta_kernel[(batch * heads, triton.cdiv(seq, _DELTA_ROWS))](
                    out, grad, delta, seq, heads, D=dim, BLOCK_M=_DELTA_ROWS
                )
                if needs_key:
                    d_key = torch.empty_like(key)
                    _sliding_dk_kernel[(batch * kv_heads, triton.cdiv(seq, config.dk_keys))](
                        _bhsd_descriptor(query, config.dk_rows),
                        _bhsd_descriptor(key, config.dk_keys),
                        _bhsd_descriptor(value, config.dk_keys),
                        _bshd_descriptor(grad, config.dk_rows),
                        _bhsd_descriptor(d_key, config.dk_keys),
                        lse,
                        delta,
                        qk_scale,
                        scale,
                        seq,
                        window,
                        kv_heads,
                        GROUP=group,
                        D=dim,
                        BLOCK_M=config.dk_rows,
                        BLOCK_N=config.dk_keys,
                        NUM_STAGES=config.dk_stages,
                        num_warps=config.warps,
                        num_stages=config.dk_stages,
                    )
                if needs_query:
                    d_query = torch.empty_like(query)
                    _sliding_dq_kernel[(batch * heads, triton.cdiv(seq, config.dq_rows))](
                        _bhsd_descriptor(query, config.dq_rows),
                        _bhsd_descriptor(key, config.dq_keys),
                        _bhsd_descriptor(value, config.dq_keys),
                        grad,
                        _bhsd_descriptor(d_query, config.dq_rows),
                        lse,
                        delta,
                        qk_scale,
                        scale,
                        seq,
                        window,
                        heads,
                        GROUP=group,
                        D=dim,
                        BLOCK_M=config.dq_rows,
                        BLOCK_N=config.dq_keys,
                        NUM_STAGES=config.dq_stages,
                        num_warps=config.warps,
                        num_stages=config.dq_stages,
                    )
        return d_query, d_key, d_value, None, None, None


def supports_sliding_window_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, window: int
) -> bool:
    """Whether :func:`sliding_window_attention` runs these ``[B, H, S, D]`` inputs: plain bf16 CUDA tensors on an
    SM100/SM103 GPU, a supported power-of-two head width up to 256, positive window, query heads a multiple of KV heads,
    and equal query/key/value lengths."""
    tensors = (query, key, value)
    if not all(type(t) is torch.Tensor and t.is_cuda and t.dim() == 4 for t in tensors):
        return False
    if window < 1:
        return False
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    return (
        query.dtype == key.dtype == value.dtype == DTYPE
        and dim in SUPPORTED_HEAD_DIMS
        and seq > 0
        and key.shape == value.shape == (batch, kv_heads, seq, dim)
        and heads % kv_heads == 0
        and torch.cuda.get_device_capability(query.device)[0] == _SM_MAJOR
    )


def sliding_window_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    window: int,
    scale: float,
    *,
    config: LaunchConfig = DEFAULT_CONFIG,
) -> torch.Tensor:
    """Causal sliding-window attention over ``[B, Hq, S, D]`` queries and ``[B, Hkv, S, D]`` keys/values with window
    ``window >= 1`` (query ``q`` attends to keys ``max(0, q - window + 1) .. q``); returns contiguous ``[B, S, Hq, D]``
    in the inputs' dtype. Raises ``ValueError`` on unsupported shapes or window."""
    if window < 1:
        raise ValueError(f"sliding_window_attention requires window >= 1, got {window}")
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    if (
        seq <= 0
        or dim not in SUPPORTED_HEAD_DIMS
        or key.shape != value.shape
        or key.shape != (batch, kv_heads, seq, dim)
    ):
        raise ValueError(
            f"sliding_window_attention takes [B, H, S, D] query, key and value of one length and head width in "
            f"{SUPPORTED_HEAD_DIMS}, got query {tuple(query.shape)}, key {tuple(key.shape)}, value {tuple(value.shape)}"
        )
    if heads % kv_heads:
        raise ValueError(f"sliding_window_attention: {heads} query heads do not group over {kv_heads} KV heads")
    return _SlidingWindowAttention.apply(query, key, value, int(window), float(scale), config)


def warm_sliding_window_attention(
    heads: int,
    kv_heads: int,
    head_dim: int,
    window: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    config: LaunchConfig = DEFAULT_CONFIG,
) -> bool:
    """Compile the forward and every backward binary of this geometry once and wait for them; ``False``, launching
    nothing, where :func:`supports_sliding_window_attention` refuses it. Rank-local."""
    seq = max(config.forward_rows, config.dv_keys, config.dk_keys, config.dq_rows)
    inputs = [
        torch.zeros(1, count, seq, head_dim, dtype=dtype, device=device, requires_grad=True)
        for count in (heads, kv_heads, kv_heads)
    ]
    if not supports_sliding_window_attention(*inputs, window):
        return False
    sliding_window_attention(*inputs, window, 1.0, config=config).sum().backward()
    torch.cuda.synchronize(device)
    return True
