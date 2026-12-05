"""Causal sliding-window GQA in Triton on SM100/SM103 (bf16, equal Q/K lengths).

Writes ``[B, S, Hq, D]`` via 4D TMA and runs atomic-free K-stationary ``dV`` and warp-specialized ``dK``/``dQ``
with full-rate ``M=128`` ``tcgen05`` tiles, keeping forward and backward bitwise deterministic."""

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
_SM_MAJOR = 10  # Tiles sized to SM100/SM103's 227 KiB shared memory per block.
_TMA_ALIGNMENT = 16  # TMA descriptor base and row strides sit on 16-byte boundaries.
_LOG2E = 1.4426950408889634
_DELTA_ROWS = 16


class LaunchConfig(NamedTuple):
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


# SM100/SM103 verified (D=256, GROUP=2, bf16): fwd 192.6 KiB/203r, dV 192.3 KiB/189r, dK 208.6 KiB/128r,
# dQ 209.1 KiB/128r; all <= 512 TMEM, 0 spills, full-rate M=128 tcgen05 MMAs.
DEFAULT_CONFIG = LaunchConfig(128, 64, 2, 64, 128, 2, 32, 128, 2, 128, 32, 2, 8)


# Sequence length, window, and head count vary across models and calls; unspecialized, one binary serves them all.
@triton.jit(do_not_specialize=["S", "WINDOW", "H_Q"])
def _sliding_forward_kernel(
    q_desc, k_desc, v_desc, o_desc, lse_ptr, qk_scale, S, WINDOW, H_Q,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):  # fmt: skip
    m0, bh = tl.program_id(0) * BLOCK_M, tl.program_id(1)
    b, h, bkv = bh // H_Q, bh % H_Q, bh // GROUP
    offs_m = m0 + tl.arange(0, BLOCK_M)

    q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    k_start = (tl.maximum(0, m0 - WINDOW + 1) // BLOCK_N) * BLOCK_N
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
    b, h = bh // H_Q, bh % H_Q
    offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs_m < S
    row_stride = H_Q.to(tl.int64) * D
    offsets = (
        b.to(tl.int64) * S * row_stride
        + offs_m[:, None].to(tl.int64) * row_stride
        + h.to(tl.int64) * D
        + tl.arange(0, D)[None, :]
    )
    o = tl.load(o_ptr + offsets, mask=mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_ptr + offsets, mask=mask[:, None], other=0.0).to(tl.float32)
    tl.store(delta_ptr + bh.to(tl.int64) * S + offs_m, tl.sum(o * do, 1), mask=mask)


@triton.jit(do_not_specialize=["S", "WINDOW", "H_KV"])
def _sliding_dv_kernel(
    q_desc, k_desc, do_desc, dv_desc, lse_ptr, qk_scale, S, WINDOW, H_KV,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):  # fmt: skip
    n0, bkv = tl.program_id(0) * BLOCK_N, tl.program_id(1)
    b, h_base, bh_base = bkv // H_KV, (bkv % H_KV) * GROUP, bkv * GROUP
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
        bh, h, m0 = bh_base + g, h_base + g, q_start + (j // GROUP) * BLOCK_M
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
    q_desc, k_desc, v_desc, do_desc, dk_desc, lse_ptr, delta_ptr, qk_scale, sm_scale, S, WINDOW, H_KV,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):  # fmt: skip
    bkv = tl.program_id(0)
    b, h_base, bh_base, n0 = bkv // H_KV, (bkv % H_KV) * GROUP, bkv * GROUP, tl.program_id(1) * BLOCK_N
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
        bh, h, m0 = bh_base + g, h_base + g, q_start + (j // GROUP) * BLOCK_M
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
    q_desc, k_desc, v_desc, do_ptr, dq_desc, lse_ptr, delta_ptr, qk_scale, sm_scale, S, WINDOW, H_Q,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):  # fmt: skip
    bh = tl.program_id(0)
    b, h, bkv, m0 = bh // H_Q, bh % H_Q, bh // GROUP, tl.program_id(1) * BLOCK_M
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

    k_start = (tl.maximum(0, m0 - WINDOW + 1) // BLOCK_N) * BLOCK_N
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
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % _TMA_ALIGNMENT == 0 else tensor.clone()


def _bhsd(tensor: torch.Tensor, rows: int) -> TensorDescriptor:
    b, h, s, d = tensor.shape
    return TensorDescriptor.from_tensor(tensor.view(b * h, s, d), [1, rows, d])


def _bshd(tensor: torch.Tensor, rows: int) -> TensorDescriptor:
    return TensorDescriptor.from_tensor(tensor, [1, rows, 1, tensor.shape[-1]])


def _device_ctx(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _kw(group: int, dim: int, rows: int, keys: int, stages: int, warps: int) -> dict[str, int]:
    meta = {"GROUP": group, "D": dim, "BLOCK_M": rows, "BLOCK_N": keys, "NUM_STAGES": stages}
    return meta | {"num_warps": warps, "num_stages": stages}


class _SlidingWindowAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, window: int, scale: float, config: LaunchConfig):
        query, key, value = (_tma_ready(t) for t in (query, key, value))
        batch, heads, seq, dim = query.shape
        out = torch.empty((batch, seq, heads, dim), dtype=query.dtype, device=query.device)
        lse = torch.empty((batch, heads, seq), dtype=torch.float32, device=query.device)
        r, k, st = config.forward_rows, config.forward_keys, config.forward_stages
        kw = _kw(heads // key.shape[1], dim, r, k, st, config.warps)
        with _device_ctx(query.device):
            if query.device.type == "cuda":
                torch.cuda.current_stream(query.device).query()
            descs = (_bhsd(query, r), _bhsd(key, k), _bhsd(value, k), _bshd(out, r))
            _sliding_forward_kernel[(triton.cdiv(seq, r), batch * heads)](
                *descs, lse, scale * _LOG2E, seq, window, heads, **kw
            )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.window, ctx.scale, ctx.config = window, scale, config
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value, out, lse = ctx.saved_tensors
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        window, scale, config = ctx.window, ctx.scale, ctx.config
        grad = _tma_ready(grad)
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group, qk_scale = heads // kv_heads, scale * _LOG2E
        d_query = d_key = d_value = None
        with _device_ctx(query.device):
            if query.device.type == "cuda":
                torch.cuda.current_stream(query.device).query()
            shared_k_desc = (
                _bhsd(key, config.dv_keys) if (needs_v and needs_k and config.dv_keys == config.dk_keys) else None
            )
            if needs_v:
                d_value = torch.empty_like(value)
                r, k, st = config.dv_rows, config.dv_keys, config.dv_stages
                k_desc = shared_k_desc if shared_k_desc is not None else _bhsd(key, k)
                descs = (_bhsd(query, r), k_desc, _bshd(grad, r), _bhsd(d_value, k))
                kw = _kw(group, dim, r, k, st, config.warps)
                _sliding_dv_kernel[(triton.cdiv(seq, k), batch * kv_heads)](
                    *descs, lse, qk_scale, seq, window, kv_heads, **kw
                )
            if needs_q or needs_k:
                delta = torch.empty_like(lse)
                _sliding_delta_kernel[(batch * heads, triton.cdiv(seq, _DELTA_ROWS))](
                    out, grad, delta, seq, heads, D=dim, BLOCK_M=_DELTA_ROWS
                )
                tail = (lse, delta, qk_scale, scale, seq, window)
                if needs_k:
                    d_key = torch.empty_like(key)
                    r, k, st = config.dk_rows, config.dk_keys, config.dk_stages
                    k_desc = shared_k_desc if shared_k_desc is not None else _bhsd(key, k)
                    descs = (_bhsd(query, r), k_desc, _bhsd(value, k), _bshd(grad, r), _bhsd(d_key, k))
                    kw = _kw(group, dim, r, k, st, config.warps)
                    _sliding_dk_kernel[(batch * kv_heads, triton.cdiv(seq, k))](*descs, *tail, kv_heads, **kw)
                if needs_q:
                    d_query = torch.empty_like(query)
                    r, k, st = config.dq_rows, config.dq_keys, config.dq_stages
                    descs = (_bhsd(query, r), _bhsd(key, k), _bhsd(value, k), grad, _bhsd(d_query, r))
                    kw = _kw(group, dim, r, k, st, config.warps)
                    _sliding_dq_kernel[(batch * heads, triton.cdiv(seq, r))](*descs, *tail, heads, **kw)
        return d_query, d_key, d_value, None, None, None


def supports_sliding_window_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, window: int
) -> bool:
    """Whether ``[B, H, S, D]`` inputs are plain bf16 SM100/SM103 CUDA tensors with supported dim, window, and GQA."""
    if window < 1 or not all(type(t) is torch.Tensor and t.is_cuda and t.dim() == 4 for t in (query, key, value)):
        return False
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    return (
        query.dtype == key.dtype == value.dtype == DTYPE
        and dim in SUPPORTED_HEAD_DIMS
        and batch > 0
        and heads > 0
        and kv_heads > 0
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
    """Causal sliding-window attention on ``[B, H, S, D]`` inputs (``window >= 1``); returns contiguous ``[B, S, Hq, D]``."""
    if window < 1:
        raise ValueError(f"sliding_window_attention requires window >= 1, got {window}")
    b, heads, s, dim = query.shape
    kvh = key.shape[1]
    if (
        b <= 0
        or heads <= 0
        or kvh <= 0
        or s <= 0
        or dim not in SUPPORTED_HEAD_DIMS
        or key.shape != value.shape
        or key.shape != (b, kvh, s, dim)
    ):
        raise ValueError(
            f"sliding_window_attention takes non-empty [B, H, S, D] query, key and value of one length and head width in "
            f"{SUPPORTED_HEAD_DIMS}, got query {tuple(query.shape)}, key {tuple(key.shape)}, value {tuple(value.shape)}"
        )
    if heads % kvh:
        raise ValueError(f"sliding_window_attention: {heads} query heads do not group over {kvh} KV heads")
    return _SlidingWindowAttention.apply(query, key, value, int(window), float(scale), config)


def warm_sliding_window_attention(
    heads: int, kv_heads: int, head_dim: int, window: int, *,
    dtype: torch.dtype, device: torch.device, config: LaunchConfig = DEFAULT_CONFIG,
) -> bool:  # fmt: skip
    """Compile forward and backward binaries for this geometry once and synchronize; returns ``False`` if unsupported."""
    seq = max(config.forward_rows, config.dv_keys, config.dk_keys, config.dq_rows)
    inputs = [
        torch.zeros(1, c, seq, head_dim, dtype=dtype, device=device, requires_grad=True)
        for c in (heads, kv_heads, kv_heads)
    ]
    if not supports_sliding_window_attention(*inputs, window):
        return False
    sliding_window_attention(*inputs, window, 1.0, config=config).sum().backward()
    torch.cuda.synchronize(device)
    return True
