"""Causal GQA for wide heads (Gemma 4's D=512 global layers) in Triton on SM100/SM103 (bf16, equal Q/K lengths).

Saves output and base-2 LSE; backward runs one dV and one dK+dQ launch per key block, using fp32 atomics for dQ (and
for dK/dV under a head split), so backward is non-deterministic."""

import contextlib
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.tools.tensor_descriptor import TensorDescriptor

HEAD_DIM = 512
DTYPE = torch.bfloat16
_SM_MAJOR = 10  # Tiles sized to SM100/SM103's 227 KiB shared memory per block.
_TMA_ALIGNMENT = 16  # TMA descriptor base and row strides sit on 16-byte boundaries.
_LOG2E = 1.4426950408889634
_DELTA_ROWS = 16


class LaunchConfig(NamedTuple):
    forward_rows: int
    forward_keys: int
    forward_stages: int
    key_block: int
    head_split: int
    dv_rows: int
    dv_stages: int
    dkdq_rows: int
    dkdq_stages: int
    warps: int


# B300 (16/2 heads, D=512, bf16): fwd+bwd 1.10/15.0/58.7/233 ms at 2k/8k/16k/32k; <=223.5 KiB SMEM, 0 spills.
DEFAULT_CONFIG = LaunchConfig(64, 32, 2, 64, 4, 32, 2, 16, 2, 8)
HEAD_SPLIT_8_CONFIG = DEFAULT_CONFIG._replace(head_split=8)


# Sequence length varies per call; unspecialized, one binary serves every length.
@triton.jit(do_not_specialize=["S"])
def _forward_kernel(
    q_desc, k_desc, v_desc, o_desc, lse_ptr, qk_scale, S,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):  # fmt: skip
    # Accumulate output transposed [D, BLOCK_M] so D sits on the MMA's M axis for full-rate M=128 tcgen05 instructions.
    bh = tl.program_id(0)  # heads vary fastest so GROUP query heads share KV tiles in L2
    m0 = (tl.num_programs(1) - 1 - tl.program_id(1)) * BLOCK_M  # longest rows first
    bkv = bh // GROUP
    offs_m = m0 + tl.arange(0, BLOCK_M)

    q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([D, BLOCK_M], tl.float32)
    for n0 in tl.range(0, tl.minimum(m0 + BLOCK_M, S), BLOCK_N, num_stages=NUM_STAGES):
        k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
        v = v_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        offs_n = n0 + tl.arange(0, BLOCK_N)
        s = tl.where(offs_m[:, None] >= offs_n[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[None, :]
        acc = tl.dot(tl.trans(v), tl.trans(p.to(v.dtype)), acc)
        m_i = m_new

    acc = acc / l_i[None, :]
    o_desc.store([bh, m0, 0], tl.trans(acc).to(o_desc.dtype).reshape(1, BLOCK_M, D))
    tl.store(lse_ptr + bh * S + offs_m, m_i + tl.math.log2(l_i), mask=offs_m < S)


@triton.jit(do_not_specialize=["S"])
def _delta_kernel(o_ptr, do_ptr, delta_ptr, S, D: tl.constexpr, BLOCK_M: tl.constexpr):
    bh = tl.program_id(0)
    offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs_m < S
    offsets = bh.to(tl.int64) * S * D + offs_m[:, None] * D + tl.arange(0, D)[None, :]  # int64: B*H*S*D > 2**31
    o = tl.load(o_ptr + offsets, mask=mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_ptr + offsets, mask=mask[:, None], other=0.0).to(tl.float32)
    tl.store(delta_ptr + bh * S + offs_m, tl.sum(o * do, 1), mask=mask)


@triton.jit
def _store_or_reduce(desc, offsets, tile, HSPLIT: tl.constexpr):
    if HSPLIT == 1:
        desc.store(offsets, tile)
    else:
        desc.atomic_add(offsets, tile)


@triton.jit(do_not_specialize=["S"])
def _dv_kernel(
    q_desc, k_desc, do_desc, dv_desc, lse_ptr, qk_scale, S,
    GROUP: tl.constexpr, HSPLIT: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):  # fmt: skip
    HEADS: tl.constexpr = GROUP // HSPLIT
    bkv = tl.program_id(0) // HSPLIT
    h0 = bkv * GROUP + (tl.program_id(0) % HSPLIT) * HEADS
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)

    k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    dv = tl.zeros([D, BLOCK_N], tl.float32)
    q_lo = (n0 // BLOCK_M) * BLOCK_M
    for j in tl.range(0, tl.cdiv(S - q_lo, BLOCK_M) * HEADS, num_stages=NUM_STAGES):
        bh, m0 = h0 + j % HEADS, q_lo + (j // HEADS) * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        do = do_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        lse = tl.load(lse_ptr + bh * S + offs_m, mask=offs_m < S, other=0.0)
        s_t = tl.dot(k, tl.trans(q))
        p_t = tl.math.exp2(s_t * qk_scale - lse[None, :])
        p_t = tl.where(offs_m[None, :] >= offs_n[:, None], p_t, 0.0)
        dv = tl.dot(tl.trans(do), tl.trans(p_t.to(do.dtype)), dv)

    _store_or_reduce(dv_desc, [bkv, n0, 0], tl.trans(dv).to(dv_desc.dtype).reshape(1, BLOCK_N, D), HSPLIT)


@triton.jit(do_not_specialize=["S"])
def _dkdq_kernel(
    q_desc, k_desc, v_desc, do_desc, dk_desc, dq_ptr, lse_ptr, delta_ptr, qk_scale, sm_scale, S,
    GROUP: tl.constexpr, HSPLIT: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
):  # fmt: skip
    HEADS: tl.constexpr = GROUP // HSPLIT
    bkv = tl.program_id(0) // HSPLIT
    h0 = bkv * GROUP + (tl.program_id(0) % HSPLIT) * HEADS
    n0 = tl.program_id(1) * BLOCK_N
    offs_n, offs_d = n0 + tl.arange(0, BLOCK_N), tl.arange(0, D)

    k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    v = v_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    dk = tl.zeros([D, BLOCK_N], tl.float32)
    q_lo = (n0 // BLOCK_M) * BLOCK_M
    for j in tl.range(0, tl.cdiv(S - q_lo, BLOCK_M) * HEADS, num_stages=NUM_STAGES):
        bh, m0 = h0 + j % HEADS, q_lo + (j // HEADS) * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        do = do_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        lse = tl.load(lse_ptr + bh * S + offs_m, mask=offs_m < S, other=0.0)
        delta = tl.load(delta_ptr + bh * S + offs_m, mask=offs_m < S, other=0.0)
        s_t = tl.dot(k, tl.trans(q))
        dp_t = tl.dot(v, tl.trans(do))
        p_t = tl.math.exp2(s_t * qk_scale - lse[None, :])
        p_t = tl.where(offs_m[None, :] >= offs_n[:, None], p_t, 0.0)
        ds_t = (p_t * (dp_t - delta[None, :]) * sm_scale).to(q.dtype)
        dk = tl.dot(tl.trans(q), tl.trans(ds_t), dk)
        dq_t = tl.dot(tl.trans(k), ds_t)
        dq_ptrs = dq_ptr + bh.to(tl.int64) * S * D + offs_m[None, :] * D + offs_d[:, None]
        tl.atomic_add(dq_ptrs, dq_t, mask=offs_m[None, :] < S, sem="relaxed")

    _store_or_reduce(dk_desc, [bkv, n0, 0], tl.trans(dk).to(dk_desc.dtype).reshape(1, BLOCK_N, D), HSPLIT)


def _tma_ready(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % _TMA_ALIGNMENT == 0 else tensor.clone()


def _desc(tensor: torch.Tensor, rows: int) -> TensorDescriptor:
    b, h, s, d = tensor.shape
    return TensorDescriptor.from_tensor(tensor.view(b * h, s, d), [1, rows, d])


def _head_split(group: int, config: LaunchConfig) -> int:
    split = config.head_split
    while group % split:
        split //= 2
    return split


def _key_gradient(key: torch.Tensor, split: int) -> torch.Tensor:
    return torch.empty_like(key) if split == 1 else torch.zeros(key.shape, dtype=torch.float32, device=key.device)


def _device_ctx(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


class _WideHeadAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale: float, config: LaunchConfig):
        query, key, value = (_tma_ready(t) for t in (query, key, value))
        batch, heads, seq, dim = query.shape
        out = torch.empty_like(query)
        lse = torch.empty((batch, heads, seq), dtype=torch.float32, device=query.device)
        r, k = config.forward_rows, config.forward_keys
        kw = {"GROUP": heads // key.shape[1], "D": dim, "BLOCK_M": r, "BLOCK_N": k}
        with _device_ctx(query.device):
            if query.device.type == "cuda":
                torch.cuda.current_stream(query.device).query()
            descs = (_desc(query, r), _desc(key, k), _desc(value, k), _desc(out, r))
            _forward_kernel[(batch * heads, triton.cdiv(seq, r))](
                *descs, lse, scale * _LOG2E, seq, NUM_STAGES=config.forward_stages, num_warps=config.warps, **kw
            )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.scale, ctx.config = scale, config
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value, out, lse = ctx.saved_tensors
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        scale, config = ctx.scale, ctx.config
        grad = _tma_ready(grad)
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        split = _head_split(group, config)
        kb = config.key_block
        grid = (batch * kv_heads * split, triton.cdiv(seq, kb))
        launch = {"GROUP": group, "HSPLIT": split, "D": dim, "BLOCK_N": kb, "num_warps": config.warps}

        d_value = d_query = d_key = None
        with _device_ctx(query.device):
            # Triton encodes host TMA descriptors through the driver API, which needs a current CUDA context on the
            # autograd thread before the first runtime call.
            if query.device.type == "cuda":
                torch.cuda.current_stream(query.device).query()
            if needs_v:
                d_value = _key_gradient(value, split)
                descs = (_desc(query, config.dv_rows), _desc(key, kb), _desc(grad, config.dv_rows), _desc(d_value, kb))
                _dv_kernel[grid](
                    *descs, lse, scale * _LOG2E, seq, BLOCK_M=config.dv_rows, NUM_STAGES=config.dv_stages, **launch
                )
            if needs_q or needs_k:
                delta = torch.empty_like(lse)
                _delta_kernel[(batch * heads, triton.cdiv(seq, _DELTA_ROWS))](
                    out, grad, delta, seq, D=dim, BLOCK_M=_DELTA_ROWS
                )
                d_key = _key_gradient(key, split)
                d_query = torch.zeros(query.shape, dtype=torch.float32, device=query.device)
                r = config.dkdq_rows
                descs = (_desc(query, r), _desc(key, kb), _desc(value, kb), _desc(grad, r), _desc(d_key, kb))
                _dkdq_kernel[grid](
                    *descs, d_query, lse, delta, scale * _LOG2E, scale, seq,
                    BLOCK_M=r, NUM_STAGES=config.dkdq_stages, **launch,
                )  # fmt: skip
        return (
            d_query.to(query.dtype) if needs_q else None,
            d_key.to(key.dtype) if needs_k else None,
            d_value.to(value.dtype) if needs_v else None,
            None,
            None,
        )


def supports_wide_head_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether ``[B, H, S, D]`` inputs are plain bf16 SM100/SM103 CUDA tensors with ``HEAD_DIM`` and valid GQA."""
    if not all(type(t) is torch.Tensor and t.is_cuda and t.dim() == 4 for t in (query, key, value)):
        return False
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    return (
        query.dtype == key.dtype == value.dtype == DTYPE
        and dim == HEAD_DIM
        and batch > 0
        and heads > 0
        and kv_heads > 0
        and seq > 0
        and key.shape == value.shape == (batch, kv_heads, seq, dim)
        and heads % kv_heads == 0
        and torch.cuda.get_device_capability(query.device)[0] == _SM_MAJOR
    )


def wide_head_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float, *, config: LaunchConfig = DEFAULT_CONFIG
) -> torch.Tensor:
    """Causal attention over ``[B, Hq, S, D]`` / ``[B, Hkv, S, D]`` inputs; returns ``[B, Hq, S, D]``."""
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    if (
        batch <= 0
        or heads <= 0
        or kv_heads <= 0
        or seq <= 0
        or dim != HEAD_DIM
        or key.shape != value.shape
        or key.shape != (batch, kv_heads, seq, dim)
    ):
        raise ValueError(
            f"wide_head_attention takes non-empty [B, H, S, D] query, key and value of one length and head width "
            f"{HEAD_DIM}, got query {tuple(query.shape)}, key {tuple(key.shape)}, value {tuple(value.shape)}"
        )
    if heads % kv_heads:
        raise ValueError(f"wide_head_attention: {heads} query heads do not group over {kv_heads} KV heads")
    return _WideHeadAttention.apply(query, key, value, float(scale), config)  # float: avoid int-1 specialization


def warm_wide_head_attention(
    heads: int, kv_heads: int, head_dim: int, *,
    dtype: torch.dtype, device: torch.device, config: LaunchConfig = DEFAULT_CONFIG,
) -> bool:  # fmt: skip
    """Compile forward and backward binaries for this geometry once and synchronize; returns ``False`` if unsupported."""
    inputs = [
        torch.zeros(1, c, config.key_block, head_dim, dtype=dtype, device=device, requires_grad=True)
        for c in (heads, kv_heads, kv_heads)
    ]
    if not supports_wide_head_attention(*inputs):
        return False
    wide_head_attention(*inputs, 1.0, config=config).sum().backward()
    torch.cuda.synchronize(device)
    return True
