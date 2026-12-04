"""Causal grouped-query attention for heads wider than flash kernels take (Gemma 4's 512-wide global layers), in Triton
on SM100/SM103 in bf16, over equal query and key lengths. The forward saves the output and a base-2 log-sum-exp; the backward
runs one dV launch and one dK + dQ launch per key block. dQ, and dK/dV under a head split, accumulate in fp32 with
atomics, so the backward is not deterministic."""

import contextlib
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.tools.tensor_descriptor import TensorDescriptor

HEAD_DIM = 512
DTYPE = torch.bfloat16
# The tiles are sized to SM100/SM103's 227 KiB of shared memory per block.
_SM_MAJOR = 10
# A TMA descriptor's base and row strides sit on 16-byte boundaries.
_TMA_ALIGNMENT = 16
_LOG2E = 1.4426950408889634
_DELTA_ROWS = 16


class LaunchConfig(NamedTuple):
    """Query rows and keys per tile of each kernel and its pipeline depth. ``head_split`` CTAs share one key block in the
    backward, each over ``group // head_split`` of its query heads, and reduce their dK/dV partials in fp32."""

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


# One B300 at 16 query / 2 KV heads, head_dim 512, bf16: forward + backward 1.10 / 15.0 / 58.7 / 233 ms at 2k / 8k /
# 16k / 32k tokens. Shared memory: forward 201,280 B, dV 200,896 B, dK + dQ 223,456 B; no register spills.
DEFAULT_CONFIG = LaunchConfig(
    forward_rows=64,
    forward_keys=32,
    forward_stages=2,
    key_block=64,
    head_split=4,
    dv_rows=32,
    dv_stages=2,
    dkdq_rows=16,
    dkdq_stages=2,
    warps=8,
)
# Ties the default: 1.10 ms at 2k, within 1.3% of it from 8k to 32k.
HEAD_SPLIT_8_CONFIG = DEFAULT_CONFIG._replace(head_split=8)


# The sequence length changes per call; specialized, each divisibility class of it would compile its own binary mid-run.
@triton.jit(do_not_specialize=["S"])
def _forward_kernel(
    q_desc,
    k_desc,
    v_desc,
    o_desc,
    lse_ptr,
    qk_scale,
    S,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    # The output is accumulated transposed, [D, BLOCK_M], so D sits on the MMA's M axis and the wide matmul issues
    # full-rate M=128 instructions.
    bh = tl.program_id(0)  # heads vary fastest, so the GROUP query heads of one KV head share its tiles in L2
    m0 = (tl.num_programs(1) - 1 - tl.program_id(1)) * BLOCK_M  # the longest rows first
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
    # The backward recomputes P = exp2(S * qk_scale - lse).
    tl.store(lse_ptr + bh * S + offs_m, m_i + tl.math.log2(l_i), mask=offs_m < S)


@triton.jit(do_not_specialize=["S"])
def _delta_kernel(o_ptr, do_ptr, delta_ptr, S, D: tl.constexpr, BLOCK_M: tl.constexpr):
    bh = tl.program_id(0)
    offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs_m < S
    # int64, as B * H * S * D can exceed 2**31.
    offsets = bh.to(tl.int64) * S * D + offs_m[:, None] * D + tl.arange(0, D)[None, :]
    o = tl.load(o_ptr + offsets, mask=mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_ptr + offsets, mask=mask[:, None], other=0.0).to(tl.float32)
    tl.store(delta_ptr + bh * S + offs_m, tl.sum(o * do, 1), mask=mask)


@triton.jit
def _store_or_reduce(desc, offsets, tile, HSPLIT: tl.constexpr):
    # Under a head split several CTAs hold partial sums of the same dK/dV rows, reduced into fp32 by TMA.
    if HSPLIT == 1:
        desc.store(offsets, tile)
    else:
        desc.atomic_add(offsets, tile)


@triton.jit(do_not_specialize=["S"])
def _dv_kernel(
    q_desc,
    k_desc,
    do_desc,
    dv_desc,
    lse_ptr,
    qk_scale,
    S,
    GROUP: tl.constexpr,
    HSPLIT: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    HEADS: tl.constexpr = GROUP // HSPLIT
    bkv = tl.program_id(0) // HSPLIT
    h0 = bkv * GROUP + (tl.program_id(0) % HSPLIT) * HEADS
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)

    k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    dv = tl.zeros([D, BLOCK_N], tl.float32)  # transposed, as the forward's output
    q_lo = (n0 // BLOCK_M) * BLOCK_M  # the first query block reaching this key block
    # One loop over (query block, query head), which the pipeliner schedules as one.
    for j in tl.range(0, tl.cdiv(S - q_lo, BLOCK_M) * HEADS, num_stages=NUM_STAGES):
        bh = h0 + j % HEADS
        m0 = q_lo + (j // HEADS) * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        do = do_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        lse = tl.load(lse_ptr + bh * S + offs_m, mask=offs_m < S, other=0.0)
        s_t = tl.dot(k, tl.trans(q))  # [BLOCK_N, BLOCK_M]
        p_t = tl.math.exp2(s_t * qk_scale - lse[None, :])
        p_t = tl.where(offs_m[None, :] >= offs_n[:, None], p_t, 0.0)
        dv = tl.dot(tl.trans(do), tl.trans(p_t.to(do.dtype)), dv)

    _store_or_reduce(dv_desc, [bkv, n0, 0], tl.trans(dv).to(dv_desc.dtype).reshape(1, BLOCK_N, D), HSPLIT)


@triton.jit(do_not_specialize=["S"])
def _dkdq_kernel(
    q_desc,
    k_desc,
    v_desc,
    do_desc,
    dk_desc,
    dq_ptr,
    lse_ptr,
    delta_ptr,
    qk_scale,
    sm_scale,
    S,
    GROUP: tl.constexpr,
    HSPLIT: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    HEADS: tl.constexpr = GROUP // HSPLIT
    bkv = tl.program_id(0) // HSPLIT
    h0 = bkv * GROUP + (tl.program_id(0) % HSPLIT) * HEADS
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    k = k_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    v = v_desc.load([bkv, n0, 0]).reshape(BLOCK_N, D)
    dk = tl.zeros([D, BLOCK_N], tl.float32)
    q_lo = (n0 // BLOCK_M) * BLOCK_M
    for j in tl.range(0, tl.cdiv(S - q_lo, BLOCK_M) * HEADS, num_stages=NUM_STAGES):
        bh = h0 + j % HEADS
        m0 = q_lo + (j // HEADS) * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        q = q_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        do = do_desc.load([bh, m0, 0]).reshape(BLOCK_M, D)
        lse = tl.load(lse_ptr + bh * S + offs_m, mask=offs_m < S, other=0.0)
        delta = tl.load(delta_ptr + bh * S + offs_m, mask=offs_m < S, other=0.0)
        s_t = tl.dot(k, tl.trans(q))  # [BLOCK_N, BLOCK_M]
        dp_t = tl.dot(v, tl.trans(do))
        p_t = tl.math.exp2(s_t * qk_scale - lse[None, :])
        p_t = tl.where(offs_m[None, :] >= offs_n[:, None], p_t, 0.0)
        ds_t = (p_t * (dp_t - delta[None, :]) * sm_scale).to(q.dtype)
        dk = tl.dot(tl.trans(q), tl.trans(ds_t), dk)
        dq_t = tl.dot(tl.trans(k), ds_t)  # [D, BLOCK_M]
        dq_ptrs = dq_ptr + bh.to(tl.int64) * S * D + offs_m[None, :] * D + offs_d[:, None]
        tl.atomic_add(dq_ptrs, dq_t, mask=offs_m[None, :] < S, sem="relaxed")

    _store_or_reduce(dk_desc, [bkv, n0, 0], tl.trans(dk).to(dk_desc.dtype).reshape(1, BLOCK_N, D), HSPLIT)


def _tma_ready(tensor: torch.Tensor) -> torch.Tensor:
    """Contiguous on a 16-byte-aligned base: a copy only of a strided view or of a misaligned slice."""
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % _TMA_ALIGNMENT == 0 else tensor.clone()


def _descriptor(tensor: torch.Tensor, rows: int) -> TensorDescriptor:
    """``[B, H, S, D]`` as the ``[B * H, S, D]`` TMA view, read and written in boxes of ``rows`` rows that clip and
    zero-fill at ``S``."""
    batch, heads, seq, dim = tensor.shape
    return TensorDescriptor.from_tensor(tensor.view(batch * heads, seq, dim), [1, rows, dim])


def _head_split(group: int, config: LaunchConfig) -> int:
    split = config.head_split
    while group % split:
        split //= 2
    return split


def _key_gradient(key: torch.Tensor, split: int) -> torch.Tensor:
    """What a dK or dV launch writes: one store per tile in the key's dtype, or under a head split fp32 zeros its CTAs
    reduce into."""
    if split == 1:
        return torch.empty_like(key)
    return torch.zeros(key.shape, dtype=torch.float32, device=key.device)


def _device_ctx(device: torch.device):
    # Triton launches on the current device, not the tensors'; autograd runs a CUDA backward on its gradients' device.
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


class _WideHeadAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale: float, config: LaunchConfig):
        query, key, value = (_tma_ready(t) for t in (query, key, value))
        batch, heads, seq, dim = query.shape
        out = torch.empty_like(query)
        lse = torch.empty((batch, heads, seq), dtype=torch.float32, device=query.device)
        rows, keys = config.forward_rows, config.forward_keys
        with _device_ctx(query.device):
            _forward_kernel[(batch * heads, triton.cdiv(seq, rows))](
                _descriptor(query, rows),
                _descriptor(key, keys),
                _descriptor(value, keys),
                _descriptor(out, rows),
                lse,
                scale * _LOG2E,
                seq,
                GROUP=heads // key.shape[1],
                D=dim,
                BLOCK_M=rows,
                BLOCK_N=keys,
                NUM_STAGES=config.forward_stages,
                num_warps=config.warps,
            )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.scale, ctx.config = scale, config
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value, out, lse = ctx.saved_tensors
        needs_query, needs_key, needs_value = ctx.needs_input_grad[:3]
        scale, config = ctx.scale, ctx.config
        grad = _tma_ready(grad)
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        split = _head_split(group, config)
        grid = (batch * kv_heads * split, triton.cdiv(seq, config.key_block))
        launch = {"GROUP": group, "HSPLIT": split, "D": dim, "BLOCK_N": config.key_block, "num_warps": config.warps}

        d_value = None
        if needs_value:
            d_value = _key_gradient(value, split)
            _dv_kernel[grid](
                _descriptor(query, config.dv_rows),
                _descriptor(key, config.key_block),
                _descriptor(grad, config.dv_rows),
                _descriptor(d_value, config.key_block),
                lse,
                scale * _LOG2E,
                seq,
                BLOCK_M=config.dv_rows,
                NUM_STAGES=config.dv_stages,
                **launch,
            )
        d_query = d_key = None
        if needs_query or needs_key:
            delta = torch.empty_like(lse)
            _delta_kernel[(batch * heads, triton.cdiv(seq, _DELTA_ROWS))](
                out, grad, delta, seq, D=dim, BLOCK_M=_DELTA_ROWS
            )
            d_key = _key_gradient(key, split)
            d_query = torch.zeros(query.shape, dtype=torch.float32, device=query.device)
            _dkdq_kernel[grid](
                _descriptor(query, config.dkdq_rows),
                _descriptor(key, config.key_block),
                _descriptor(value, config.key_block),
                _descriptor(grad, config.dkdq_rows),
                _descriptor(d_key, config.key_block),
                d_query,
                lse,
                delta,
                scale * _LOG2E,
                scale,
                seq,
                BLOCK_M=config.dkdq_rows,
                NUM_STAGES=config.dkdq_stages,
                **launch,
            )
        return (
            d_query.to(query.dtype) if needs_query else None,
            d_key.to(key.dtype) if needs_key else None,
            d_value.to(value.dtype) if needs_value else None,
            None,
            None,
        )


def supports_wide_head_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether :func:`wide_head_attention` runs these ``[B, H, S, D]`` inputs: plain bf16 CUDA tensors (a DTensor is a
    subclass) on an SM100/SM103 GPU, head width ``HEAD_DIM``, query heads a multiple of the KV heads, and key and value
    shaped alike over the queries' length."""
    tensors = (query, key, value)
    if not all(type(t) is torch.Tensor and t.is_cuda and t.dim() == 4 for t in tensors):
        return False
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    return (
        query.dtype == key.dtype == value.dtype == DTYPE
        and dim == HEAD_DIM
        and key.shape == value.shape == (batch, kv_heads, seq, dim)
        and heads % kv_heads == 0
        and torch.cuda.get_device_capability(query.device)[0] == _SM_MAJOR
    )


def wide_head_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    *,
    config: LaunchConfig = DEFAULT_CONFIG,
) -> torch.Tensor:
    """Causal attention from the first key of ``[B, Hq, S, D]`` queries over ``[B, Hkv, S, D]`` keys and values, ``Hq``
    a multiple of ``Hkv``; returns ``[B, Hq, S, D]`` in the inputs' dtype. A strided input is copied once, and backward
    reads the copy. Raises ``ValueError`` on shapes the kernel does not take; the device, the dtype and autocast are
    the caller's (:func:`supports_wide_head_attention`)."""
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    if dim != HEAD_DIM or key.shape != value.shape or key.shape != (batch, kv_heads, seq, dim):
        raise ValueError(
            f"wide_head_attention takes [B, H, S, D] query, key and value of one length and head width {HEAD_DIM}, "
            f"got query {tuple(query.shape)}, key {tuple(key.shape)}, value {tuple(value.shape)}"
        )
    if heads % kv_heads:
        raise ValueError(f"wide_head_attention: {heads} query heads do not group over {kv_heads} KV heads")
    # An integer scale of 1 would specialize the dK/dQ kernel apart from the warmed float binary.
    return _WideHeadAttention.apply(query, key, value, float(scale), config)


def warm_wide_head_attention(
    heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    config: LaunchConfig = DEFAULT_CONFIG,
) -> bool:
    """Compile the forward and every backward launch of this geometry, the binaries any sequence length runs, and wait
    for them, so a launch that faults raises here; ``False``, launching nothing, where
    :func:`supports_wide_head_attention` refuses it. Rank-local."""
    inputs = [
        torch.zeros(1, count, config.key_block, head_dim, dtype=dtype, device=device, requires_grad=True)
        for count in (heads, kv_heads, kv_heads)
    ]
    if not supports_wide_head_attention(*inputs):
        return False
    wide_head_attention(*inputs, 1.0, config=config).sum().backward()
    torch.cuda.synchronize(device)
    return True
