"""Causal attention with a relative-position bias and per-query sinks: each score adds the bias entry of its query-key
distance within the relative extent, and each query's softmax takes one extra sink logit whose value is zero, under a
mask of document starts, a sliding window and padding. CUDA runs the Triton kernels, any other device the dense form.
The kernels write every gradient with plain stores, so they are deterministic."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.tools.tensor_descriptor import TensorDescriptor

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# The sequence length changes per call; specialized, each divisibility class of it would compile a binary.
_RUNTIME_ARGUMENTS = ["seq_len"]
_LOG2E = tl.constexpr(1.4426950408889634)


class TileConfig(NamedTuple):
    queries: int
    keys: int
    warps: int
    stages: int


class RowMask(NamedTuple):
    """Which keys each query reaches: ``first`` (int32 ``[batch, seq]``, non-decreasing along a row) is its first key,
    ``valid`` (int8 ``[batch, seq]``) marks the keys that are not padding, ``pad_free`` (int32 ``[batch]``) the rows
    without padding."""

    first: torch.Tensor
    valid: torch.Tensor
    pad_free: torch.Tensor


class KernelTiles(NamedTuple):
    forward: TileConfig
    grad_query: TileConfig
    grad_key_value: TileConfig


# 16-bit tiles keyed per SM major (any other takes ``_DEFAULT_TILES``), and fp32 tiles up to head dim 64.
# On SM10 (Blackwell B200/B300), sliding attention uses one unified 64x64 / 64x32 / 32x64 tile config across all
# lengths (0 recompiles across lengths), while full attention (>=4096) dispatches 128x64 dQ (~1.37x) & 64x128 dKV (~1.43x).
_TILES_BY_MAJOR = {10: KernelTiles(TileConfig(64, 64, 4, 2), TileConfig(64, 32, 8, 3), TileConfig(32, 64, 4, 3))}
_SM10_FULL_LONG_TILES = KernelTiles(TileConfig(64, 64, 4, 2), TileConfig(128, 64, 8, 2), TileConfig(64, 128, 8, 2))
_DEFAULT_TILES = KernelTiles(TileConfig(64, 32, 4, 3), TileConfig(64, 32, 8, 3), TileConfig(32, 64, 8, 2))
_FP32_TILES = KernelTiles(TileConfig(64, 32, 4, 2), TileConfig(64, 32, 8, 2), TileConfig(32, 64, 8, 2))


def build_row_mask(position_ids: torch.Tensor, window: int | None, valid: torch.Tensor | None, batch: int) -> RowMask:
    """The row mask of ``position_ids`` (``[batch, seq]``, or one ``[1, seq]`` row every batch row shares), whose zeros
    start the documents, a sliding ``window`` (``None`` for none) and the ``[batch, seq]`` padding mask ``valid``
    (``None`` for none). A query's first key is its document's start, or the window's edge where that is later."""
    length = position_ids.shape[-1]
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    valid = torch.ones_like(first, dtype=torch.int8) if valid is None else valid.to(torch.int8).contiguous()
    return RowMask(first.contiguous(), valid, valid.bool().all(dim=-1).to(torch.int32))


def dense_relative_sink_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    sinks: torch.Tensor,
    mask: RowMask,
    scale: float,
) -> torch.Tensor:
    """:func:`relative_sink_attention` through ``[batch, heads, seq, seq]`` scores, at the inputs' dtype with the softmax
    in fp32 or wider."""
    batch, seq_len, heads, _ = query.shape
    extent = bias.shape[-1]
    groups = heads // key.shape[2]
    keys, values = (t.transpose(1, 2).repeat_interleave(groups, dim=1) for t in (key, value))
    scores = query.transpose(1, 2) @ keys.transpose(-1, -2) * scale
    index = torch.arange(seq_len, device=query.device)
    slot = index[None, :] - index[:, None] + extent - 1
    relative = bias.transpose(1, 2).gather(-1, slot.clamp(0, extent - 1).expand(batch, heads, -1, -1))
    scores = scores + relative.masked_fill((slot < 0) | (slot >= extent), 0.0)
    keep = (index[None, None, :] <= index[None, :, None]) & (index[None, None, :] >= mask.first[:, :, None])
    keep = keep & mask.valid.bool()[:, None, :]
    scores = scores.masked_fill(~keep[:, None], float("-inf"))
    logits = torch.cat([scores, sinks.transpose(1, 2).unsqueeze(-1).to(scores.dtype)], dim=-1)
    probs = logits.to(torch.promote_types(logits.dtype, torch.float32)).softmax(dim=-1)[..., :-1]
    return (probs.to(values.dtype) @ values).transpose(1, 2).contiguous()


@triton.jit
def _bias_slots(key_index, query_index, query_offset, query_ok, key_ok, E: tl.constexpr):
    """Offsets and mask of the key-aligned logits of each (query, key) pair, operands broadcast to the tile: slot
    ``key - query + E - 1`` of the query's row, outside the extent masked."""
    slot = key_index - query_index + (E - 1)
    return query_offset + slot, (slot >= 0) & (slot < E) & query_ok & key_ok


@triton.jit
def _query_block(FIRST, seq_len, H: tl.constexpr, BM: tl.constexpr):
    """This program's batch row, head and query block (the longest causal rows launched first), the int64 bases of its
    rows and the int32 offsets of its rows past them."""
    block = tl.num_programs(0) - 1 - tl.program_id(0)
    batch = tl.program_id(1) // H
    head = tl.program_id(1) % H
    q0 = block * BM
    rows = tl.arange(0, BM)
    row_ok = q0 + rows < seq_len
    row_base = batch.to(tl.int64) * seq_len
    token = (row_base + q0) * H + head
    first_rows = tl.load(FIRST + row_base + q0 + rows, mask=row_ok, other=seq_len)
    lse_base = (batch.to(tl.int64) * H + head) * seq_len + q0
    return batch, head, q0, rows, row_ok, row_base, token, first_rows, lse_base


@triton.jit
def _tile_ranges(FIRST, PAD_FREE, batch, row_base, q0, seq_len, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """The key tiles query block ``q0`` visits, split ``[lo, edge) [edge, far) [far, diag) [diag, hi)``: masked at the
    window or document edge, unmasked beyond the relative extent, unmasked within it, masked at the diagonal. A row with
    padding runs every tile masked."""
    last = tl.minimum(q0 + BM, seq_len)
    lo = tl.load(FIRST + row_base + q0) // BN
    hi = tl.cdiv(last, BN)
    diag = tl.where(tl.load(PAD_FREE + batch) != 0, q0 // BN, lo)
    edge = tl.minimum(tl.maximum(tl.cdiv(tl.load(FIRST + row_base + last - 1), BN), lo), diag)
    far = tl.minimum(tl.maximum(tl.maximum(q0 + 1 - E, 0) // BN, edge), diag)
    return lo, edge, far, diag, hi


@triton.jit
def _query_slots(bias_rows, rows, row_ok, q0, cols, seq_len, E: tl.constexpr):
    """Offsets and mask of the logits of queries ``q0 + rows`` on keys ``cols``."""
    return _bias_slots(
        cols[None, :], (q0 + rows)[:, None], bias_rows[:, None], row_ok[:, None], (cols < seq_len)[None, :], E
    )


@triton.jit
def _query_bias(BIAS, bias_rows, rows, row_ok, q0, cols, seq_len, E: tl.constexpr):
    """``[BM, BN]`` logits of queries ``q0 + rows`` on keys ``cols``, zero outside the extent."""
    offsets, in_extent = _query_slots(bias_rows, rows, row_ok, q0, cols, seq_len, E)
    return tl.load(BIAS + offsets, mask=in_extent, other=0.0, eviction_policy="evict_first")


@triton.jit
def _query_scores(
    query, key, relative, VALID, first_rows, rows, cols, q0, row_base, seq_len, qk_scale, MASKED: tl.constexpr,
    HAS_BIAS: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    """``[BM, BN]`` scores in log2 units of queries ``q0 + rows`` on keys ``cols``. An unmasked tile lies wholly below
    the diagonal and past every row's first key, and holds no padding."""
    scores = tl.dot(query, tl.trans(key), input_precision=PRECISION) * qk_scale
    if HAS_BIAS:
        scores += relative.to(tl.float32) * _LOG2E
    if MASKED:
        valid = tl.load(VALID + row_base + cols, mask=cols < seq_len, other=0)
        keep = (cols[None, :] <= (q0 + rows)[:, None]) & (cols[None, :] >= first_rows[:, None]) & (valid[None, :] != 0)
        scores = tl.where(keep, scores, float("-inf"))
    return scores


@triton.jit
def _forward_range(
    acc, row_sum, row_max, query, K, V, BIAS, VALID, start, end, rows, row_ok, first_rows, bias_rows, batch,
    kv_column, q0, row_base, seq_len, qk_scale, D: tl.constexpr, E: tl.constexpr, BN: tl.constexpr,
    MASKED: tl.constexpr, HAS_BIAS: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    """Key tiles ``[start, end)`` of the online softmax."""
    relative = 0.0
    if HAS_BIAS:
        relative = _query_bias(BIAS, bias_rows, rows, row_ok, q0, start * BN + tl.arange(0, BN), seq_len, E)
    for tile in range(start, end):
        cols = tile * BN + tl.arange(0, BN)
        if HAS_BIAS:
            # Bias rows start off any 4-byte boundary and cannot stream asynchronously: load the next tile's now.
            upcoming = _query_bias(BIAS, bias_rows, rows, row_ok, q0, cols + BN, seq_len, E)
        key = K.load([batch, tile * BN, kv_column]).reshape(BN, D)
        scores = _query_scores(
            query, key, relative, VALID, first_rows, rows, cols, q0, row_base, seq_len, qk_scale, MASKED, HAS_BIAS,
            PRECISION,
        )  # fmt: skip
        new_max = tl.maximum(row_max, tl.max(scores, 1))
        decay = tl.exp2(row_max - new_max)
        probs = tl.exp2(scores - new_max[:, None])
        row_sum = row_sum * decay + tl.sum(probs, 1)
        value = V.load([batch, tile * BN, kv_column]).reshape(BN, D)
        acc = tl.dot(probs.to(value.dtype), value, acc * decay[:, None], input_precision=PRECISION)
        row_max = new_max
        if HAS_BIAS:
            relative = upcoming
    return acc, row_sum, row_max


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _forward_kernel(
    Q,
    K,
    V,
    BIAS,
    SINKS,
    FIRST,
    VALID,
    PAD_FREE,
    O,  # noqa: E741
    O32,
    LSE,
    seq_len,
    qk_scale,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
    KEEP_FP32: tl.constexpr,
):
    """The output, its log2 normalizer, and under ``KEEP_FP32`` the fp32 output the backward's ``Delta`` reads: from
    the rounded output, ``dP - Delta`` loses the digits of a dominant key's gradient beside the sink."""
    batch, head, q0, rows, row_ok, row_base, token, first_rows, lse_base = _query_block(FIRST, seq_len, H, BM)
    kv_column = head // (H // KV) * D
    bias_rows = rows * (H * E)
    BIAS += token * E
    query = Q.load([batch, q0, head * D]).reshape(BM, D)
    # The sink is column zero of the softmax: a logit with no value, so the running sum starts at one.
    row_max = tl.load(SINKS + token + rows * H, mask=row_ok, other=0.0).to(tl.float32) * _LOG2E
    row_sum = tl.full((BM,), 1.0, tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    lo, edge, far, diag, hi = _tile_ranges(FIRST, PAD_FREE, batch, row_base, q0, seq_len, E, BM, BN)
    acc, row_sum, row_max = _forward_range(
        acc, row_sum, row_max, query, K, V, BIAS, VALID, lo, edge, rows, row_ok, first_rows, bias_rows, batch,
        kv_column, q0, row_base, seq_len, qk_scale, D, E, BN, True, True, PRECISION,
    )  # fmt: skip
    acc, row_sum, row_max = _forward_range(
        acc, row_sum, row_max, query, K, V, BIAS, VALID, edge, far, rows, row_ok, first_rows, bias_rows, batch,
        kv_column, q0, row_base, seq_len, qk_scale, D, E, BN, False, False, PRECISION,
    )  # fmt: skip
    acc, row_sum, row_max = _forward_range(
        acc, row_sum, row_max, query, K, V, BIAS, VALID, far, diag, rows, row_ok, first_rows, bias_rows, batch,
        kv_column, q0, row_base, seq_len, qk_scale, D, E, BN, False, True, PRECISION,
    )  # fmt: skip
    acc, row_sum, row_max = _forward_range(
        acc, row_sum, row_max, query, K, V, BIAS, VALID, diag, hi, rows, row_ok, first_rows, bias_rows, batch,
        kv_column, q0, row_base, seq_len, qk_scale, D, E, BN, True, True, PRECISION,
    )  # fmt: skip
    output = acc / row_sum[:, None]
    O.store([batch, q0, head * D], output.to(O.dtype).reshape(1, BM, D))
    if KEEP_FP32:
        O32.store([batch, q0, head * D], output.reshape(1, BM, D))
    tl.store(LSE + lse_base + rows, row_max + tl.log2(row_sum), mask=row_ok)


@triton.jit
def _grad_query_range(
    grad_query, query, grad_out, lse, delta, K, V, BIAS, VALID, DBIAS, start, end, rows, row_ok, first_rows,
    bias_rows, batch, kv_column, q0, row_base, seq_len, qk_scale, D: tl.constexpr, E: tl.constexpr, BN: tl.constexpr,
    MASKED: tl.constexpr, HAS_BIAS: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    """Key tiles ``[start, end)`` of dQ. Each in-extent score's gradient is its bias entry's, stored once: no other tile
    holds it."""
    relative = 0.0
    if HAS_BIAS:
        relative = _query_bias(BIAS, bias_rows, rows, row_ok, q0, start * BN + tl.arange(0, BN), seq_len, E)
    for tile in range(start, end):
        cols = tile * BN + tl.arange(0, BN)
        if HAS_BIAS:
            upcoming = _query_bias(BIAS, bias_rows, rows, row_ok, q0, cols + BN, seq_len, E)
        key = K.load([batch, tile * BN, kv_column]).reshape(BN, D)
        value = V.load([batch, tile * BN, kv_column]).reshape(BN, D)
        scores = _query_scores(
            query, key, relative, VALID, first_rows, rows, cols, q0, row_base, seq_len, qk_scale, MASKED, HAS_BIAS,
            PRECISION,
        )  # fmt: skip
        probs = tl.exp2(scores - lse[:, None])
        grad_probs = tl.dot(grad_out, tl.trans(value), input_precision=PRECISION)
        grad_scores = probs * (grad_probs - delta[:, None])
        grad_query += tl.dot(grad_scores.to(key.dtype), key, input_precision=PRECISION)
        if HAS_BIAS:
            offsets, in_extent = _query_slots(bias_rows, rows, row_ok, q0, cols, seq_len, E)
            tl.store(DBIAS + offsets, grad_scores.to(DBIAS.dtype.element_ty), mask=in_extent)
            relative = upcoming
    return grad_query


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _grad_query_kernel(
    Q,
    K,
    V,
    BIAS,
    SINKS,
    FIRST,
    VALID,
    PAD_FREE,
    O32,
    DO,
    LSE,
    DELTA,
    DQ,
    DBIAS,
    DSINKS,
    seq_len,
    qk_scale,
    scale,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PRECISION: tl.constexpr,
):
    """dQ, ``Delta = rowsum(dO * O)`` for :func:`_grad_key_value_kernel`, the sink gradient ``-P_sink * Delta``, and
    every ``dBias`` entry of the block's rows: the visited tiles store theirs, and the slots of keys left of the first
    visited tile take zeros here."""
    batch, head, q0, rows, row_ok, row_base, token, first_rows, lse_base = _query_block(FIRST, seq_len, H, BM)
    kv_column = head // (H // KV) * D
    bias_rows = rows * (H * E)
    BIAS += token * E
    DBIAS += token * E
    query = Q.load([batch, q0, head * D]).reshape(BM, D)
    grad_out = DO.load([batch, q0, head * D]).reshape(BM, D)
    output = O32.load([batch, q0, head * D]).reshape(BM, D)
    delta = tl.sum(grad_out.to(tl.float32) * output, 1)
    lse = tl.load(LSE + lse_base + rows, mask=row_ok, other=0.0)
    tl.store(DELTA + lse_base + rows, delta, mask=row_ok)
    sink = tl.load(SINKS + token + rows * H, mask=row_ok, other=0.0).to(tl.float32) * _LOG2E
    grad_sink = -tl.exp2(sink - lse) * delta
    tl.store(DSINKS + token + rows * H, grad_sink.to(DSINKS.dtype.element_ty), mask=row_ok)
    grad_query = tl.zeros((BM, D), tl.float32)
    lo, edge, far, diag, hi = _tile_ranges(FIRST, PAD_FREE, batch, row_base, q0, seq_len, E, BM, BN)
    grad_query = _grad_query_range(
        grad_query, query, grad_out, lse, delta, K, V, BIAS, VALID, DBIAS, lo, edge, rows, row_ok, first_rows,
        bias_rows, batch, kv_column, q0, row_base, seq_len, qk_scale, D, E, BN, True, True, PRECISION,
    )  # fmt: skip
    grad_query = _grad_query_range(
        grad_query, query, grad_out, lse, delta, K, V, BIAS, VALID, DBIAS, edge, far, rows, row_ok, first_rows,
        bias_rows, batch, kv_column, q0, row_base, seq_len, qk_scale, D, E, BN, False, False, PRECISION,
    )  # fmt: skip
    grad_query = _grad_query_range(
        grad_query, query, grad_out, lse, delta, K, V, BIAS, VALID, DBIAS, far, diag, rows, row_ok, first_rows,
        bias_rows, batch, kv_column, q0, row_base, seq_len, qk_scale, D, E, BN, False, True, PRECISION,
    )  # fmt: skip
    grad_query = _grad_query_range(
        grad_query, query, grad_out, lse, delta, K, V, BIAS, VALID, DBIAS, diag, hi, rows, row_ok, first_rows,
        bias_rows, batch, kv_column, q0, row_base, seq_len, qk_scale, D, E, BN, True, True, PRECISION,
    )  # fmt: skip
    DQ.store([batch, q0, head * D], (grad_query * scale).to(DQ.dtype).reshape(1, BM, D))
    # Slot u of query q0 + r is key q0 + r - (E - 1) + u; those below the first visited key are out of reach.
    unvisited = lo * BN - (q0 + rows) + (E - 1)
    for start in range(0, tl.minimum(tl.maximum(lo * BN - q0 + (E - 1), 0), E), BN):
        slots = start + tl.arange(0, BN)
        out_of_reach = (slots[None, :] < unvisited[:, None]) & (slots[None, :] < E) & row_ok[:, None]
        tl.store(DBIAS + bias_rows[:, None] + slots[None, :], tl.zeros((BM, BN), DBIAS.dtype.element_ty), out_of_reach)


@triton.jit
def _rows_reaching(FIRST, row_base, seq_len, key):
    """How many rows have ``first <= key``; ``first`` is non-decreasing along a row."""
    lo = seq_len * 0
    hi = seq_len
    while lo < hi:
        mid = (lo + hi) // 2
        reaches = tl.load(FIRST + row_base + mid) <= key
        lo = tl.where(reaches, mid + 1, lo)
        hi = tl.where(reaches, hi, mid)
    return lo


@triton.jit
def _key_bias(BIAS, block, cols, head, row_base, seq_len, H: tl.constexpr, E: tl.constexpr, BM: tl.constexpr):
    """``[BN, BM]`` logits of keys ``cols`` for query block ``block`` of ``head``, zero outside the extent."""
    q0 = block * BM
    rows = tl.arange(0, BM)
    token = (row_base + q0) * H + head
    offsets, in_extent = _bias_slots(
        cols[:, None], (q0 + rows)[None, :], (rows * (H * E))[None, :], (q0 + rows < seq_len)[None, :],
        (cols < seq_len)[:, None], E,
    )  # fmt: skip
    return tl.load(BIAS + token * E + offsets, mask=in_extent, other=0.0, eviction_policy="evict_first")


@triton.jit
def _grad_key_value_range(
    grad_key, grad_value, key, value, Q, DO, LSE, DELTA, BIAS, FIRST, start, end, cols, valid_cols, kv_head, batch,
    row_base, seq_len, qk_scale, H: tl.constexpr, KV: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
    BM: tl.constexpr, MASKED: tl.constexpr, HAS_BIAS: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    """Query blocks ``[start, end)`` of dK and dV across the K/V head's query group, flattened into one loop so the
    accumulators stay in TMEM/registers without spilling."""
    groups: tl.constexpr = H // KV
    total = tl.maximum(end - start, 0) * groups
    relative = 0.0
    if HAS_BIAS:
        relative = _key_bias(BIAS, start, cols, kv_head * groups, row_base, seq_len, H, E, BM)
    for step in range(total):
        block = start + step // groups
        head = kv_head * groups + step % groups
        if HAS_BIAS:
            next_step = tl.minimum(step + 1, total - 1)
            upcoming = _key_bias(
                BIAS, start + next_step // groups, cols, kv_head * groups + next_step % groups,
                row_base, seq_len, H, E, BM,
            )  # fmt: skip
        q0 = block * BM
        rows = tl.arange(0, BM)
        row_ok = q0 + rows < seq_len
        query = Q.load([batch, q0, head * D]).reshape(BM, D)
        grad_out = DO.load([batch, q0, head * D]).reshape(BM, D)
        lse_base = (batch.to(tl.int64) * H + head) * seq_len + q0
        lse = tl.load(LSE + lse_base + rows, mask=row_ok, other=0.0)
        delta = tl.load(DELTA + lse_base + rows, mask=row_ok, other=0.0)
        scores = tl.dot(key, tl.trans(query), input_precision=PRECISION) * qk_scale
        if HAS_BIAS:
            scores += relative.to(tl.float32) * _LOG2E
        if MASKED:
            first_rows = tl.load(FIRST + row_base + q0 + rows, mask=row_ok, other=seq_len)
            keep = (cols[:, None] <= (q0 + rows)[None, :]) & (cols[:, None] >= first_rows[None, :])
            scores = tl.where(keep & (valid_cols[:, None] != 0), scores, float("-inf"))
        probs = tl.exp2(scores - lse[None, :])
        grad_value = tl.dot(probs.to(grad_out.dtype), grad_out, grad_value, input_precision=PRECISION)
        grad_probs = tl.dot(value, tl.trans(grad_out), input_precision=PRECISION)
        grad_scores = probs * (grad_probs - delta[None, :])
        grad_key = tl.dot(grad_scores.to(query.dtype), query, grad_key, input_precision=PRECISION)
        if HAS_BIAS:
            relative = upcoming
    return grad_key, grad_value


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _grad_key_value_kernel(
    Q, K, V, BIAS, FIRST, VALID, PAD_FREE, DO, LSE, DELTA, DK, DV, seq_len, qk_scale, scale,
    H: tl.constexpr, KV: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    """dK and dV of one key tile and K/V head, summed over its query group: no atomics. Query blocks run
    ``[lo, diag) [diag, near) [near, edge) [edge, hi)``: masked at the diagonal, unmasked within the relative extent,
    unmasked beyond it, masked where rows start after the tile's first key."""
    batch = tl.program_id(1) // KV
    kv_head = tl.program_id(1) % KV
    k0 = tl.program_id(0) * BN
    cols = k0 + tl.arange(0, BN)
    row_base = batch.to(tl.int64) * seq_len
    key = K.load([batch, k0, kv_head * D]).reshape(BN, D)
    value = V.load([batch, k0, kv_head * D]).reshape(BN, D)
    valid_cols = tl.load(VALID + row_base + cols, mask=cols < seq_len, other=0)
    lo = k0 // BM
    hi = tl.cdiv(_rows_reaching(FIRST, row_base, seq_len, tl.minimum(k0 + BN, seq_len) - 1), BM)
    diag = tl.where(tl.load(PAD_FREE + batch) != 0, tl.minimum(tl.cdiv(k0 + BN - 1, BM), hi), hi)
    edge = tl.minimum(tl.maximum(_rows_reaching(FIRST, row_base, seq_len, k0) // BM, diag), hi)
    near = tl.minimum(tl.maximum(tl.cdiv(k0 + BN - 1 + E, BM), diag), edge)
    grad_key = tl.zeros((BN, D), tl.float32)
    grad_value = tl.zeros((BN, D), tl.float32)
    grad_key, grad_value = _grad_key_value_range(
        grad_key, grad_value, key, value, Q, DO, LSE, DELTA, BIAS, FIRST, lo, diag, cols, valid_cols, kv_head, batch,
        row_base, seq_len, qk_scale, H, KV, D, E, BM, True, True, PRECISION,
    )  # fmt: skip
    grad_key, grad_value = _grad_key_value_range(
        grad_key, grad_value, key, value, Q, DO, LSE, DELTA, BIAS, FIRST, diag, near, cols, valid_cols, kv_head,
        batch, row_base, seq_len, qk_scale, H, KV, D, E, BM, False, True, PRECISION,
    )  # fmt: skip
    grad_key, grad_value = _grad_key_value_range(
        grad_key, grad_value, key, value, Q, DO, LSE, DELTA, BIAS, FIRST, near, edge, cols, valid_cols, kv_head,
        batch, row_base, seq_len, qk_scale, H, KV, D, E, BM, False, False, PRECISION,
    )  # fmt: skip
    grad_key, grad_value = _grad_key_value_range(
        grad_key, grad_value, key, value, Q, DO, LSE, DELTA, BIAS, FIRST, edge, hi, cols, valid_cols, kv_head, batch,
        row_base, seq_len, qk_scale, H, KV, D, E, BM, True, True, PRECISION,
    )  # fmt: skip
    DK.store([batch, k0, kv_head * D], (grad_key * scale).to(DK.dtype).reshape(1, BN, D))
    DV.store([batch, k0, kv_head * D], grad_value.to(DV.dtype).reshape(1, BN, D))


def _tiles(dtype: torch.dtype, device: torch.device, *, seq_len: int = 0, is_full: bool = False) -> KernelTiles:
    if dtype == torch.float32:
        return _FP32_TILES
    major = torch.cuda.get_device_capability(device)[0]
    if major == 10:
        if is_full and seq_len >= 4096:
            return _SM10_FULL_LONG_TILES
        return _TILES_BY_MAJOR[10]
    return _TILES_BY_MAJOR.get(major, _DEFAULT_TILES)


def _tiled(tensor: torch.Tensor, rows: int) -> TensorDescriptor:
    """``[batch, seq, heads, dim]`` as TMA tiles of ``rows`` tokens of one head over its ``[batch, seq, heads * dim]``
    view: they zero-fill and clip at each row's end and keep no address tensors in registers."""
    batch, seq_len, _, dim = tensor.shape
    return TensorDescriptor.from_tensor(tensor.view(batch, seq_len, -1), [1, rows, dim])


def _launch_shape(query, key, bias) -> dict:
    """The constexpr arguments every kernel takes."""
    return {
        "H": query.shape[2],
        "KV": key.shape[2],
        "D": query.shape[3],
        "E": bias.shape[-1],
        "PRECISION": "tf32x3" if query.dtype == torch.float32 else "tf32",
    }


def _forward(
    query, key, value, bias, sinks, mask: RowMask, scale: float, *, keep_fp32: bool, is_full: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The output, its log2 normalizer, and under ``keep_fp32`` the fp32 output the backward reads."""
    batch, seq_len, heads, _ = query.shape
    output = torch.empty_like(query)
    exact = torch.empty_like(query, dtype=torch.float32) if keep_fp32 else None
    lse = torch.empty(batch, heads, seq_len, dtype=torch.float32, device=query.device)
    tiles = _tiles(query.dtype, query.device, seq_len=seq_len, is_full=is_full).forward
    _forward_kernel[(triton.cdiv(seq_len, tiles.queries), batch * heads)](
        _tiled(query, tiles.queries), _tiled(key, tiles.keys), _tiled(value, tiles.keys), bias, sinks, *mask,
        _tiled(output, tiles.queries), _tiled(output if exact is None else exact, tiles.queries), lse, seq_len,
        scale * math.log2(math.e), BM=tiles.queries, BN=tiles.keys, KEEP_FP32=keep_fp32,
        num_warps=tiles.warps, num_stages=tiles.stages, **_launch_shape(query, key, bias),
    )  # fmt: skip
    return output, lse, exact


class _RelativeSinkAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, bias, sinks, first, valid, pad_free, scale, is_full):
        output, lse, exact = _forward(
            query, key, value, bias, sinks, RowMask(first, valid, pad_free), scale, keep_fp32=True, is_full=is_full
        )
        ctx.save_for_backward(query, key, value, bias, sinks, first, valid, pad_free, exact, lse)
        ctx.scale = scale
        ctx.is_full = is_full
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value, bias, sinks, first, valid, pad_free, exact, lse = ctx.saved_tensors
        batch, seq_len, heads, _ = query.shape
        # Triton encodes host TMA descriptors through the driver API, which needs a current CUDA context. The autograd
        # engine's device thread makes it current only at its first runtime call, which this backward may be.
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream(query.device).query()
        grad_output = grad_output.contiguous()
        grad_query, grad_key, grad_value, grad_bias, grad_sinks = (
            torch.empty_like(t) for t in (query, key, value, bias, sinks)
        )
        delta = torch.empty_like(lse)
        qk_scale = ctx.scale * math.log2(math.e)
        shape = _launch_shape(query, key, bias)
        tiles = _tiles(query.dtype, query.device, seq_len=seq_len, is_full=ctx.is_full)
        rows, keys = tiles.grad_query, tiles.grad_key_value
        _grad_query_kernel[(triton.cdiv(seq_len, rows.queries), batch * heads)](
            _tiled(query, rows.queries), _tiled(key, rows.keys), _tiled(value, rows.keys), bias, sinks, first, valid,
            pad_free, _tiled(exact, rows.queries), _tiled(grad_output, rows.queries), lse, delta,
            _tiled(grad_query, rows.queries), grad_bias, grad_sinks, seq_len, qk_scale, ctx.scale,
            BM=rows.queries, BN=rows.keys, num_warps=rows.warps, num_stages=rows.stages, **shape,
        )  # fmt: skip
        _grad_key_value_kernel[(triton.cdiv(seq_len, keys.keys), batch * key.shape[2])](
            _tiled(query, keys.queries), _tiled(key, keys.keys), _tiled(value, keys.keys), bias, first, valid,
            pad_free, _tiled(grad_output, keys.queries), lse, delta, _tiled(grad_key, keys.keys),
            _tiled(grad_value, keys.keys), seq_len, qk_scale, ctx.scale,
            BM=keys.queries, BN=keys.keys, num_warps=keys.warps, num_stages=keys.stages, **shape,
        )  # fmt: skip
        return grad_query, grad_key, grad_value, grad_bias, grad_sinks, None, None, None, None, None


class _RelativeSinkAttentionRecomputeBias(torch.autograd.Function):
    """Exact relative-sink attention that computes ``bias = rel_states @ rel_proj`` in forward and recomputes it in
    backward instead of retaining the ``[batch, seq, heads, extent]`` bias tensor across uncheckpointed layers."""

    @staticmethod
    def forward(ctx, query, key, value, rel_states, rel_proj, sinks, first, valid, pad_free, scale, is_full):
        bias = torch.matmul(rel_states, rel_proj)
        if not bias.is_contiguous():
            bias = bias.contiguous()
        output, lse, exact = _forward(
            query, key, value, bias, sinks, RowMask(first, valid, pad_free), scale, keep_fp32=True, is_full=is_full
        )
        ctx.save_for_backward(query, key, value, rel_states, rel_proj, sinks, first, valid, pad_free, exact, lse)
        ctx.scale = scale
        ctx.is_full = is_full
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value, rel_states, rel_proj, sinks, first, valid, pad_free, exact, lse = ctx.saved_tensors
        batch, seq_len, heads, _ = query.shape
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream(query.device).query()
        grad_output = grad_output.contiguous()
        bias = torch.matmul(rel_states, rel_proj)
        if not bias.is_contiguous():
            bias = bias.contiguous()
        grad_query, grad_key, grad_value, grad_bias, grad_sinks = (
            torch.empty_like(t) for t in (query, key, value, bias, sinks)
        )
        delta = torch.empty_like(lse)
        qk_scale = ctx.scale * math.log2(math.e)
        shape = _launch_shape(query, key, bias)
        tiles = _tiles(query.dtype, query.device, seq_len=seq_len, is_full=ctx.is_full)
        rows, keys = tiles.grad_query, tiles.grad_key_value
        _grad_query_kernel[(triton.cdiv(seq_len, rows.queries), batch * heads)](
            _tiled(query, rows.queries), _tiled(key, rows.keys), _tiled(value, rows.keys), bias, sinks, first, valid,
            pad_free, _tiled(exact, rows.queries), _tiled(grad_output, rows.queries), lse, delta,
            _tiled(grad_query, rows.queries), grad_bias, grad_sinks, seq_len, qk_scale, ctx.scale,
            BM=rows.queries, BN=rows.keys, num_warps=rows.warps, num_stages=rows.stages, **shape,
        )  # fmt: skip
        _grad_key_value_kernel[(triton.cdiv(seq_len, keys.keys), batch * key.shape[2])](
            _tiled(query, keys.queries), _tiled(key, keys.keys), _tiled(value, keys.keys), bias, first, valid,
            pad_free, _tiled(grad_output, keys.queries), lse, delta, _tiled(grad_key, keys.keys),
            _tiled(grad_value, keys.keys), seq_len, qk_scale, ctx.scale,
            BM=keys.queries, BN=keys.keys, num_warps=keys.warps, num_stages=keys.stages, **shape,
        )  # fmt: skip
        del bias
        grad_rel = torch.matmul(grad_bias, rel_proj.transpose(-2, -1)) if ctx.needs_input_grad[3] else None
        if ctx.needs_input_grad[4]:
            r2 = rel_states.reshape(-1, rel_states.shape[-1])
            gb2 = grad_bias.reshape(-1, grad_bias.shape[-1])
            grad_proj = torch.matmul(r2.transpose(0, 1), gb2)
        else:
            grad_proj = None
        return grad_query, grad_key, grad_value, grad_rel, grad_proj, grad_sinks, None, None, None, None, None


def _require_inputs(query, key, value, bias, sinks, mask: RowMask) -> None:
    batch, seq_len, heads, dim = query.shape
    if key.shape != value.shape or key.shape[:2] != (batch, seq_len) or key.shape[3] != dim or heads % key.shape[2]:
        raise ValueError(
            f"relative_sink_attention takes query [batch, seq, heads, dim] and key/value [batch, seq, kv_heads, dim] "
            f"with kv_heads dividing heads, got {tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    if bias.shape[:3] != (batch, seq_len, heads) or sinks.shape != (batch, seq_len, heads):
        raise ValueError(
            f"relative_sink_attention takes bias [batch, seq, heads, extent] and sinks [batch, seq, heads] for "
            f"{(batch, seq_len, heads)}, got {tuple(bias.shape)} and {tuple(sinks.shape)}"
        )
    if mask.first.shape != (batch, seq_len) or mask.valid.shape != (batch, seq_len) or mask.pad_free.shape != (batch,):
        raise ValueError(
            f"relative_sink_attention takes a row mask of [batch, seq] = {(batch, seq_len)}, got first "
            f"{tuple(mask.first.shape)}, valid {tuple(mask.valid.shape)} and pad_free {tuple(mask.pad_free.shape)}"
        )
    if len({t.dtype for t in (query, key, value, bias, sinks)}) != 1 or query.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"relative_sink_attention takes one dtype of {SUPPORTED_DTYPES} for query, key, value, bias and sinks, got "
            f"{query.dtype}, {key.dtype}, {value.dtype}, {bias.dtype}, {sinks.dtype}"
        )
    # fp32 tiles at a wider head overflow the 512 tensor-memory columns of a Blackwell SM.
    widest = 64 if query.dtype == torch.float32 else 128
    if dim < 16 or dim > widest or dim & (dim - 1):
        raise ValueError(
            f"relative_sink_attention needs a power-of-two head dim from 16 to {widest} at {query.dtype}, got {dim}; "
            f"train in bfloat16 or pin attn_implementation: eager."
        )


def relative_sink_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    sinks: torch.Tensor,
    mask: RowMask,
    scale: float,
    *,
    is_full: bool = False,
) -> torch.Tensor:
    """``[batch, seq, heads, dim]`` attention of ``query`` (that shape) over ``key`` and ``value`` (``[batch, seq,
    kv_heads, dim]``, head ``h`` reading K/V head ``h // (heads // kv_heads)``). Query ``i`` reaches key ``j`` when
    ``mask.first[b, i] <= j <= i`` and ``mask.valid[b, j]``; its score is ``scale * q . k`` plus ``bias[b, i, h, j - i
    + extent - 1]`` when ``i - j < extent``, and its softmax takes ``sinks[b, i, h]`` as a logit with a zero value. A
    query that reaches no key returns zeros. Raises ``ValueError`` on a shape, dtype or head dim it does not take."""
    _require_inputs(query, key, value, bias, sinks, mask)
    if query.device.type != "cuda":
        return dense_relative_sink_attention(query, key, value, bias, sinks, mask, scale)
    query, key, value, bias, sinks = (t.contiguous() for t in (query, key, value, bias, sinks))
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, bias, sinks)):
        return _RelativeSinkAttention.apply(query, key, value, bias, sinks, *mask, scale, is_full)
    return _forward(query, key, value, bias, sinks, mask, scale, keep_fp32=False, is_full=is_full)[0]


def relative_sink_attention_from_rel_states(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    mask: RowMask,
    scale: float,
    *,
    is_full: bool = False,
) -> torch.Tensor:
    """Relative-sink attention taking compact ``rel_states [batch, seq, heads, d_rel]`` and ``rel_proj [d_rel, extent]``
    so backward recomputes ``bias = rel_states @ rel_proj`` instead of retaining ``[batch, seq, heads, extent]``."""
    batch, seq_len, heads, dim = query.shape
    if (
        rel_proj.ndim != 2
        or rel_states.shape[:3] != (batch, seq_len, heads)
        or rel_states.shape[3] != rel_proj.shape[0]
    ):
        raise ValueError(
            f"relative_sink_attention_from_rel_states takes rel_states [batch, seq, heads, d_rel] and "
            f"rel_proj [d_rel, extent] matching {(batch, seq_len, heads)}, got {tuple(rel_states.shape)} and "
            f"{tuple(rel_proj.shape)}"
        )
    if key.shape != value.shape or key.shape[:2] != (batch, seq_len) or key.shape[3] != dim or heads % key.shape[2]:
        raise ValueError(
            f"relative_sink_attention_from_rel_states takes query [batch, seq, heads, dim] and key/value "
            f"[batch, seq, kv_heads, dim] with kv_heads dividing heads, got {tuple(query.shape)}, {tuple(key.shape)}, "
            f"{tuple(value.shape)}"
        )
    if sinks.shape != (batch, seq_len, heads):
        raise ValueError(
            f"relative_sink_attention_from_rel_states takes sinks [batch, seq, heads] for {(batch, seq_len, heads)}, "
            f"got {tuple(sinks.shape)}"
        )
    if mask.first.shape != (batch, seq_len) or mask.valid.shape != (batch, seq_len) or mask.pad_free.shape != (batch,):
        raise ValueError(
            f"relative_sink_attention_from_rel_states takes a row mask of [batch, seq] = {(batch, seq_len)}, got first "
            f"{tuple(mask.first.shape)}, valid {tuple(mask.valid.shape)} and pad_free {tuple(mask.pad_free.shape)}"
        )
    if (
        len({t.dtype for t in (query, key, value, rel_states, rel_proj, sinks)}) != 1
        or query.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"relative_sink_attention_from_rel_states takes one dtype of {SUPPORTED_DTYPES}, got "
            f"{query.dtype}, {key.dtype}, {value.dtype}, {rel_states.dtype}, {rel_proj.dtype}, {sinks.dtype}"
        )
    widest = 64 if query.dtype == torch.float32 else 128
    if dim < 16 or dim > widest or dim & (dim - 1):
        raise ValueError(
            f"relative_sink_attention_from_rel_states needs a power-of-two head dim from 16 to {widest} at "
            f"{query.dtype}, got {dim}; train in bfloat16 or pin attn_implementation: eager."
        )
    if query.device.type != "cuda":
        bias = torch.matmul(rel_states, rel_proj)
        return dense_relative_sink_attention(query, key, value, bias, sinks, mask, scale)
    query, key, value, rel_states, rel_proj, sinks = (
        t.contiguous() for t in (query, key, value, rel_states, rel_proj, sinks)
    )
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, rel_states, rel_proj, sinks)):
        return _RelativeSinkAttentionRecomputeBias.apply(
            query, key, value, rel_states, rel_proj, sinks, *mask, scale, is_full
        )
    bias = torch.matmul(rel_states, rel_proj)
    return _forward(query, key, value, bias, sinks, mask, scale, keep_fp32=False, is_full=is_full)[0]
