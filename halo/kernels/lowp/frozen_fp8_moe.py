"""Sync-free DeepGEMM FP8 grouped MoE for frozen softcapped-SwiGLU experts on SM100/SM103 (Blackwell).

Self-contains on-device 128-aligned counting sort, atomic-free padded gather-reduce, fused activation/gradient
1x128 UE8M0 FP8 quantization, and cached 128x128 UE8M0 FP8 expert weights (one ``[E, K, N]`` copy shared by ``NN``
forward and ``NT`` dgrad) so the entire expert FFN runs with zero host syncs, zero unpadding copies, and full
CUDA-graph compatibility.
"""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fused_glu import _SOFTCAPPED_SWIGLU, GluCombine
from halo.kernels.histogram import sync_free_bincount
from halo.kernels.inkling2_norms import device_placeholder
from halo.kernels.lowp.deepgemm import _deep_gemm, deepgemm_available, ensure_contiguous_alignment, verify_deepgemm
from halo.kernels.lowp.deepgemm_cast_triton import (
    GRADIENT_AMAX_FLOOR,
    REFERENCE_AMAX_FLOOR,
    TILE,
    _ue8m0_scale,
    cast_weight_blocks_to_fp8,
)
from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.moe_permute import padded_gather_reduce
from halo.kernels.moe_route_sort import NONLOCAL_EXPERT_ID_MESSAGE
from halo.kernels.triton_launch import CachedTritonLauncher

logger = logging.getLogger(__name__)

FROZEN_FP8_MOE_ENV = "HALO_INKLING2_FROZEN_FP8_MOE"
# Only cache ~23 GiB of FP8 expert weights on >=220 GiB GPUs (B300) so B200 (178 GiB) & 80-96 GiB cards keep headroom.
_MIN_TOTAL_VRAM_BYTES = 220 << 30
_SORT_BLOCK_SLOTS = 256
_SORT_LANE_BITS = (_SORT_BLOCK_SLOTS - 1).bit_length()
_SORT_SCAN_TILE = 2048
_FILL_BLOCK = 1024
_GATHER_BLOCK_H = 256
_CAST_ROWS = 8
_GLU_ROWS = 8
_UNPERM_ROWS = 8
_CACHE_ATTR = "_halo_frozen_fp8_weights"


@functools.lru_cache(maxsize=8)
def _device_supports_frozen_fp8_moe(device_index: int) -> bool:
    if not deepgemm_available():
        return False
    props = torch.cuda.get_device_properties(device_index)
    if not (props.major == 10 and props.total_memory >= _MIN_TOTAL_VRAM_BYTES):
        return False
    try:
        verify_deepgemm()
    except Exception:
        return False
    return True


def uses_frozen_fp8_moe(layer, tokens: torch.Tensor) -> bool:
    """True when ``layer`` can run its frozen softcapped-SwiGLU experts on the sync-free DeepGEMM FP8 path."""
    if not env_flag(FROZEN_FP8_MOE_ENV, True):
        return False
    if type(tokens) is not torch.Tensor or not tokens.is_cuda or tokens.dtype is not torch.bfloat16:
        return False
    if tokens.ndim != 2 or tokens.shape[0] == 0:
        return False
    if layer.ep_size != 1 or not layer._use_grouped_mm or not layer._stores_fused_glu:
        return False
    if layer._lowp is not None:
        return False
    if layer._expert_adapters_enabled and layer._expert_lora_attrs:
        return False
    w_gu = getattr(layer, "gate_up_proj", None)
    w_dn = getattr(layer, "down_proj", None)
    if w_gu is None or w_dn is None or w_gu.requires_grad or w_dn.requires_grad:
        return False
    if type(w_gu.data) is not torch.Tensor or type(w_dn.data) is not torch.Tensor:
        return False
    if not (w_gu.is_cuda and w_dn.is_cuda and w_gu.dtype is torch.bfloat16 and w_dn.dtype is torch.bfloat16):
        return False
    if w_gu.ndim != 3 or w_dn.ndim != 3:
        return False
    combine = getattr(layer, "_fused_glu_mul", None)
    if not isinstance(combine, GluCombine) or combine.activation != _SOFTCAPPED_SWIGLU:
        return False
    hidden = w_gu.shape[1]
    intermediate = w_dn.shape[1]
    if hidden % TILE != 0 or intermediate % TILE != 0 or w_gu.shape[2] != 2 * intermediate or w_dn.shape[2] != hidden:
        return False
    return _device_supports_frozen_fp8_moe(tokens.device.index or 0)


def _get_cached_fp8_weights(
    layer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached ``(w_gu_data, w_gu_sf, w_dn_data, w_dn_sf)``, re-quantizing only if a frozen bank mutated."""
    w_gu = layer.gate_up_proj
    w_dn = layer.down_proj
    if not w_gu.is_inference() and not w_dn.is_inference() and not torch.is_inference_mode_enabled():
        key = (w_gu.data_ptr(), w_gu._version, w_dn.data_ptr(), w_dn._version)
        cached = getattr(layer, _CACHE_ATTR, None)
        if cached is not None and cached[0] == key and not cached[1][0].is_inference():
            return cached[1]
        ensure_contiguous_alignment()
        gu_data, gu_sf = cast_weight_blocks_to_fp8(w_gu)
        dn_data, dn_sf = cast_weight_blocks_to_fp8(w_dn)
        val = (gu_data, gu_sf, dn_data, dn_sf)
        setattr(layer, _CACHE_ATTR, (key, val))
        return val
    ensure_contiguous_alignment()
    gu_data, gu_sf = cast_weight_blocks_to_fp8(w_gu)
    dn_data, dn_sf = cast_weight_blocks_to_fp8(w_dn)
    return gu_data, gu_sf, dn_data, dn_sf


# ---------------------------------------------------------------------------
# Sync-free 128-aligned counting sort & atomic-free padded gather-reduce
# ---------------------------------------------------------------------------


@triton.jit
def _pad_block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
    local = exists & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


@triton.jit(do_not_specialize=["n_rows"])
def _pad_histogram_kernel(
    experts_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
):
    _, _, _, expert, local = _pad_block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit(do_not_specialize=["n_blocks", "n_valid"])
def _pad_scan_kernel(
    hist_ptr,
    shift_ptr,
    ok_ptr,
    n_blocks,
    n_local,
    n_valid,
    ALIGN: tl.constexpr,
    E_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Each local expert gets a segment of length ``ceil(totals[e] / ALIGN) * ALIGN`` starting at an ``ALIGN`` multiple."""
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    seg = ((totals + ALIGN - 1) // ALIGN) * ALIGN
    running = tl.cumsum(seg, axis=0) - seg
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)
    tl.store(ok_ptr, (tl.sum(totals, axis=0) == n_valid).to(tl.int32))


@triton.jit(do_not_specialize=["n"])
def _fill_padded_defaults_kernel(tok_ptr, m_ptr, w_ptr, n, BLOCK: tl.constexpr):
    """Initialize ``padded_tok_idx=-1``, ``m_indices=-1``, and ``padded_weights=0`` in one launch."""
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    neg1 = tl.full((BLOCK,), -1, dtype=tl.int32)
    zero_w = tl.zeros((BLOCK,), dtype=tl.float32).to(w_ptr.dtype.element_ty)
    tl.store(tok_ptr + off, neg1, mask=mask)
    tl.store(m_ptr + off, neg1, mask=mask)
    tl.store(w_ptr + off, zero_w, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_cap"])
def _pad_place_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    rows_cap,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
):
    lane, slot, exists, expert, local = _pad_block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    pid = tl.program_id(0).to(tl.int64)
    key = tl.where(local, expert, n_local).to(tl.int64)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
    s_key = packed >> LANE_BITS
    s_lane = packed - (s_key << LANE_BITS)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, rows_cap)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
    tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
    tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
    dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
    tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
    row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
    tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_padded_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ---------------------------------------------------------------------------
# Fused FP8 activation / Softcapped-SwiGLU / weighted-unpermute kernels
# ---------------------------------------------------------------------------


@triton.jit
def _tanh_approx(x):
    """Single-instruction hardware SFU ``tanh.approx.f32`` (SM75+): NaN-free with <5e-7 error and no near-zero cancellation."""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sigmoid_approx(x):
    """Single-SFU ``sigmoid(x) = 0.5 * tanh(0.5 * x) + 0.5`` via ``tanh.approx.f32``."""
    return 0.5 * _tanh_approx(0.5 * x) + 0.5


@triton.jit(do_not_specialize=["rows", "x_stride"])
def _cast_tokens_fp8_padded_kernel(
    x_ptr,
    tok_idx_ptr,
    out_ptr,
    sf_ptr,
    rows,
    width,
    x_stride,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Gather ``x[tok_idx[r]]`` and cast 1x128 UE8M0 FP8 directly into the padded layout.

    Padding rows (``tok_idx < 0``) skip HBM reads and write zero FP8 with valid positive UE8M0 scale ``2^-126`` so
    DeepGEMM's full-tensor UE8M0 scale-layout transform never sees uninitialized scales.
    """
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    r = row0 + tl.arange(0, ROWS)
    c = tl.program_id(1) * TILE + tl.arange(0, TILE)
    r_in = r < rows
    tok = tl.load(tok_idx_ptr + r, mask=r_in, other=-1).to(tl.int64)
    x = tl.load(x_ptr + tok[:, None] * x_stride + c[None, :], mask=(tok >= 0)[:, None], other=0.0).to(tl.float32)
    scale, inv = _ue8m0_scale(tl.max(tl.abs(x), axis=1), FLOOR, FMAX)
    q = mul_rn(x, inv[:, None]).to(tl.float8e4nv)
    tl.store(out_ptr + r[:, None] * width + c[None, :], q, mask=r_in[:, None])
    tl.store(sf_ptr + r * tl.num_programs(1) + tl.program_id(1), scale, mask=r_in)


@triton.jit(do_not_specialize=["rows"])
def _softcapped_swiglu_fp8_fwd_kernel(
    gate_up_ptr,
    tok_idx_ptr,
    out_ptr,
    sf_ptr,
    rows,
    width,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Fused softcapped SwiGLU + 1x128 UE8M0 FP8 cast on the padded layout (clean zero+scale on padding rows)."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    r = row0 + tl.arange(0, ROWS)
    c = tl.program_id(1) * TILE + tl.arange(0, TILE)
    r_in = r < rows
    tok = tl.load(tok_idx_ptr + r, mask=r_in, other=-1)
    valid = r_in & (tok >= 0)
    stride = 2 * width
    gate = tl.load(gate_up_ptr + r[:, None] * stride + c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + r[:, None] * stride + width + c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    tg = _tanh_approx(gate * inv_gate_cap)
    tu = _tanh_approx(up * inv_up_cap)
    act = (tg * gate_cap) * _sigmoid_approx(gate) * (tu * up_cap)
    scale, inv = _ue8m0_scale(tl.max(tl.abs(act), axis=1), FLOOR, FMAX)
    q = mul_rn(act, inv[:, None]).to(tl.float8e4nv)
    tl.store(out_ptr + r[:, None] * width + c[None, :], q, mask=r_in[:, None])
    tl.store(sf_ptr + r * tl.num_programs(1) + tl.program_id(1), scale, mask=r_in)


@triton.jit(do_not_specialize=["rows", "grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_fp8_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    tok_idx_ptr,
    out_fp8_ptr,
    out_sf_ptr,
    grad_w_ptr,
    rows,
    hidden,
    grad_out_stride,
    weight_grad,
    ROWS: tl.constexpr,
    N_TILES: tl.constexpr,
    TILE: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Vectorized ``ROWS``-per-CTA backward: ``grad_expert = w * grad_out[tok]`` cast directly to 1x128 UE8M0 FP8,
    plus exact fp32 ``grad_w[r] = <grad_out[tok], expert_out[r]>`` reduced once after the tile loop."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    r = row0 + tl.arange(0, ROWS)
    r_in = r < rows
    tok = tl.load(tok_idx_ptr + r, mask=r_in, other=-1).to(tl.int64)
    valid = r_in & (tok >= 0)
    w = tl.load(weight_ptr + r, mask=valid, other=0.0).to(tl.float32)
    dot = tl.zeros((ROWS, TILE), dtype=tl.float32)
    for t in range(N_TILES):
        cols = t * TILE + tl.arange(0, TILE)
        g = tl.load(
            grad_out_ptr + tok[:, None] * grad_out_stride + cols[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        ge = g * w[:, None]
        scale, inv = _ue8m0_scale(tl.max(tl.abs(ge), axis=1), FLOOR, FMAX)
        q = mul_rn(ge, inv[:, None]).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + r[:, None] * hidden + cols[None, :], q, mask=r_in[:, None])
        tl.store(out_sf_ptr + r * N_TILES + t, scale, mask=r_in)
        if weight_grad != 0:
            y = tl.load(
                expert_out_ptr + r[:, None] * hidden + cols[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            dot += g * y
    if weight_grad != 0:
        tl.store(grad_w_ptr + r, tl.sum(dot, axis=1), mask=r_in)


@triton.jit(do_not_specialize=["rows"])
def _softcapped_swiglu_fp8_bwd_kernel(
    gate_up_ptr,
    d_act_ptr,
    tok_idx_ptr,
    out_fp8_ptr,
    out_sf_ptr,
    rows,
    width,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    FLOOR: tl.constexpr,
    FMAX: tl.constexpr,
):
    """Fused softcapped SwiGLU backward + 1x128 UE8M0 FP8 cast of ``[dgate | dup]`` in one pass."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    r = row0 + tl.arange(0, ROWS)
    pid_c = tl.program_id(1)
    n_tiles = tl.num_programs(1)
    c = pid_c * TILE + tl.arange(0, TILE)
    r_in = r < rows
    tok = tl.load(tok_idx_ptr + r, mask=r_in, other=-1)
    valid = r_in & (tok >= 0)
    stride = 2 * width
    gate = tl.load(gate_up_ptr + r[:, None] * stride + c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + r[:, None] * stride + width + c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    dout = tl.load(d_act_ptr + r[:, None] * width + c[None, :], mask=valid[:, None], other=0.0).to(tl.float32)

    tg = _tanh_approx(gate * inv_gate_cap)
    tu = _tanh_approx(up * inv_up_cap)
    g_cap = tg * gate_cap
    u_cap = tu * up_cap
    s = _sigmoid_approx(gate)
    dgate = dout * u_cap * s * ((1.0 - tg * tg) + g_cap * (1.0 - s))
    dup = dout * (g_cap * s) * (1.0 - tu * tu)

    sg, inv_g = _ue8m0_scale(tl.max(tl.abs(dgate), axis=1), FLOOR, FMAX)
    qg = mul_rn(dgate, inv_g[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + r[:, None] * stride + c[None, :], qg, mask=r_in[:, None])
    tl.store(out_sf_ptr + r * (2 * n_tiles) + pid_c, sg, mask=r_in)

    su, inv_u = _ue8m0_scale(tl.max(tl.abs(dup), axis=1), FLOOR, FMAX)
    qu = mul_rn(dup, inv_u[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + r[:, None] * stride + width + c[None, :], qu, mask=r_in[:, None])
    tl.store(out_sf_ptr + r * (2 * n_tiles) + n_tiles + pid_c, su, mask=r_in)


_launch_pad_hist = CachedTritonLauncher(_pad_histogram_kernel)
_launch_pad_scan = CachedTritonLauncher(_pad_scan_kernel)
_launch_fill_defaults = CachedTritonLauncher(_fill_padded_defaults_kernel)
_launch_pad_place = CachedTritonLauncher(_pad_place_kernel)
_launch_gather_reduce = CachedTritonLauncher(_gather_reduce_padded_kernel)
_launch_cast_tokens = CachedTritonLauncher(_cast_tokens_fp8_padded_kernel)
_launch_swiglu_fp8_fwd = CachedTritonLauncher(_softcapped_swiglu_fp8_fwd_kernel)
_launch_unpermute_bwd_fp8 = CachedTritonLauncher(_weighted_unpermute_bwd_fp8_kernel)
_launch_swiglu_fp8_bwd = CachedTritonLauncher(_softcapped_swiglu_fp8_bwd_kernel)


def padded_routing_capacity(n_rows: int, top_k: int, num_local_experts: int, align: int = TILE) -> int:
    """Static upper bound on total rows across ``num_local_experts`` segments each rounded up to ``align``."""
    n_valid = n_rows * top_k
    return ((n_valid + num_local_experts * (align - 1) + align - 1) // align) * align


def _argsort_routing_padded(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, align: int = TILE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, top_k = experts.shape
    device = experts.device
    rows_cap = padded_routing_capacity(n_rows, top_k, num_local_experts, align)
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
    order = torch.argsort(flat_experts, stable=True)
    sorted_e = flat_experts[order]
    counts = sync_free_bincount(sorted_e, num_local_experts, dtype=torch.long)
    segs = ((counts + align - 1) // align) * align
    padded_starts = torch.cumsum(segs, 0) - segs
    compact_starts = torch.cumsum(counts, 0) - counts
    shift = padded_starts - compact_starts
    sorted_pos = torch.arange(n_rows * top_k, device=device, dtype=torch.long) + shift[sorted_e]

    padded_tok_idx = torch.full((rows_cap,), -1, dtype=torch.int32, device=device)
    padded_weights = torch.zeros((rows_cap,), dtype=weights.dtype, device=device)
    m_indices = torch.full((rows_cap,), -1, dtype=torch.int32, device=device)
    flat_tok = torch.arange(n_rows, device=device, dtype=torch.int32).unsqueeze(1).expand(-1, top_k).reshape(-1)
    padded_tok_idx[sorted_pos] = flat_tok[order]
    padded_weights[sorted_pos] = flat_weights[order]
    m_indices[sorted_pos] = sorted_e.to(torch.int32)

    dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
    dest[order] = sorted_pos.to(torch.int32)
    inv_map = dest.view(n_rows, top_k).to(torch.long).sort(dim=1).values
    return padded_tok_idx, padded_weights, m_indices, dest, inv_map


@torch.compiler.disable
def sort_routing_padded_by_expert(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, align: int = TILE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sync-free counting sort directly into a static ``align``-aligned per-expert layout for DeepGEMM FP8 MoE."""
    if not experts.is_cuda:
        return _argsort_routing_padded(experts, weights, num_local_experts, align=align)
    n_rows, top_k = experts.shape
    device = experts.device
    k_pad = triton.next_power_of_2(top_k)
    rows = _SORT_BLOCK_SLOTS // k_pad
    e_pad = triton.next_power_of_2(num_local_experts)
    n_blocks = triton.cdiv(n_rows, rows)
    n_valid = n_rows * top_k
    rows_cap = padded_routing_capacity(n_rows, top_k, num_local_experts, align)
    experts_c, weights_c = experts.contiguous(), weights.contiguous()
    hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
    shift = torch.empty_like(hist)
    ok = torch.empty(1, dtype=torch.int32, device=device)
    dest = torch.empty(n_valid, dtype=torch.int32, device=device)
    padded_tok_idx = torch.empty((rows_cap,), dtype=torch.int32, device=device)
    padded_weights = torch.empty((rows_cap,), dtype=weights_c.dtype, device=device)
    m_indices = torch.empty((rows_cap,), dtype=torch.int32, device=device)
    inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
    dev_idx = device.index or 0
    if rows_cap > 0:
        _launch_fill_defaults(
            dev_idx,
            (triton.cdiv(rows_cap, _FILL_BLOCK),),
            (padded_weights.dtype, _FILL_BLOCK),
            (padded_tok_idx, m_indices, padded_weights, rows_cap, _FILL_BLOCK),
            {"num_warps": 4},
        )
    if n_rows > 0:
        chunk = max(1, _SORT_SCAN_TILE // e_pad)
        _launch_pad_hist(
            dev_idx,
            (n_blocks,),
            (experts_c.dtype, num_local_experts, top_k, k_pad, rows, e_pad),
            (experts_c, hist, n_rows, num_local_experts, top_k, k_pad, rows, e_pad),
        )
        _launch_pad_scan(
            dev_idx,
            (1,),
            (num_local_experts, align, e_pad, chunk),
            (hist, shift, ok, n_blocks, num_local_experts, n_valid, align, e_pad, chunk),
        )
        torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE)
        _launch_pad_place(
            dev_idx,
            (n_blocks,),
            (
                experts_c.dtype,
                weights_c.dtype,
                padded_tok_idx.dtype,
                m_indices.dtype,
                num_local_experts,
                top_k,
                k_pad,
                rows,
                e_pad,
                _SORT_LANE_BITS,
            ),
            (
                experts_c,
                weights_c,
                shift,
                dest,
                padded_tok_idx,
                padded_weights,
                m_indices,
                inv_map,
                n_rows,
                num_local_experts,
                rows_cap,
                top_k,
                k_pad,
                rows,
                e_pad,
                _SORT_LANE_BITS,
            ),
        )
    return padded_tok_idx, padded_weights, m_indices, dest, inv_map


def _gather_reduce_padded(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None
) -> torch.Tensor:
    if not src.is_cuda:
        return padded_gather_reduce(src, inv_map, weight)
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src_c = src.contiguous()
    w_arg = weight.contiguous() if weight is not None else src_c
    inv_c = inv_map.contiguous()
    has_w = weight is not None
    _launch_gather_reduce(
        src_c.device.index or 0,
        (n_out, triton.cdiv(hidden, _GATHER_BLOCK_H)),
        (src_c.dtype, w_arg.dtype, inv_c.dtype, hidden, top_k, has_w, _GATHER_BLOCK_H),
        (src_c, w_arg, inv_c, out, src_c.shape[0], hidden, top_k, has_w, _GATHER_BLOCK_H),
    )
    return out


def _cast_tokens_fp8_padded(tokens: torch.Tensor, padded_tok_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.stride(-1) != 1:
        tokens = tokens.contiguous()
    rows = padded_tok_idx.shape[0]
    width = tokens.shape[1]
    n_tiles = width // TILE
    out = tokens.new_empty((rows, width), dtype=torch.float8_e4m3fn)
    sf = tokens.new_empty((rows, n_tiles), dtype=torch.float32)
    if rows > 0:
        _launch_cast_tokens(
            tokens.device.index or 0,
            (triton.cdiv(rows, _CAST_ROWS), n_tiles),
            (tokens.dtype, width, _CAST_ROWS),
            (
                tokens,
                padded_tok_idx,
                out,
                sf,
                rows,
                width,
                tokens.stride(0),
                _CAST_ROWS,
                TILE,
                REFERENCE_AMAX_FLOOR,
                E4M3_MAX,
            ),
            {"num_warps": 4},
        )
    return out, sf


def _softcapped_swiglu_fp8_fwd(
    gate_up: torch.Tensor,
    padded_tok_idx: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = gate_up.shape[0]
    width = gate_up.shape[1] // 2
    n_tiles = width // TILE
    out = gate_up.new_empty((rows, width), dtype=torch.float8_e4m3fn)
    sf = gate_up.new_empty((rows, n_tiles), dtype=torch.float32)
    if rows > 0:
        _launch_swiglu_fp8_fwd(
            gate_up.device.index or 0,
            (triton.cdiv(rows, _GLU_ROWS), n_tiles),
            (gate_up.dtype, width, _GLU_ROWS),
            (
                gate_up,
                padded_tok_idx,
                out,
                sf,
                rows,
                width,
                gate_cap,
                1.0 / gate_cap,
                up_cap,
                1.0 / up_cap,
                _GLU_ROWS,
                TILE,
                REFERENCE_AMAX_FLOOR,
                E4M3_MAX,
            ),
            {"num_warps": 4},
        )
    return out, sf


def _weighted_unpermute_bwd_fp8(
    grad_out: torch.Tensor,
    expert_out: torch.Tensor | None,
    padded_weights: torch.Tensor,
    padded_tok_idx: torch.Tensor,
    weight_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    rows = padded_tok_idx.shape[0]
    hidden = grad_out.shape[1]
    n_tiles = hidden // TILE
    out_fp8 = grad_out.new_empty((rows, hidden), dtype=torch.float8_e4m3fn)
    out_sf = grad_out.new_empty((rows, n_tiles), dtype=torch.float32)
    grad_w = (
        grad_out.new_empty((rows,), dtype=torch.float32)
        if weight_grad
        else device_placeholder(grad_out.device, torch.float32)
    )
    if rows > 0:
        exp_arg = expert_out if weight_grad and expert_out is not None else grad_out
        _launch_unpermute_bwd_fp8(
            grad_out.device.index or 0,
            (triton.cdiv(rows, _UNPERM_ROWS),),
            (grad_out.dtype, exp_arg.dtype, padded_weights.dtype, hidden, _UNPERM_ROWS, n_tiles),
            (
                grad_out,
                exp_arg,
                padded_weights,
                padded_tok_idx,
                out_fp8,
                out_sf,
                grad_w,
                rows,
                hidden,
                grad_out.stride(0),
                int(weight_grad),
                _UNPERM_ROWS,
                n_tiles,
                TILE,
                GRADIENT_AMAX_FLOOR,
                E4M3_MAX,
            ),
            {"num_warps": 4},
        )
    return out_fp8, out_sf, grad_w if weight_grad else None


def _softcapped_swiglu_fp8_bwd(
    gate_up: torch.Tensor,
    d_act: torch.Tensor,
    padded_tok_idx: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = gate_up.shape[0]
    width = d_act.shape[1]
    n_tiles = width // TILE
    out_fp8 = gate_up.new_empty((rows, 2 * width), dtype=torch.float8_e4m3fn)
    out_sf = gate_up.new_empty((rows, 2 * n_tiles), dtype=torch.float32)
    if rows > 0:
        _launch_swiglu_fp8_bwd(
            gate_up.device.index or 0,
            (triton.cdiv(rows, _GLU_ROWS), n_tiles),
            (gate_up.dtype, d_act.dtype, width, _GLU_ROWS),
            (
                gate_up,
                d_act,
                padded_tok_idx,
                out_fp8,
                out_sf,
                rows,
                width,
                gate_cap,
                1.0 / gate_cap,
                up_cap,
                1.0 / up_cap,
                _GLU_ROWS,
                TILE,
                GRADIENT_AMAX_FLOOR,
                E4M3_MAX,
            ),
            {"num_warps": 4},
        )
    return out_fp8, out_sf


class _FrozenFP8SoftcappedMoE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        experts: torch.Tensor,
        w_gu_data: torch.Tensor,
        w_gu_sf: torch.Tensor,
        w_dn_data: torch.Tensor,
        w_dn_sf: torch.Tensor,
        num_local_experts: int,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        deep_gemm, _ = _deep_gemm()
        padded_tok_idx, padded_weights, m_indices, dest, inv_map = sort_routing_padded_by_expert(
            experts, weights, num_local_experts, align=TILE
        )
        rows_cap = padded_tok_idx.shape[0]
        hidden = tokens.shape[1]
        intermediate = w_dn_data.shape[1]

        a1_op = _cast_tokens_fp8_padded(tokens, padded_tok_idx)
        gate_up = tokens.new_empty((rows_cap, 2 * intermediate), dtype=torch.bfloat16)
        deep_gemm.m_grouped_fp8_gemm_nn_contiguous(a1_op, (w_gu_data, w_gu_sf), gate_up, m_indices)

        a2_op = _softcapped_swiglu_fp8_fwd(gate_up, padded_tok_idx, gate_cap, up_cap)
        expert_out = tokens.new_empty((rows_cap, hidden), dtype=torch.bfloat16)
        deep_gemm.m_grouped_fp8_gemm_nn_contiguous(a2_op, (w_dn_data, w_dn_sf), expert_out, m_indices)

        out = _gather_reduce_padded(expert_out, inv_map, padded_weights)
        need_wgrad = ctx.needs_input_grad[1]
        ctx.save_for_backward(
            gate_up,
            expert_out if need_wgrad else None,
            padded_tok_idx,
            padded_weights,
            m_indices,
            dest,
            inv_map,
            w_gu_data,
            w_gu_sf,
            w_dn_data,
            w_dn_sf,
        )
        ctx.meta = (weights.shape, weights.dtype, tokens.dtype, intermediate, hidden, gate_cap, up_cap, need_wgrad)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (
            gate_up,
            expert_out,
            padded_tok_idx,
            padded_weights,
            m_indices,
            dest,
            inv_map,
            w_gu_data,
            w_gu_sf,
            w_dn_data,
            w_dn_sf,
        ) = ctx.saved_tensors
        weights_shape, weights_dtype, tokens_dtype, intermediate, hidden, gate_cap, up_cap, need_wgrad = ctx.meta
        need_xgrad = ctx.needs_input_grad[0]
        if not (need_xgrad or need_wgrad):
            return (None,) * 10
        deep_gemm, _ = _deep_gemm()
        rows_cap = padded_tok_idx.shape[0]

        g2_fp8, g2_sf, grad_padded_w = _weighted_unpermute_bwd_fp8(
            grad_out, expert_out, padded_weights, padded_tok_idx, need_wgrad
        )
        grad_weights = None
        if need_wgrad and grad_padded_w is not None:
            gw = grad_padded_w.gather(0, dest).view(weights_shape)
            grad_weights = gw if gw.dtype is weights_dtype else gw.to(weights_dtype)

        grad_tokens = None
        if need_xgrad:
            d_act = grad_out.new_empty((rows_cap, intermediate), dtype=torch.bfloat16)
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous((g2_fp8, g2_sf), (w_dn_data, w_dn_sf), d_act, m_indices)

            g1_op = _softcapped_swiglu_fp8_bwd(gate_up, d_act, padded_tok_idx, gate_cap, up_cap)
            d_sorted = grad_out.new_empty((rows_cap, hidden), dtype=torch.bfloat16)
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(g1_op, (w_gu_data, w_gu_sf), d_sorted, m_indices)

            grad_tokens = _gather_reduce_padded(d_sorted, inv_map)
            if grad_tokens.dtype is not tokens_dtype:
                grad_tokens = grad_tokens.to(tokens_dtype)

        return grad_tokens, grad_weights, None, None, None, None, None, None, None, None


def frozen_fp8_softcapped_moe(
    layer,
    tokens: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Run ``layer``'s frozen softcapped-SwiGLU experts end-to-end on DeepGEMM FP8 with zero host syncs."""
    w_gu_data, w_gu_sf, w_dn_data, w_dn_sf = _get_cached_fp8_weights(layer)
    combine: GluCombine = layer._fused_glu_mul
    return _FrozenFP8SoftcappedMoE.apply(
        tokens,
        weights,
        experts,
        w_gu_data,
        w_gu_sf,
        w_dn_data,
        w_dn_sf,
        layer.experts_per_rank,
        float(combine.alpha),
        float(combine.limit),
    )


def warm_padded_route_sort_kernels(
    top_k: int, num_local_experts: int, device: torch.device, align: int = TILE
) -> None:
    """Compile the sync-free padded route-sort Triton kernels once for ``(top_k, num_local_experts, align)``."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device)
    sort_routing_padded_by_expert(experts, weights, num_local_experts, align=align)


def warm_frozen_fp8_moe_layer(layer, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
    """Pre-quantize frozen FP8 weights and compile all Triton + DeepGEMM kernels once before graph capture."""
    probe = torch.zeros((16, hidden), device=device, dtype=dtype, requires_grad=True)
    if not uses_frozen_fp8_moe(layer, probe):
        return
    warm_padded_route_sort_kernels(top_k, layer.experts_per_rank, device, align=TILE)
    experts = (torch.arange(16 * top_k, device=device, dtype=torch.long) % layer.experts_per_rank).view(16, top_k)
    weights = torch.full((16, top_k), 1.0 / top_k, device=device, dtype=torch.float32, requires_grad=True)
    out = frozen_fp8_softcapped_moe(layer, probe, experts, weights)
    torch.autograd.grad(out.sum(), (probe, weights))
