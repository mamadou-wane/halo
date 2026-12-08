"""Fused exact-FP32 (``tf32x3``) router GEMM + sigmoid + bias + top-k + renorm with sparse top-k backward for frozen
Inkling 2 MoE routers on CUDA."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.inkling2_norms import device_placeholder
from halo.kernels.triton_launch import CachedTritonLauncher

FUSED_ROUTER_ENV = "HALO_INKLING2_FUSED_ROUTER"
_BM_SMALL = 16
_BM_LARGE = 64
_BM_LOW_SMEM = 32
_LARGE_ROWS_THRESHOLD = 2048
_BK = 64
_NUM_STAGES = 3
_LOW_SMEM_STAGES = 2
# BM=64, E_PAD=128, BK=64, 3 stages in fp32 needs ~144 KiB SMEM (> 101 KiB sm_120 optin ceiling).
_HIGH_SMEM_BYTES = 148_000
_BWD_BLOCK_H = 256
_MAX_EXPERTS = 256
_MAX_TOP_K = 16
_W_CACHE_ATTR = "_halo_router_w_fp32"


@functools.lru_cache(maxsize=8)
def _router_device_cfg(device_index: int) -> tuple[int, int]:
    """Return ``(bm_large, num_stages)`` that fits within the device's opt-in shared-memory ceiling."""
    props = torch.cuda.get_device_properties(device_index)
    smem = getattr(props, "shared_memory_per_block_optin", getattr(props, "shared_memory_per_block", 0))
    if smem >= _HIGH_SMEM_BYTES:
        return _BM_LARGE, _NUM_STAGES
    return _BM_LOW_SMEM, _LOW_SMEM_STAGES


def _router_fwd_tile(
    n_rows: int, e_pad: int, device_index: int, bm_override: int | None = None
) -> tuple[int, int, int]:
    """Choose ``(BM, num_warps, num_stages)`` so large sequences reuse weights while staying under device SMEM."""
    bm_large, stages = _router_device_cfg(device_index)
    if bm_override is not None:
        bm = min(bm_override, bm_large)
    elif n_rows >= _LARGE_ROWS_THRESHOLD and e_pad <= 128:
        bm = bm_large
    else:
        bm = _BM_SMALL
    return bm, 8 if bm >= 64 else 4, stages


@triton.jit(do_not_specialize=["n_rows", "flat_stride"])
def _fused_router_tf32x3_fwd_kernel(
    flat_ptr,
    w_ptr,
    bias_ptr,
    topk_idx_ptr,
    topk_scores_ptr,
    topk_weights_ptr,
    denom_ptr,
    n_rows,
    hidden,
    num_experts,
    flat_stride,
    route_scale,
    norm_eps,
    HAS_BIAS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    """Fused ``flat @ W^T`` in exact IEEE-fp32 via 3-pass ``tf32x3`` + sigmoid + bias + top-k + renorm."""
    row0 = tl.program_id(0).to(tl.int64) * BM
    rs = row0 + tl.arange(0, BM)
    es = tl.arange(0, E_PAD)
    r_mask = rs < n_rows
    e_mask = es < num_experts

    acc = tl.zeros((BM, E_PAD), dtype=tl.float32)
    for k0 in range(0, hidden, BK):
        ks = k0 + tl.arange(0, BK)
        k_mask = ks < hidden
        a = tl.load(
            flat_ptr + rs[:, None] * flat_stride + ks[None, :],
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        b_t = tl.load(
            w_ptr + es[:, None] * hidden + ks[None, :],
            mask=e_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(a, tl.trans(b_t), acc, input_precision="tf32x3")

    scores = tl.sigmoid(acc)
    if HAS_BIAS:
        bias_v = tl.load(bias_ptr + es, mask=e_mask, other=0.0).to(tl.float32)
        biased = scores + bias_v[None, :]
    else:
        biased = scores
    biased = tl.where(e_mask[None, :], biased, float("-inf"))

    ks_out = tl.arange(0, K_PAD)
    s_tile = tl.zeros((BM, K_PAD), dtype=tl.float32)
    sum_s = tl.zeros((BM,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best_e = tl.argmax(biased, axis=1)
        is_best = es[None, :] == best_e[:, None]
        best_s = tl.sum(tl.where(is_best, scores, 0.0), axis=1)
        biased = tl.where(is_best, float("-inf"), biased)
        sum_s += best_s
        s_tile = tl.where((ks_out == k)[None, :], best_s[:, None], s_tile)
        tl.store(topk_idx_ptr + rs * TOP_K + k, best_e.to(tl.int64), mask=r_mask)

    denom = sum_s + norm_eps
    tl.store(denom_ptr + rs, denom, mask=r_mask)
    inv_denom = route_scale / denom
    k_out_mask = ks_out < TOP_K
    out_mask = r_mask[:, None] & k_out_mask[None, :]
    tl.store(topk_scores_ptr + rs[:, None] * TOP_K + ks_out[None, :], s_tile, mask=out_mask)
    tl.store(topk_weights_ptr + rs[:, None] * TOP_K + ks_out[None, :], s_tile * inv_denom[:, None], mask=out_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_router_sparse_bwd_kernel(
    dw_ptr,
    topk_idx_ptr,
    topk_scores_ptr,
    denom_ptr,
    w_ptr,
    d_flat_ptr,
    n_rows,
    hidden,
    route_scale,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Exact sparse backward over the ``TOP_K`` selected experts (all other ``E - TOP_K`` logit grads are zero)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden

    ks = tl.arange(0, K_PAD)
    k_mask = ks < TOP_K
    s = tl.load(topk_scores_ptr + row * TOP_K + ks, mask=k_mask, other=0.0)
    dw = tl.load(dw_ptr + row * TOP_K + ks, mask=k_mask, other=0.0).to(tl.float32)
    denom = tl.load(denom_ptr + row)
    dot = tl.sum(dw * s, axis=0) / denom
    ds = (route_scale / denom) * (dw - dot)
    dlogit = ds * s * (1.0 - s)

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        dl_j = tl.sum(tl.where(ks == j, dlogit, 0.0), axis=0)
        e_j = tl.load(topk_idx_ptr + row * TOP_K + j).to(tl.int64)
        w_j = tl.load(w_ptr + e_j * hidden + cols, mask=col_mask, other=0.0)
        acc += dl_j * w_j
    tl.store(d_flat_ptr + row * hidden + cols, acc.to(d_flat_ptr.dtype.element_ty), mask=col_mask)


_launch_router_fwd = CachedTritonLauncher(_fused_router_tf32x3_fwd_kernel)
_launch_router_bwd = CachedTritonLauncher(_fused_router_sparse_bwd_kernel)


class _FusedFrozenRouter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        w_fp32: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        route_scale: float,
        norm_eps: float,
        bm_override: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        n_rows, hidden = flat.shape
        num_experts = w_fp32.shape[0]
        e_pad = max(16, triton.next_power_of_2(num_experts))
        k_pad = triton.next_power_of_2(top_k)
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else device_placeholder(flat.device, torch.float32)

        topk_idx = torch.empty((n_rows, top_k), device=flat.device, dtype=torch.long)
        topk_scores = torch.empty((n_rows, top_k), device=flat.device, dtype=torch.float32)
        topk_weights = torch.empty((n_rows, top_k), device=flat.device, dtype=torch.float32)
        denom = torch.empty((n_rows,), device=flat.device, dtype=torch.float32)

        if n_rows > 0:
            dev_idx = flat.device.index or 0
            bm, warps, stages = _router_fwd_tile(n_rows, e_pad, dev_idx, bm_override)
            _launch_router_fwd(
                dev_idx,
                (triton.cdiv(n_rows, bm),),
                (flat.dtype, bias_c.dtype, hidden, num_experts, has_bias, top_k, k_pad, e_pad, bm, warps, stages),
                (
                    flat,
                    w_fp32,
                    bias_c,
                    topk_idx,
                    topk_scores,
                    topk_weights,
                    denom,
                    n_rows,
                    hidden,
                    num_experts,
                    flat.stride(0),
                    route_scale,
                    norm_eps,
                    has_bias,
                    top_k,
                    k_pad,
                    e_pad,
                    bm,
                    _BK,
                ),
                {"num_warps": warps, "num_stages": stages},
            )
        ctx.save_for_backward(topk_idx, topk_scores, denom, w_fp32)
        ctx.meta = (flat.dtype, top_k, k_pad, route_scale)
        ctx.mark_non_differentiable(topk_idx)
        ctx.set_materialize_grads(False)
        return topk_idx, topk_weights

    @staticmethod
    @once_differentiable
    def backward(ctx, _idx_grad, grad_weights: torch.Tensor | None):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        topk_idx, topk_scores, denom, w_fp32 = ctx.saved_tensors
        flat_dtype, top_k, k_pad, route_scale = ctx.meta
        n_rows = topk_idx.shape[0]
        hidden = w_fp32.shape[1]
        dw = grad_weights.contiguous()
        d_flat = torch.empty((n_rows, hidden), device=dw.device, dtype=flat_dtype)
        if n_rows > 0:
            _launch_router_bwd(
                dw.device.index or 0,
                (n_rows, triton.cdiv(hidden, _BWD_BLOCK_H)),
                (dw.dtype, flat_dtype, hidden, top_k, k_pad),
                (
                    dw,
                    topk_idx,
                    topk_scores,
                    denom,
                    w_fp32,
                    d_flat,
                    n_rows,
                    hidden,
                    route_scale,
                    top_k,
                    k_pad,
                    _BWD_BLOCK_H,
                ),
                {"num_warps": 4},
            )
        return d_flat, None, None, None, None, None, None


def get_cached_router_weight_fp32(owner, weight: torch.Tensor) -> torch.Tensor:
    """Cache contiguous fp32 router weight on ``owner`` keyed on ``(data_ptr, _version)``."""
    if weight.dtype is torch.float32 and weight.is_contiguous():
        return weight
    if not weight.is_inference() and not torch.is_inference_mode_enabled():
        key = (weight.data_ptr(), weight._version)
        cached = getattr(owner, _W_CACHE_ATTR, None)
        if cached is not None and cached[0] == key and not cached[1].is_inference():
            return cached[1]
        w_fp32 = weight.detach().float().contiguous()
        setattr(owner, _W_CACHE_ATTR, (key, w_fp32))
        return w_fp32
    return weight.detach().float().contiguous()


def fused_frozen_sigmoid_router(
    flat: torch.Tensor,
    w_fp32: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    route_scale: float,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused exact-FP32 (``tf32x3``) router GEMM + sigmoid + selection bias + top-k + renorm."""
    return _FusedFrozenRouter.apply(flat, w_fp32, bias, int(top_k), float(route_scale), float(norm_eps))


def uses_fused_inkling2_router(layer, flat: torch.Tensor) -> bool:
    """True when ``EPInkling2MoELayer`` can run its frozen sigmoid router through the fused ``tf32x3`` kernel."""
    if not env_flag(FUSED_ROUTER_ENV, True):
        return False
    if type(flat) is not torch.Tensor or not flat.is_cuda or flat.dtype is torch.float64:
        return False
    if flat.ndim != 2 or flat.shape[0] == 0:
        return False
    if layer.ep_size != 1 or layer.n_group != 1 or not layer.norm_topk_prob:
        return False
    if layer._forced_topk_indices is not None:
        return False
    if layer._transient_balancing_bias(flat) is not None:
        return False
    gate = layer.gate
    if gate._forward_hooks or gate._forward_pre_hooks or gate._backward_hooks or gate._backward_pre_hooks:
        return False
    if getattr(gate, "bias", None) is not None:
        return False
    weight = getattr(gate, "weight", None)
    if (
        weight is None
        or type(weight.data) is not torch.Tensor
        or weight.requires_grad
        or not weight.is_cuda
        or weight.ndim != 2
    ):
        return False
    num_experts = weight.shape[0]
    if not (1 <= num_experts <= _MAX_EXPERTS and 1 <= layer.top_k <= _MAX_TOP_K and layer.top_k <= num_experts):
        return False
    target = layer._native_balancing_target()
    if target is None and layer._native_balancing_attr and not layer._native_slot_absence_is_legal():
        return False
    if target is not None:
        bias = getattr(*target)
        if not isinstance(bias, torch.Tensor) or not bias.is_cuda or bias.shape != (num_experts,):
            return False
    return True


def warm_inkling2_router_kernels(
    device: torch.device,
    flat_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    hidden: int,
    num_experts: int,
    top_k: int,
) -> None:
    """Compile both small- and large-sequence fused router forward kernels + sparse backward once before capture."""
    flat = torch.zeros((_BM_SMALL, hidden), device=device, dtype=flat_dtype, requires_grad=True)
    w = torch.zeros((num_experts, hidden), device=device, dtype=torch.float32)
    bias = torch.zeros((num_experts,), device=device, dtype=bias_dtype) if bias_dtype is not None else None
    e_pad = max(16, triton.next_power_of_2(num_experts))
    bm_large, _ = _router_device_cfg(device.index or 0)
    bms = (_BM_SMALL, bm_large) if e_pad <= 128 else (_BM_SMALL,)
    for bm in bms:
        _, weights = _FusedFrozenRouter.apply(flat, w, bias, int(top_k), 1.0, 1e-20, bm)
        torch.autograd.grad(weights.sum(), (flat,))
