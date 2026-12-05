"""Fused Nemotron-H group-limited sigmoid router and exact TensorCore fp32-output router linear.

Replaces ``F.linear(flat.float(), weight.float())`` on bf16 CUDA weights with ``mm_fp32`` forward and a two-term
``bf16`` split (``g_hi + g_lo``, 16-bit mantissa precision) backward, and fuses the 14 eager group-limited sigmoid
top-k / renormalization ops into one forward and one backward Triton kernel."""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, mm_fp32

_MAX_ROUTER_EXPERTS = 1024


def uses_nemotron_fused_router() -> bool:
    """Whether Nemotron-H's fused router linear and group-limited sigmoid kernels are enabled."""
    return env_flag("HALO_NEMOTRON_FUSED_ROUTER", True)


def _device_ctx(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    t = type(tensor)
    if t is torch.nn.Parameter:
        return type(tensor.data) is torch.Tensor
    return t is torch.Tensor


class _Fp32Bf16SplitRouterLinear(torch.autograd.Function):
    """Exact fp32-output linear for bf16 CUDA ``[N, H] @ [E, H]^T`` keeping both passes on bf16 Tensor Cores.

    Forward ``mm_fp32`` is lossless for bf16 operands (8x8-bit mantissa product fits in fp32's 24-bit mantissa).
    Backward splits fp32 ``d_logits`` into ``g_hi = g.to(bf16)`` and ``g_lo = (g - g_hi.float()).to(bf16)`` (16-bit
    mantissa precision, identical exponent range to fp32) so neither ``flat.float()`` nor ``weight.float()`` is copied.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        wc = weight.contiguous()
        ctx.save_for_backward(xc, wc)
        return mm_fp32(xc, wc.t())

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        g = grad_out.float()
        g_hi = g.to(torch.bfloat16)
        g_lo = (g - g_hi.float()).to(torch.bfloat16)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = (mm_fp32(g_hi, weight) + mm_fp32(g_lo, weight)).to(x.dtype)
        if ctx.needs_input_grad[1]:
            dw = (mm_fp32(g_hi.t(), x) + mm_fp32(g_lo.t(), x)).to(weight.dtype)
        return dx, dw


def supports_nemotron_router_linear(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``x @ weight.T`` can run on bf16 Tensor Cores with exact fp32 accumulation."""
    return (
        _is_plain_tensor(x)
        and _is_plain_tensor(weight)
        and x.is_cuda
        and weight.device == x.device
        and x.ndim == 2
        and weight.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] == weight.shape[1]
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape[0] % GEMM_ALIGNMENT == 0
        and weight.shape[1] % GEMM_ALIGNMENT == 0
    )


def nemotron_router_linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``F.linear(x.float(), weight.float())`` on bf16 Tensor Cores when eligible, else eager fp32."""
    with torch.amp.autocast(x.device.type, enabled=False):
        if supports_nemotron_router_linear(x, weight):
            return _Fp32Bf16SplitRouterLinear.apply(x, weight)
        return torch.nn.functional.linear(x.float(), weight.float())


@triton.jit(do_not_specialize=["n_rows", "scaling", "eps"])
def _group_limited_sigmoid_router_fwd_kernel(
    logits_ptr,
    bias_ptr,
    idx_out_ptr,
    w_out_ptr,
    scores_out_ptr,
    n_rows,
    scaling,
    eps,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    E: tl.constexpr,
    N_GROUP: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOP_K: tl.constexpr,
):
    """Fused sigmoid -> +bias -> group top-2 sum -> top-k groups -> top-k experts -> renorm * scaling.

    Deterministic lowest-index tie-breaking: every argmax masks the picked lane to ``-inf``, so equal scores still
    select strictly distinct groups and experts."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    e_offs = tl.arange(0, E)
    logits = tl.load(logits_ptr + row * E + e_offs).to(tl.float32)
    scores = tl.sigmoid(logits)
    tl.store(scores_out_ptr + row * E + e_offs, scores)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + e_offs).to(tl.float32)
        sel = scores + bias
    else:
        sel = scores

    if N_GROUP > 1:
        E_PER_G: tl.constexpr = E // N_GROUP
        sel_2d = sel.reshape(N_GROUP, E_PER_G)
        g_offs = tl.arange(0, E_PER_G)
        m1 = tl.max(sel_2d, axis=1)
        idx1 = tl.argmax(sel_2d, axis=1)
        sel_no1 = tl.where(g_offs[None, :] == idx1[:, None], float("-inf"), sel_2d)
        m2 = tl.max(sel_no1, axis=1)
        g_scores = m1 + m2

        g_id = tl.arange(0, N_GROUP)
        g_keep = tl.zeros((N_GROUP,), dtype=tl.int1)
        g_cur = g_scores
        for _ in tl.static_range(TOPK_GROUP):
            best_g = tl.argmax(g_cur, axis=0)
            is_best = g_id == best_g
            g_keep = g_keep | is_best
            g_cur = tl.where(is_best, float("-inf"), g_cur)

        keep_flat = tl.broadcast_to(g_keep[:, None], (N_GROUP, E_PER_G)).reshape(E)
        cand = tl.where(keep_flat, sel, float("-inf"))
    else:
        cand = sel

    w_sum = 0.0
    for k in tl.static_range(TOP_K):
        best_e = tl.argmax(cand, axis=0)
        is_best = e_offs == best_e
        w_k = tl.sum(tl.where(is_best, scores, 0.0), axis=0)
        w_sum += w_k
        tl.store(idx_out_ptr + row * TOP_K + k, best_e.to(tl.int64))
        tl.store(w_out_ptr + row * TOP_K + k, w_k)
        cand = tl.where(is_best, float("-inf"), cand)

    inv_denom = (1.0 / (w_sum + eps)) if NORM_TOPK else 1.0
    factor = inv_denom * scaling
    for k in tl.static_range(TOP_K):
        wk = tl.load(w_out_ptr + row * TOP_K + k)
        tl.store(w_out_ptr + row * TOP_K + k, wk * factor)


@triton.jit(do_not_specialize=["n_rows", "scaling", "eps"])
def _group_limited_sigmoid_router_bwd_kernel(
    dw_ptr,
    idx_ptr,
    scores_ptr,
    dlogits_ptr,
    n_rows,
    scaling,
    eps,
    NORM_TOPK: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    e_offs = tl.arange(0, E)
    scores = tl.load(scores_ptr + row * E + e_offs)

    w_sum = 0.0
    dot_dw_w = 0.0
    for k in tl.static_range(TOP_K):
        ek = tl.load(idx_ptr + row * TOP_K + k).to(tl.int32)
        dwk = tl.load(dw_ptr + row * TOP_K + k).to(tl.float32) * scaling
        wk = tl.sum(tl.where(e_offs == ek, scores, 0.0), axis=0)
        w_sum += wk
        dot_dw_w += dwk * wk

    inv_denom = (1.0 / (w_sum + eps)) if NORM_TOPK else 1.0
    d_scores = tl.zeros((E,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        ek = tl.load(idx_ptr + row * TOP_K + k).to(tl.int32)
        dwk = tl.load(dw_ptr + row * TOP_K + k).to(tl.float32) * scaling
        ds_k = ((dwk - dot_dw_w * inv_denom) * inv_denom) if NORM_TOPK else dwk
        d_scores = tl.where(e_offs == ek, d_scores + ds_k, d_scores)

    d_logits = d_scores * scores * (1.0 - scores)
    tl.store(dlogits_ptr + row * E + e_offs, d_logits)


def _router_num_warps(num_experts: int) -> int:
    return 2 if num_experts <= 128 else 4


def supports_nemotron_group_limited_router(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    n_group: int,
    topk_group: int,
    top_k: int,
) -> bool:
    """Whether group-limited sigmoid routing can run in the fused Triton kernel."""
    if not (_is_plain_tensor(logits) and logits.is_cuda and logits.ndim == 2):
        return False
    n_rows, num_experts = logits.shape
    if n_rows <= 0 or num_experts <= 0 or num_experts > _MAX_ROUTER_EXPERTS:
        return False
    if num_experts & (num_experts - 1) != 0:
        return False
    if n_group < 1 or num_experts % n_group != 0 or not (1 <= topk_group <= n_group):
        return False
    if n_group > 1 and (num_experts // n_group) < 2:
        return False
    if not (1 <= top_k <= (num_experts // n_group) * topk_group):
        return False
    if bias is not None and not (
        _is_plain_tensor(bias) and bias.device == logits.device and bias.ndim == 1 and bias.shape[0] == num_experts
    ):
        return False
    return logits.dtype in (torch.float32, torch.bfloat16, torch.float16)


class _FusedGroupLimitedSigmoidRouter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        n_group: int,
        topk_group: int,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lc = logits.contiguous()
        n_rows, num_experts = lc.shape
        idx = torch.empty((n_rows, top_k), device=lc.device, dtype=torch.int64)
        weights = torch.empty((n_rows, top_k), device=lc.device, dtype=torch.float32)
        scores = torch.empty((n_rows, num_experts), device=lc.device, dtype=torch.float32)
        b_arg = bias.contiguous() if bias is not None else lc
        with _device_ctx(lc.device):
            _group_limited_sigmoid_router_fwd_kernel[(n_rows,)](
                lc,
                b_arg,
                idx,
                weights,
                scores,
                n_rows,
                float(routed_scaling_factor),
                float(eps),
                HAS_BIAS=bias is not None,
                NORM_TOPK=norm_topk_prob,
                E=num_experts,
                N_GROUP=n_group,
                TOPK_GROUP=topk_group,
                TOP_K=top_k,
                num_warps=_router_num_warps(num_experts),
            )
        ctx.save_for_backward(idx, scores)
        ctx.meta = (norm_topk_prob, float(routed_scaling_factor), float(eps), num_experts, top_k, logits.dtype)
        ctx.mark_non_differentiable(idx)
        return idx, weights

    @staticmethod
    @once_differentiable
    def backward(ctx, _grad_idx, grad_weights: torch.Tensor | None):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        idx, scores = ctx.saved_tensors
        norm_topk_prob, scaling, eps, num_experts, top_k, out_dtype = ctx.meta
        n_rows = scores.shape[0]
        d_logits = torch.empty((n_rows, num_experts), device=scores.device, dtype=torch.float32)
        with _device_ctx(scores.device):
            _group_limited_sigmoid_router_bwd_kernel[(n_rows,)](
                grad_weights.contiguous(),
                idx,
                scores,
                d_logits,
                n_rows,
                scaling,
                eps,
                NORM_TOPK=norm_topk_prob,
                E=num_experts,
                TOP_K=top_k,
                num_warps=_router_num_warps(num_experts),
            )
        return d_logits.to(out_dtype), None, None, None, None, None, None, None


def fused_group_limited_sigmoid_router(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    n_group: int,
    topk_group: int,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid + group-limited top-k + renormalization + scaling; returns ``(topk_indices, topk_weights)``."""
    return _FusedGroupLimitedSigmoidRouter.apply(
        logits, bias, n_group, topk_group, top_k, norm_topk_prob, routed_scaling_factor, eps
    )


def warm_nemotron_router_kernels(
    device: torch.device,
    *,
    num_experts: int,
    n_group: int,
    topk_group: int,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float = 1.0,
    has_bias: bool = True,
    bias_dtype: torch.dtype = torch.float32,
    eps: float = 1e-20,
) -> None:
    """Compile forward and backward Nemotron-H group-limited sigmoid router binaries once at load."""
    logits = torch.zeros((2, num_experts), device=device, dtype=torch.float32, requires_grad=True)
    bias = torch.zeros((num_experts,), device=device, dtype=bias_dtype) if has_bias else None
    if not supports_nemotron_group_limited_router(logits, bias, n_group, topk_group, top_k):
        return
    _, weights = fused_group_limited_sigmoid_router(
        logits,
        bias,
        n_group=n_group,
        topk_group=topk_group,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
    )
    torch.autograd.grad(weights.sum(), (logits,))
