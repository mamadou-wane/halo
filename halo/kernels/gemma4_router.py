"""Triton kernels for Gemma 4's MoE router (``Gemma4TextRouter``).

Fuses pre-projection weightless RMSNorm + scale and post-projection top-k renormalization + ``per_expert_scale``
multiplication, replacing PyTorch's atomic-contended indexing backward with a persistent deterministic reduction."""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_RENORM_ROWS_PER_CTA = 16
_sm_counts: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 8
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_counts.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_counts[idx] = count
    return count


def _device_ctx(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _norm_num_warps(block_h: int) -> int:
    if block_h <= 1024:
        return 4
    if block_h <= 2048:
        return 8
    return 16


@triton.jit
def _router_norm_scale_fwd_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    rstd_ptr,
    stride_xr,
    stride_or,
    scalar_root_size,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    valid = offs < HIDDEN

    x = tl.load(x_ptr + row * stride_xr + offs, mask=valid, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + offs, mask=valid, other=0.0).to(tl.float32)

    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x * x, axis=0), HIDDEN) + eps))
    tl.store(rstd_ptr + row, rstd)

    # Match stock Gemma4TextRouter's three output-dtype roundings (norm -> *scale -> *scalar_root_size)
    # so bf16 router logits do not flip near-tied top-k expert selections.
    out_dtype = out_ptr.dtype.element_ty
    n_q = (x * rstd).to(out_dtype).to(tl.float32)
    ns_q = (n_q * scale).to(out_dtype).to(tl.float32)
    y = (ns_q * scalar_root_size).to(out_dtype)
    tl.store(out_ptr + row * stride_or + offs, y, mask=valid)


@triton.jit(do_not_specialize=["num_rows", "num_programs"])
def _router_norm_scale_bwd_kernel(
    dy_ptr,
    x_ptr,
    scale_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dscale_ptr,
    stride_gr,
    stride_xr,
    stride_dxr,
    num_rows,
    num_programs,
    scalar_root_size,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    COMPUTE_DSCALE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    valid = offs < HIDDEN

    eff_scale = tl.load(scale_ptr + offs, mask=valid, other=0.0).to(tl.float32) * scalar_root_size
    dscale_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    inv_h = 1.0 / HIDDEN
    dx_dtype = dx_ptr.dtype.element_ty

    row = pid
    while row < num_rows:
        dy = tl.load(dy_ptr + row * stride_gr + offs, mask=valid, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        n = tl.load(x_ptr + row * stride_xr + offs, mask=valid, other=0.0).to(tl.float32) * rstd

        if COMPUTE_DSCALE:
            dscale_acc += dy * n

        g = dy * eff_scale
        dot = tl.sum(g * n, axis=0) * inv_h
        dx = (g - n * dot) * rstd
        tl.store(dx_ptr + row * stride_dxr + offs, dx.to(dx_dtype), mask=valid)
        row += num_programs

    if COMPUTE_DSCALE:
        tl.store(partial_dscale_ptr + pid * HIDDEN + offs, dscale_acc * scalar_root_size, mask=valid)


@triton.jit(do_not_specialize=["num_rows"])
def _router_renorm_scale_fwd_kernel(
    topk_vals_ptr,
    topk_idx_ptr,
    pes_ptr,
    weights_out_ptr,
    stride_vr,
    stride_ir,
    stride_wr,
    num_rows,
    ROWS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row_base = tl.program_id(0).to(tl.int64) * ROWS
    r_offs = row_base + tl.arange(0, ROWS)
    r_valid = r_offs < num_rows
    k_offs = tl.arange(0, BLOCK_K)
    k_valid = k_offs < TOP_K
    mask = r_valid[:, None] & k_valid[None, :]

    vals = tl.load(
        topk_vals_ptr + r_offs[:, None] * stride_vr + k_offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    idx = tl.load(
        topk_idx_ptr + r_offs[:, None] * stride_ir + k_offs[None, :],
        mask=mask,
        other=0,
    ).to(tl.int64)
    pes = tl.load(pes_ptr + idx, mask=mask, other=0.0).to(tl.float32)

    denom = tl.sum(vals, axis=1)[:, None]
    safe_denom = tl.where(denom > 0.0, denom, 1.0)
    norm_vals = tl.where(denom > 0.0, tl.div_rn(vals, safe_denom), 0.0)
    out = norm_vals * pes
    tl.store(
        weights_out_ptr + r_offs[:, None] * stride_wr + k_offs[None, :],
        out.to(weights_out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["num_rows", "num_programs"])
def _router_topk_scale_bwd_kernel(
    d_weights_ptr,
    d_probs_ptr,
    probs_ptr,
    topk_vals_ptr,
    topk_idx_ptr,
    pes_ptr,
    d_logits_ptr,
    partial_dpes_ptr,
    stride_gwr,
    stride_gpr,
    stride_pr,
    stride_vr,
    stride_ir,
    stride_dlr,
    num_rows,
    num_programs,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_D_PROBS: tl.constexpr,
    HAS_D_WEIGHTS: tl.constexpr,
    COMPUTE_DPES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    e_offs = tl.arange(0, BLOCK_E)
    e_valid = e_offs < NUM_EXPERTS
    k_offs = tl.arange(0, BLOCK_K)
    k_valid = k_offs < TOP_K

    dpes_acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
    dl_dtype = d_logits_ptr.dtype.element_ty

    row = pid
    while row < num_rows:
        if HAS_D_PROBS:
            d_p = tl.load(d_probs_ptr + row * stride_gpr + e_offs, mask=e_valid, other=0.0).to(tl.float32)
        else:
            d_p = tl.zeros((BLOCK_E,), dtype=tl.float32)

        if HAS_D_WEIGHTS:
            vals = tl.load(topk_vals_ptr + row * stride_vr + k_offs, mask=k_valid, other=0.0).to(tl.float32)
            idx = tl.load(topk_idx_ptr + row * stride_ir + k_offs, mask=k_valid, other=0).to(tl.int64)
            gw = tl.load(d_weights_ptr + row * stride_gwr + k_offs, mask=k_valid, other=0.0).to(tl.float32)
            pes = tl.load(pes_ptr + idx, mask=k_valid, other=0.0).to(tl.float32)

            denom = tl.sum(vals, axis=0)
            inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            norm_w = vals * inv_denom

            # Exact gradient of y_k = (p_k / sum(p)) * pes[idx_k]
            d_norm_w = tl.where(k_valid, gw * pes, 0.0)
            dot_w = tl.sum(d_norm_w * norm_w, axis=0)
            d_pk = tl.where(k_valid, (d_norm_w - dot_w) * inv_denom, 0.0)

            match = (e_offs[:, None] == idx.to(tl.int32)[None, :]) & k_valid[None, :]
            d_p += tl.sum(tl.where(match, d_pk[None, :], 0.0), axis=1)

            if COMPUTE_DPES:
                grad_pes = tl.where(k_valid, gw * norm_w, 0.0)
                dpes_acc += tl.sum(tl.where(match, grad_pes[None, :], 0.0), axis=1)

        probs = tl.load(probs_ptr + row * stride_pr + e_offs, mask=e_valid, other=0.0).to(tl.float32)
        s_dot = tl.sum(d_p * probs, axis=0)
        d_logits = probs * (d_p - s_dot)
        tl.store(d_logits_ptr + row * stride_dlr + e_offs, d_logits.to(dl_dtype), mask=e_valid)

        row += num_programs

    if COMPUTE_DPES:
        tl.store(partial_dpes_ptr + pid * NUM_EXPERTS + e_offs, dpes_acc, mask=e_valid)


class _Gemma4RouterNormScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor,
        scalar_root_size: float,
        eps: float,
    ) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"expected 2D [N, H] tensor, got shape {tuple(x.shape)}")
        num_rows, hidden = x.shape
        if hidden <= 0:
            raise ValueError(f"hidden size must be positive, got {hidden}")
        if scale.shape != (hidden,):
            raise ValueError(f"scale must have shape ({hidden},), got {tuple(scale.shape)}")
        x = x if x.stride(-1) == 1 else x.contiguous()
        scale = scale.contiguous()
        block_h = triton.next_power_of_2(hidden)

        out = torch.empty_like(x)
        rstd = torch.empty((num_rows,), device=x.device, dtype=torch.float32)
        if num_rows > 0:
            with _device_ctx(x.device):
                _router_norm_scale_fwd_kernel[(num_rows,)](
                    x,
                    scale,
                    out,
                    rstd,
                    x.stride(0),
                    out.stride(0),
                    scalar_root_size,
                    eps,
                    HIDDEN=hidden,
                    BLOCK_H=block_h,
                    num_warps=_norm_num_warps(block_h),
                )
        ctx.save_for_backward(x, scale, rstd)
        ctx.scalar_root_size = scalar_root_size
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, scale, rstd = ctx.saved_tensors
        num_rows, hidden = x.shape
        block_h = triton.next_power_of_2(hidden)

        dx = torch.empty_like(x)
        compute_dscale = bool(ctx.needs_input_grad[1])
        if num_rows == 0:
            dscale = torch.zeros_like(scale) if compute_dscale else None
            return dx if ctx.needs_input_grad[0] else None, dscale, None, None

        grad_out = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        num_programs = min(num_rows, _sm_count(x.device) * 2)
        partial_dscale = (
            torch.empty((num_programs, hidden), device=x.device, dtype=torch.float32)
            if compute_dscale
            else torch.empty((1,), device=x.device, dtype=torch.float32)
        )
        with _device_ctx(x.device):
            _router_norm_scale_bwd_kernel[(num_programs,)](
                grad_out,
                x,
                scale,
                rstd,
                dx,
                partial_dscale,
                grad_out.stride(0),
                x.stride(0),
                dx.stride(0),
                num_rows,
                num_programs,
                ctx.scalar_root_size,
                HIDDEN=hidden,
                BLOCK_H=block_h,
                COMPUTE_DSCALE=compute_dscale,
                num_warps=_norm_num_warps(block_h),
            )
        dscale = partial_dscale.sum(dim=0).to(scale.dtype) if compute_dscale else None
        return dx if ctx.needs_input_grad[0] else None, dscale, None, None


class _Gemma4RouterTopKScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        per_expert_scale: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if logits.ndim != 2:
            raise ValueError(f"expected 2D [N, E] router logits, got shape {tuple(logits.shape)}")
        num_rows, num_experts = logits.shape
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if per_expert_scale.shape != (num_experts,):
            raise ValueError(f"per_expert_scale must have shape ({num_experts},), got {tuple(per_expert_scale.shape)}")
        if not (1 <= top_k <= num_experts):
            raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")

        per_expert_scale = per_expert_scale.contiguous()
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_vals, topk_idx = torch.topk(probs, k=top_k, dim=-1)

        out_dtype = torch.promote_types(torch.float32, per_expert_scale.dtype)
        weights = torch.empty((num_rows, top_k), device=logits.device, dtype=out_dtype)
        block_k = triton.next_power_of_2(top_k)

        if num_rows > 0:
            with _device_ctx(logits.device):
                _router_renorm_scale_fwd_kernel[(triton.cdiv(num_rows, _RENORM_ROWS_PER_CTA),)](
                    topk_vals,
                    topk_idx,
                    per_expert_scale,
                    weights,
                    topk_vals.stride(0),
                    topk_idx.stride(0),
                    weights.stride(0),
                    num_rows,
                    ROWS=_RENORM_ROWS_PER_CTA,
                    TOP_K=top_k,
                    BLOCK_K=block_k,
                    num_warps=2,
                )

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(probs, topk_vals, topk_idx, per_expert_scale)
        ctx.logits_dtype = logits.dtype
        ctx.top_k = top_k
        ctx.mark_non_differentiable(topk_idx)
        return probs, weights, topk_idx

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_probs: torch.Tensor | None, grad_weights: torch.Tensor | None, _grad_idx):
        probs, topk_vals, topk_idx, per_expert_scale = ctx.saved_tensors
        num_rows, num_experts = probs.shape
        top_k = ctx.top_k

        has_d_probs = grad_probs is not None
        has_d_weights = grad_weights is not None
        compute_dpes = bool(ctx.needs_input_grad[1]) and has_d_weights

        if not (has_d_probs or has_d_weights):
            return None, None, None
        if num_rows == 0:
            d_logits = torch.empty((0, num_experts), device=probs.device, dtype=ctx.logits_dtype)
            d_pes = torch.zeros_like(per_expert_scale) if compute_dpes else None
            return d_logits if ctx.needs_input_grad[0] else None, d_pes, None

        grad_probs_t = (
            (grad_probs if grad_probs.stride(-1) == 1 else grad_probs.contiguous())
            if has_d_probs
            else torch.empty((1,), device=probs.device, dtype=torch.float32)
        )
        grad_weights_t = (
            (grad_weights if grad_weights.stride(-1) == 1 else grad_weights.contiguous())
            if has_d_weights
            else torch.empty((1,), device=probs.device, dtype=torch.float32)
        )

        d_logits = torch.empty((num_rows, num_experts), device=probs.device, dtype=ctx.logits_dtype)
        num_programs = min(num_rows, _sm_count(probs.device) * 8)
        partial_dpes = (
            torch.empty((num_programs, num_experts), device=probs.device, dtype=torch.float32)
            if compute_dpes
            else torch.empty((1,), device=probs.device, dtype=torch.float32)
        )
        block_e = triton.next_power_of_2(num_experts)
        block_k = triton.next_power_of_2(top_k)

        with _device_ctx(probs.device):
            _router_topk_scale_bwd_kernel[(num_programs,)](
                grad_weights_t,
                grad_probs_t,
                probs,
                topk_vals,
                topk_idx,
                per_expert_scale,
                d_logits,
                partial_dpes,
                grad_weights_t.stride(0) if has_d_weights else 0,
                grad_probs_t.stride(0) if has_d_probs else 0,
                probs.stride(0),
                topk_vals.stride(0),
                topk_idx.stride(0),
                d_logits.stride(0),
                num_rows,
                num_programs,
                NUM_EXPERTS=num_experts,
                BLOCK_E=block_e,
                TOP_K=top_k,
                BLOCK_K=block_k,
                HAS_D_PROBS=has_d_probs,
                HAS_D_WEIGHTS=has_d_weights,
                COMPUTE_DPES=compute_dpes,
                num_warps=1 if block_e <= 256 else 4,
            )
        d_pes = partial_dpes.sum(dim=0).to(per_expert_scale.dtype) if compute_dpes else None
        return d_logits if ctx.needs_input_grad[0] else None, d_pes, None


def gemma4_router_norm_scale(
    x: torch.Tensor,
    scale: torch.Tensor,
    scalar_root_size: float,
    eps: float,
) -> torch.Tensor:
    """Fused weightless RMSNorm + ``scale * scalar_root_size`` multiply for ``Gemma4TextRouter``."""
    return _Gemma4RouterNormScale.apply(x, scale, scalar_root_size, eps)


def gemma4_router_topk_scale(
    logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused fp32 softmax + top-k renorm + ``per_expert_scale`` multiply with atomic-free backward."""
    return _Gemma4RouterTopKScale.apply(logits, per_expert_scale, top_k)


def warm_gemma4_router_kernels(
    device: torch.device,
    dtype: torch.dtype,
    scale_dtype: torch.dtype,
    per_expert_scale_dtype: torch.dtype,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    eps: float,
    *,
    scale_requires_grad: bool = True,
    pes_requires_grad: bool = True,
) -> None:
    """Compile forward and backward Gemma-4 router kernels for one hidden/expert/top-k configuration."""
    x = torch.zeros(2, hidden_size, device=device, dtype=dtype, requires_grad=True)
    scale = torch.ones(hidden_size, device=device, dtype=scale_dtype, requires_grad=scale_requires_grad)
    y = gemma4_router_norm_scale(x, scale, hidden_size**-0.5, eps)
    targets = [x, *([scale] if scale_requires_grad else [])]
    torch.autograd.grad(y.sum(), targets)

    logits = torch.zeros(2, num_experts, device=device, dtype=dtype, requires_grad=True)
    pes = torch.ones(num_experts, device=device, dtype=per_expert_scale_dtype, requires_grad=pes_requires_grad)
    # Warm the common decoder-layer path (grad only on top_k_weights, not router_probabilities).
    _, weights, _ = gemma4_router_topk_scale(logits, pes, top_k)
    targets_r = [logits, *([pes] if pes_requires_grad else [])]
    torch.autograd.grad(weights.sum(), targets_r)
