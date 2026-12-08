"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, fused Triton kernels on CUDA
for short convolutions, L2-clipping norms, output gates, attention residuals, and fused softcap cross-entropy."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.autograd.function import once_differentiable
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.inkling2_conv import (
    fused_dynamic_short_conv,
    fused_short_conv,
    warm_dynamic_short_conv_kernels,
    warm_short_conv_kernels,
)
from halo.kernels.inkling2_lm_head import (
    FUSED_CE_DTYPES,
    fused_softcap_cross_entropy,
    install_aligned_lm_head_forward,
    is_plain_2d_weight,
    supports_fused_softcap_ce,
    warm_softcap_ce_kernels,
)
from halo.kernels.inkling2_norms import (
    device_placeholder,
    fused_head_l2_clip,
    fused_sigmoid_mul,
    fused_unweighted_rmsnorm,
    fused_weighted_rmsnorm,
    warm_head_l2_clip_kernels,
    warm_sigmoid_mul_kernels,
    warm_unweighted_rmsnorm_kernels,
    warm_weighted_rmsnorm_kernels,
)
from halo.kernels.inkling2_residuals import (
    fused_attention_residual,
    fused_dual_rmsnorm_cat,
    fused_message_mix,
    fused_message_mix_rmsnorm,
    warm_attention_residual_kernels,
    warm_message_gate_kernels,
    warm_message_mix_rmsnorm_kernels,
)
from halo.kernels.inkling2_router import (
    fused_frozen_sigmoid_router,
    get_cached_router_weight_fp32,
    uses_fused_inkling2_router,
    warm_inkling2_router_kernels,
)
from halo.kernels.lowp.frozen_fp8_moe import (
    frozen_fp8_softcapped_moe,
    uses_frozen_fp8_moe,
    warm_frozen_fp8_moe_layer,
)
from halo.kernels.relative_attention import SUPPORTED_DTYPES, relative_sink_attention_from_rel_states
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    _row_mask,
    inkling2_relative_flex_attention,
)
from halo.models.families.inkling2_checkpointing import (
    fallback_per_pass_checkpointing_on_oom,
    is_current_pass_uncheckpointed,
    patch_inkling2_per_pass_checkpointing,
    prepare_per_pass_checkpointing,
    uses_inkling2_recompute_bias,
)
from halo.models.families.inkling2_graph import run_graphed_backbone
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import liger_flag_applied
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import cached_positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)
_WARMUP_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"


def _both(name: str) -> tuple[type[nn.Module], type[nn.Module]]:
    return (getattr(inkling2_modeling, f"Inkling2{name}"), getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"))


_BLOCK_RESIDUAL_CLASSES = _both("BlockAttentionResidual")
_MESSAGE_RESIDUAL_CLASSES = (inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,)
_MESSAGE_GATE_CLASSES = (inkling2_loop_modeling.Inkling2LoopMessageGate,)
_SHORT_CONV_CLASSES = _both("ShortConvolution")
_DYN_SHORT_CONV_CLASSES = _both("DynamicShortConvolution")
_L2_CLIP_CLASSES = _both("L2Clip")
_SCALED_L2_CLIP_CLASSES = _both("ScaledL2Clip")
_LOG_SCALED_L2_CLIP_CLASSES = _both("LogScaledL2Clip")
_UNWEIGHTED_RMSNORM_CLASSES = _both("UnweightedRMSNorm")
_RMSNORM_CLASSES = _both("RMSNorm")
_GATED_OUT_PROJ_CLASSES = _both("GatedOutputProjection")
_SOFTCAP_CLASSES = _both("Softcap")
_CAUSAL_LM_CLASSES = (*_both("ForCausalLM"), *_both("ForConditionalGeneration"))

# Above 8192 tokens, individual attention GEMMs already saturate SM103 tensor cores while slicing/concatenating
# packed outputs adds HBM traffic; below 8192 tokens, packing eliminates 5 GEMM launches per layer (up to 3.96x at 1k).
_MAX_PACKED_ATTN_TOKENS = 8192
_PACKED_DENSE_ENV = "HALO_INKLING2_PACKED_DENSE"
_FUSED_GLUE_ENV = "HALO_INKLING2_FUSED_GLUE"
_PACKED_ATTN_ATTR = "_halo_packed_attn_cache"
_PACKED_FG_MG_ATTR = "_halo_packed_fg_mg_cache"


@dataclasses.dataclass
class _Inkling2FusedCausalLMOutput(inkling2_modeling.Inkling2CausalLMOutputWithPast):
    token_accuracy: torch.Tensor | None = None


@dataclasses.dataclass
class _Inkling2LoopFusedCausalLMOutput(inkling2_loop_modeling.Inkling2LoopCausalLMOutputWithPast):
    token_accuracy: torch.Tensor | None = None


_FUSED_OUTPUT_CLASSES = {
    inkling2_modeling.Inkling2CausalLMOutputWithPast: _Inkling2FusedCausalLMOutput,
    inkling2_loop_modeling.Inkling2LoopCausalLMOutputWithPast: _Inkling2LoopFusedCausalLMOutput,
}


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _is_fused_cuda(*tensors: torch.Tensor) -> bool:
    for tensor in tensors:  # noqa: SIM110 — early-return loop avoids generator allocation on hot path
        if not tensor.is_cuda or tensor.dtype is torch.float64:
            return False
    return True


def _is_unweighted_norm(norm: nn.Module) -> bool:
    return not norm._parameters and not norm._modules and hasattr(norm, "eps") and not hasattr(norm, "weight")


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as a fused RMSNorm + attention kernel on CUDA and two
    matmuls with softmax on CPU."""
    query = self.query
    if _is_fused_cuda(partial_block_states, block_states, query) and _is_unweighted_norm(self.norm):
        hidden_size = partial_block_states.shape[-1]
        queries = query.view(-1, hidden_size)
        return fused_attention_residual(
            block_states, partial_block_states, queries, self.norm.eps, query_first=True
        ).unbind(0)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _has_any_hook(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_rmsnorm(norm: nn.Module) -> bool:
    if not isinstance(norm, _RMSNORM_CLASSES) or _has_any_hook(norm):
        return False
    w = getattr(norm, "weight", None)
    if w is None or not w.is_cuda or w.ndim != 1 or w.dtype is torch.float64:
        return False
    raw = w.data if type(w) is nn.Parameter else w
    return type(raw) is torch.Tensor


def _is_plain_short_conv(conv: nn.Module) -> bool:
    if not isinstance(conv, _SHORT_CONV_CLASSES) or _has_any_hook(conv):
        return False
    c1d = getattr(conv, "conv1d", None)
    if c1d is None or c1d.bias is not None or _has_any_hook(c1d):
        return False
    w = c1d.weight
    if not w.is_cuda or w.dtype is torch.float64:
        return False
    raw = w.data if type(w) is nn.Parameter else w
    return type(raw) is torch.Tensor


# Spec tuple for a frozen base linear and its optional single LoRA adapter (w_base, w_a, w_b, scale).
_FrozenLinearSpec = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float]


def _extract_frozen_linear_spec(mod: nn.Module, dtype: torch.dtype) -> _FrozenLinearSpec | None:
    """Return ``(w_base, w_a, w_b, scale)`` for a plain frozen ``nn.Linear`` or single-adapter vanilla PEFT LoRA
    linear with dropout=0 and frozen base at ``dtype``; None whenever any hook, bias, trainable base, or non-vanilla
    adapter requires eager dispatch."""
    if _has_any_hook(mod):
        return None
    if type(mod) is nn.Linear:
        w = mod.weight
        if mod.bias is not None or w.requires_grad or not w.is_cuda or not is_plain_2d_weight(w, dtypes=(dtype,)):
            return None
        return (w, None, None, 0.0)
    base = getattr(mod, "base_layer", None)
    lora_a_dict = getattr(mod, "lora_A", None)
    lora_b_dict = getattr(mod, "lora_B", None)
    if base is None or lora_a_dict is None or lora_b_dict is None:
        return None
    if getattr(mod, "disable_adapters", False) or getattr(mod, "merged", False):
        return None
    if getattr(mod, "lora_variant", None):
        return None
    active = getattr(mod, "active_adapters", ())
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in lora_a_dict or adapter not in lora_b_dict:
        return None
    if type(base) is not nn.Linear or _has_any_hook(base) or base.bias is not None:
        return None
    w_base = base.weight
    if w_base.requires_grad or not w_base.is_cuda or not is_plain_2d_weight(w_base, dtypes=(dtype,)):
        return None
    la = lora_a_dict[adapter]
    lb = lora_b_dict[adapter]
    drop = mod.lora_dropout[adapter]
    if (
        type(la) is not nn.Linear
        or type(lb) is not nn.Linear
        or la.bias is not None
        or lb.bias is not None
        or _has_any_hook(la)
        or _has_any_hook(lb)
    ):
        return None
    if not (isinstance(drop, nn.Identity) or (isinstance(drop, nn.Dropout) and drop.p == 0.0)):
        return None
    w_a, w_b = la.weight, lb.weight
    lora_dtypes = (dtype, torch.float32)
    if (
        not w_a.is_cuda
        or not w_b.is_cuda
        or not is_plain_2d_weight(w_a, dtypes=lora_dtypes)
        or not is_plain_2d_weight(w_b, dtypes=lora_dtypes)
    ):
        return None
    return (w_base, w_a, w_b, float(mod.scaling[adapter]))


def _get_cached_packed_weight(
    owner: nn.Module, attr: str, cache_key: str, weights: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Lazily concatenate frozen base weights on ``owner`` keyed on ``(data_ptr, _version)``."""
    if not torch.is_inference_mode_enabled() and not any(w.is_inference() for w in weights):
        ver_key = tuple((w.data_ptr(), w._version) for w in weights)
        store = getattr(owner, attr, None)
        if store is None:
            store = {}
            setattr(owner, attr, store)
        cached = store.get(cache_key)
        if cached is not None and cached[0] == ver_key and not cached[1].is_inference():
            return cached[1]
        packed = torch.cat(weights, dim=0).contiguous()
        store[cache_key] = (ver_key, packed)
        return packed
    return torch.cat(weights, dim=0).contiguous()


class _FusedFrozenLinearLoRA(torch.autograd.Function):
    """Frozen base linear + single vanilla LoRA via in-place ``addmm_``, eliminating LoRA ``mul``/``add`` kernels."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_base: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor, scale: float):
        lead = x.shape[:-1]
        k = x.shape[-1]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        dt = x2d.dtype
        wa_c = w_a if w_a.dtype is dt else w_a.to(dt)
        wb_c = w_b if w_b.dtype is dt else w_b.to(dt)
        h = torch.mm(x2d, wa_c.t())
        out = torch.mm(x2d, w_base.t())
        out.addmm_(h, wb_c.t(), alpha=scale)
        ctx.save_for_backward(x2d, h, w_base, wa_c, wb_c)
        ctx.lead = lead
        ctx.scale = scale
        ctx.lora_dtypes = (w_a.dtype, w_b.dtype)
        return out.view(*lead, w_base.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, h, w_base, wa_c, wb_c = ctx.saved_tensors
        scale = ctx.scale
        wa_dt, wb_dt = ctx.lora_dtypes
        n = w_base.shape[0]
        g2d = grad_out.reshape(-1, n)
        if not g2d.is_contiguous():
            g2d = g2d.contiguous()
        need_x, _, need_a, need_b, _ = ctx.needs_input_grad
        z = device_placeholder(g2d.device, g2d.dtype)
        dx = dh = da = db = None
        if need_b:
            db = torch.addmm(z, g2d.t(), h, beta=0.0, alpha=scale)
            if db.dtype is not wb_dt:
                db = db.to(wb_dt)
        if need_a or need_x:
            dh = torch.addmm(z, g2d, wb_c, beta=0.0, alpha=scale)
        if need_a:
            da = torch.mm(dh.t(), x2d)
            if da.dtype is not wa_dt:
                da = da.to(wa_dt)
        if need_x:
            dx = torch.mm(g2d, w_base)
            dx.addmm_(dh, wa_c)
            dx = dx.view(*ctx.lead, w_base.shape[1])
        return dx, None, da, db, None


class _FusedPackedFrozenLinear(torch.autograd.Function):
    """Packed frozen base GEMM + packed LoRA-A GEMM + in-place sliced LoRA-B ``addmm_``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base_cat: torch.Tensor,
        lora_slices: tuple[tuple[int, int, float], ...],
        *lora_params: torch.Tensor,
    ):
        lead = x.shape[:-1]
        k = x.shape[-1]
        x2d = x.reshape(-1, k)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        dt = x2d.dtype
        out = torch.mm(x2d, w_base_cat.t())
        n_lora = len(lora_slices)
        if n_lora > 0:
            w_as = lora_params[0::2]
            w_bs = lora_params[1::2]
            ranks = tuple(w_a.shape[0] for w_a in w_as)
            w_a_cat = torch.cat([w_a if w_a.dtype is dt else w_a.to(dt) for w_a in w_as], dim=0)
            w_bs_c = tuple(w_b if w_b.dtype is dt else w_b.to(dt) for w_b in w_bs)
            h_cat = torch.mm(x2d, w_a_cat.t())
            r_cursor = 0
            for (s0, s1, scale), r, w_b in zip(lora_slices, ranks, w_bs_c, strict=True):
                out[:, s0:s1].addmm_(h_cat[:, r_cursor : r_cursor + r], w_b.t(), alpha=scale)
                r_cursor += r
            ctx.save_for_backward(x2d, w_base_cat, w_a_cat, h_cat, *w_bs_c)
            ctx.ranks = ranks
            ctx.lora_dtypes = tuple((w_a.dtype, w_b.dtype) for w_a, w_b in zip(w_as, w_bs, strict=True))
        else:
            ctx.save_for_backward(w_base_cat)
            ctx.ranks = ()
            ctx.lora_dtypes = ()
        ctx.lead = lead
        ctx.lora_slices = lora_slices
        return out.view(*lead, w_base_cat.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        lora_slices = ctx.lora_slices
        n_lora = len(lora_slices)
        need_x = ctx.needs_input_grad[0]
        if n_lora == 0:
            (w_base_cat,) = ctx.saved_tensors
            if not need_x:
                return None, None, None
            g2d = grad_out.reshape(-1, w_base_cat.shape[0])
            if not g2d.is_contiguous():
                g2d = g2d.contiguous()
            dx = torch.mm(g2d, w_base_cat).view(*ctx.lead, w_base_cat.shape[1])
            return dx, None, None

        x2d, w_base_cat, w_a_cat, h_cat, *w_bs_c = ctx.saved_tensors
        g2d = grad_out.reshape(-1, w_base_cat.shape[0])
        if not g2d.is_contiguous():
            g2d = g2d.contiguous()
        z = device_placeholder(g2d.device, g2d.dtype)
        ranks = ctx.ranks
        lora_dtypes = ctx.lora_dtypes
        need_lora = ctx.needs_input_grad[3:]

        dh_list: list[torch.Tensor] = []
        db_list: list[torch.Tensor | None] = []
        need_any_dh = need_x or any(need_lora[0::2])
        r_cursor = 0
        for idx, ((s0, s1, scale), r, w_b) in enumerate(zip(lora_slices, ranks, w_bs_c, strict=True)):
            g_i = g2d[:, s0:s1]
            if need_lora[2 * idx + 1]:
                db_i = torch.addmm(z, g_i.t(), h_cat[:, r_cursor : r_cursor + r], beta=0.0, alpha=scale)
                wb_dt = lora_dtypes[idx][1]
                db_list.append(db_i if db_i.dtype is wb_dt else db_i.to(wb_dt))
            else:
                db_list.append(None)
            if need_any_dh:
                dh_list.append(torch.addmm(z, g_i, w_b, beta=0.0, alpha=scale))
            r_cursor += r

        da_list: list[torch.Tensor | None] = [None] * n_lora
        dx = None
        if need_any_dh:
            dh_cat = torch.cat(dh_list, dim=1) if n_lora > 1 else dh_list[0]
            if any(need_lora[0::2]):
                da_cat = torch.mm(dh_cat.t(), x2d)
                splits = da_cat.split(ranks, dim=0)
                for idx in range(n_lora):
                    if need_lora[2 * idx]:
                        wa_dt = lora_dtypes[idx][0]
                        da_i = splits[idx]
                        da_list[idx] = da_i if da_i.dtype is wa_dt else da_i.to(wa_dt)
            if need_x:
                dx = torch.mm(g2d, w_base_cat)
                dx.addmm_(dh_cat, w_a_cat)
                dx = dx.view(*ctx.lead, w_base_cat.shape[1])

        param_grads: list[torch.Tensor | None] = []
        for idx in range(n_lora):
            param_grads.append(da_list[idx])
            param_grads.append(db_list[idx])
        return dx, None, None, *param_grads


def _apply_frozen_linear_spec(x: torch.Tensor, spec: _FrozenLinearSpec) -> torch.Tensor:
    w_base, w_a, w_b, scale = spec
    if w_a is None:
        return F.linear(x, w_base)
    return _FusedFrozenLinearLoRA.apply(x, w_base, w_a, w_b, scale)


def _apply_packed_frozen_specs(
    x: torch.Tensor,
    w_base_cat: torch.Tensor,
    specs: tuple[_FrozenLinearSpec, ...],
) -> tuple[torch.Tensor, ...]:
    sizes = tuple(spec[0].shape[0] for spec in specs)
    lora_slices: list[tuple[int, int, float]] = []
    lora_params: list[torch.Tensor] = []
    cursor = 0
    for w_base, w_a, w_b, scale in specs:
        n = w_base.shape[0]
        if w_a is not None and w_b is not None:
            lora_slices.append((cursor, cursor + n, scale))
            lora_params.append(w_a)
            lora_params.append(w_b)
        cursor += n
    packed = _FusedPackedFrozenLinear.apply(x, w_base_cat, tuple(lora_slices), *lora_params)
    return packed.split(sizes, dim=-1)


def _message_gate_packed_logits(gate: nn.Module, gate_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fg = gate.forget_gate_proj
    mg = gate.message_gate_proj
    fg_dt = fg.weight.dtype
    mg_dt = mg.weight.dtype
    if (
        env_flag(_PACKED_DENSE_ENV, True)
        and fg_dt is mg_dt
        and fg_dt in (torch.bfloat16, torch.float16)
        and type(fg) is nn.Linear
        and type(mg) is nn.Linear
        and fg.bias is None
        and mg.bias is None
        and not fg.weight.requires_grad
        and not mg.weight.requires_grad
        and not _has_any_hook(fg)
        and not _has_any_hook(mg)
        and is_plain_2d_weight(fg.weight, dtypes=(fg_dt,))
        and is_plain_2d_weight(mg.weight, dtypes=(mg_dt,))
    ):
        w_fg_mg = _get_cached_packed_weight(gate, _PACKED_FG_MG_ATTR, "fg_mg", (fg.weight, mg.weight))
        gh_in = gate_hidden if gate_hidden.dtype is fg_dt else gate_hidden.to(fg_dt)
        packed = F.linear(gh_in, w_fg_mg)
        return packed.chunk(2, dim=-1)
    fl = fg(gate_hidden if gate_hidden.dtype is fg_dt else gate_hidden.to(fg_dt))
    ml = mg(gate_hidden if gate_hidden.dtype is mg_dt else gate_hidden.to(mg_dt))
    return fl, ml


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Keeps the three linear projections as module calls
    so FSDP2 and PEFT hooks stay intact, fusing the surrounding norms, concat, tanh and mix on CUDA."""
    if _is_fused_cuda(hidden_states, message) and _is_unweighted_norm(self.norm):
        gate_hidden = fused_dual_rmsnorm_cat(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden = self.down_proj(gate_hidden)
        forget_logit, message_logit = _message_gate_packed_logits(self, gate_hidden)
        return fused_message_mix(hidden_states, message, forget_logit, message_logit)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, fused on CUDA and as two matmuls on CPU."""
    query = self.query
    if _is_fused_cuda(partial_block_states, block_states, query) and _is_unweighted_norm(self.norm):
        return fused_attention_residual(block_states, partial_block_states, query[loop_layer_idx], self.norm.eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _get_flipped_rel_proj(rel_bias: nn.Module) -> torch.Tensor:
    proj = rel_bias.proj
    if not proj.requires_grad and not proj.is_inference() and not torch.is_inference_mode_enabled():
        key = (proj.data_ptr(), proj._version)
        cached = getattr(rel_bias, "_halo_proj_flipped", None)
        if cached is not None and cached[0] == key and not cached[1].is_inference():
            return cached[1]
        proj_flipped = proj.flip(-1)
        rel_bias._halo_proj_flipped = (key, proj_flipped)
        return proj_flipped
    return proj.flip(-1)


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the key-aligned ``[batch, heads, q_len, rel_extent]`` logits in place of the
    dense ``[batch, heads, q_len, kv_len]`` bias the eager path adds: entry ``u`` biases the key ``rel_extent - 1 - u``
    back, so along a row of a kernel tile the logits ascend with the keys and the kernel's loads coalesce."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent], distance descending
        return (relative_states @ _get_flipped_rel_proj(self)).transpose(1, 2)

    return forward


def _run_fused_attention(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Packed BF16 frozen attention input projections + fused LoRA ``addmm_`` when all linears are plain frozen /
    vanilla-LoRA modules on CUDA; returns None to fall back to upstream."""
    if not env_flag(_PACKED_DENSE_ENV, True):
        return None
    if kwargs.get("seq_idx") is not None:
        return None
    if attn.config._attn_implementation != INKLING2_RELATIVE_FLEX:
        return None
    rel_bias = attn.relative_position_bias
    if not getattr(rel_bias, "emits_compact_logits", False):
        return None
    q_len, kv_len = relative_distance.shape[-2:]
    if q_len != kv_len:
        return None
    dtype = hidden_states.dtype
    if dtype not in (torch.bfloat16, torch.float16):
        return None
    if not _is_fused_cuda(hidden_states, key_hidden_states, value_hidden_states):
        return None
    if key_hidden_states.dtype is not dtype or value_hidden_states.dtype is not dtype:
        return None
    q_proj, k_proj, v_proj, o_proj, sink_proj = attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, attn.sink_proj
    if any(_has_any_hook(m) for m in (q_proj, k_proj, v_proj, rel_bias, o_proj)):
        return None

    q_spec = _extract_frozen_linear_spec(q_proj.linear, dtype)
    k_spec = _extract_frozen_linear_spec(k_proj.linear, dtype)
    v_spec = _extract_frozen_linear_spec(v_proj.linear, dtype)
    rel_spec = _extract_frozen_linear_spec(rel_bias.linear, dtype)
    sink_spec = _extract_frozen_linear_spec(sink_proj, dtype)
    gate_spec = _extract_frozen_linear_spec(o_proj.gate_proj, dtype)
    o_spec = _extract_frozen_linear_spec(o_proj.linear, dtype)
    if None in (q_spec, k_spec, v_spec, rel_spec, sink_spec, gate_spec, o_spec):
        return None

    input_shape = hidden_states.shape[:-1]
    n_tokens = hidden_states.numel() // hidden_states.shape[-1]
    use_packed = n_tokens <= _MAX_PACKED_ATTN_TOKENS
    k_sconv, v_sconv = k_proj.sconv, v_proj.sconv
    k_is_dyn = isinstance(k_sconv, _DYN_SHORT_CONV_CLASSES)
    v_is_dyn = isinstance(v_sconv, _DYN_SHORT_CONV_CLASSES)
    same_qkv = (
        key_hidden_states is hidden_states and value_hidden_states is hidden_states and not (k_is_dyn or v_is_dyn)
    )

    k_dyn_w: torch.Tensor | None = None
    v_dyn_w: torch.Tensor | None = None
    if use_packed and same_qkv:
        # Place [q, rel, sink, gate] first so non-same_qkv passes on SlidingLoop reuse [:qrsg_end] zero-copy.
        specs_6 = (q_spec, rel_spec, sink_spec, gate_spec, k_spec, v_spec)
        w_6 = _get_cached_packed_weight(attn, _PACKED_ATTN_ATTR, "qrsgkv", tuple(s[0] for s in specs_6))
        q_lin, rel_lin, sink_lin, gate_lin, k_lin, v_lin = _apply_packed_frozen_specs(hidden_states, w_6, specs_6)
    elif use_packed:
        specs_4 = (q_spec, rel_spec, sink_spec, gate_spec)
        if not (k_is_dyn or v_is_dyn):
            specs_6 = (q_spec, rel_spec, sink_spec, gate_spec, k_spec, v_spec)
            w_6 = _get_cached_packed_weight(attn, _PACKED_ATTN_ATTR, "qrsgkv", tuple(s[0] for s in specs_6))
            qrsg_rows = sum(s[0].shape[0] for s in specs_4)
            w_4 = w_6[:qrsg_rows]
        else:
            w_4 = _get_cached_packed_weight(attn, _PACKED_ATTN_ATTR, "qrsg", tuple(s[0] for s in specs_4))
        q_lin, rel_lin, sink_lin, gate_lin = _apply_packed_frozen_specs(hidden_states, w_4, specs_4)

        k_wp_spec = (
            _extract_frozen_linear_spec(k_sconv.weight_proj, dtype)
            if k_is_dyn
            and not _has_any_hook(k_sconv)
            and k_proj.head_dim <= 256
            and _is_fused_cuda(k_sconv.static_weight)
            else None
        )
        if k_wp_spec is not None:
            w_k2 = _get_cached_packed_weight(attn, _PACKED_ATTN_ATTR, "k_dyn", (k_spec[0], k_wp_spec[0]))
            k_lin, k_dyn_w = _apply_packed_frozen_specs(key_hidden_states, w_k2, (k_spec, k_wp_spec))
        else:
            k_lin = _apply_frozen_linear_spec(key_hidden_states, k_spec)

        v_wp_spec = (
            _extract_frozen_linear_spec(v_sconv.weight_proj, dtype)
            if v_is_dyn
            and not _has_any_hook(v_sconv)
            and v_proj.head_dim <= 256
            and _is_fused_cuda(v_sconv.static_weight)
            else None
        )
        if v_wp_spec is not None:
            w_v2 = _get_cached_packed_weight(attn, _PACKED_ATTN_ATTR, "v_dyn", (v_spec[0], v_wp_spec[0]))
            v_lin, v_dyn_w = _apply_packed_frozen_specs(value_hidden_states, w_v2, (v_spec, v_wp_spec))
        else:
            v_lin = _apply_frozen_linear_spec(value_hidden_states, v_spec)
    else:
        q_lin = _apply_frozen_linear_spec(hidden_states, q_spec)
        rel_lin = _apply_frozen_linear_spec(hidden_states, rel_spec)
        sink_lin = _apply_frozen_linear_spec(hidden_states, sink_spec)
        gate_lin = _apply_frozen_linear_spec(hidden_states, gate_spec)
        k_lin = _apply_frozen_linear_spec(key_hidden_states, k_spec)
        v_lin = _apply_frozen_linear_spec(value_hidden_states, v_spec)

    position_ids = kwargs.get("position_ids")
    q_bshd = q_proj.norm(q_lin.reshape(*input_shape, -1, q_proj.head_dim), position_ids)

    if k_dyn_w is not None:
        kk = k_sconv.conv_kernel_size
        k_conv = fused_dynamic_short_conv(
            k_lin,
            k_sconv.static_weight,
            k_dyn_w.reshape(*input_shape, k_sconv.num_heads, kk),
            conv_mask,
            _conv_doc_positions(k_sconv, k_lin),
            1.0 / math.sqrt(2 * kk + 1),
        )
    else:
        k_conv = k_sconv(
            k_lin, key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
    k_bshd = k_proj.norm(k_conv.reshape(*input_shape, -1, k_proj.head_dim))

    if v_dyn_w is not None:
        vk = v_sconv.conv_kernel_size
        v_conv = fused_dynamic_short_conv(
            v_lin,
            v_sconv.static_weight,
            v_dyn_w.reshape(*input_shape, v_sconv.num_heads, vk),
            conv_mask,
            _conv_doc_positions(v_sconv, v_lin),
            1.0 / math.sqrt(2 * vk + 1),
        )
    else:
        v_conv = v_sconv(
            v_lin, value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
    v_bshd = v_proj.norm(v_conv.reshape(*input_shape, -1, v_proj.head_dim))

    rel_states = rel_bias.norm(rel_lin.reshape(*input_shape, rel_bias.num_heads, -1), position_ids)
    rel_proj = _get_flipped_rel_proj(rel_bias)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, inkling2_modeling.eager_attention_forward
    )
    dropout_p = 0.0 if not attn.training else attn.attention_dropout
    if (
        is_current_pass_uncheckpointed()
        and uses_inkling2_recompute_bias()
        and attention_interface is inkling2_relative_flex_attention
        and not _has_any_hook(attn)
        and dropout_p == 0.0
        and (attention_mask is None or attention_mask.dim() == 2)
        and q_bshd.dtype in SUPPORTED_DTYPES
        and q_bshd.dtype == k_bshd.dtype == v_bshd.dtype == rel_states.dtype == rel_proj.dtype == sink_lin.dtype
    ):
        batch, length = q_bshd.shape[0], q_bshd.shape[1]
        pos_ids = torch.arange(length, device=q_bshd.device).unsqueeze(0) if position_ids is None else position_ids
        row_mask = _row_mask(pos_ids, attention_mask, attn.sliding_window, batch)
        attn_output = relative_sink_attention_from_rel_states(
            q_bshd,
            k_bshd,
            v_bshd,
            rel_states,
            rel_proj,
            sink_lin,
            row_mask,
            attn.scaling,
            is_full=attn.sliding_window is None,
        )
        attn_weights = None
    else:
        query_states = q_bshd.transpose(1, 2)
        key_states = k_bshd.transpose(1, 2)
        value_states = v_bshd.transpose(1, 2)
        position_bias = (rel_states @ rel_proj).transpose(1, 2)
        sinks = sink_lin.transpose(1, 2).unsqueeze(-1)
        attn_output, attn_weights = attention_interface(
            attn,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=dropout_p,
            scaling=attn.scaling,
            sliding_window=attn.sliding_window,
            position_bias=position_bias,
            sinks=sinks,
            **kwargs,
        )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = _apply_frozen_linear_spec(fused_sigmoid_mul(attn_output, gate_lin), o_spec)
    return attn_output, attn_weights


def _sliding_attention_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states,
        attention_mask,
        relative_distance,
        conv_mask=None,
        cache=None,
        key_hidden_states=None,
        value_hidden_states=None,
        cache_offset=0,
        **kwargs,
    ):
        if cache is None:
            k_in = hidden_states if key_hidden_states is None else key_hidden_states
            v_in = hidden_states if value_hidden_states is None else value_hidden_states
            fused = _run_fused_attention(
                self, hidden_states, k_in, v_in, attention_mask, relative_distance, conv_mask, cache_offset, kwargs
            )
            if fused is not None:
                return fused
        return upstream(
            self,
            hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            key_hidden_states=key_hidden_states,
            value_hidden_states=value_hidden_states,
            cache_offset=cache_offset,
            **kwargs,
        )

    return forward


def _full_attention_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states,
        key_hidden_states,
        value_hidden_states,
        attention_mask,
        relative_distance,
        conv_mask=None,
        cache=None,
        cache_offset=0,
        **kwargs,
    ):
        if cache is None:
            fused = _run_fused_attention(
                self,
                hidden_states,
                key_hidden_states,
                value_hidden_states,
                attention_mask,
                relative_distance,
                conv_mask,
                cache_offset,
                kwargs,
            )
            if fused is not None:
                return fused
        return upstream(
            self,
            hidden_states,
            key_hidden_states,
            value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            cache_offset=cache_offset,
            **kwargs,
        )

    return forward


def _apply_fused_rmsnorm(norm: nn.Module, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if _is_plain_rmsnorm(norm) and _is_fused_cuda(x, norm.weight):
        return fused_weighted_rmsnorm(x, norm.weight, norm.variance_epsilon, out_dtype=out_dtype)
    return norm(x).to(out_dtype)


def _apply_fused_message_gate_norm(
    gate: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor, norm: nn.Module, out_dtype: torch.dtype
) -> torch.Tensor:
    if (
        _is_fused_cuda(hidden_states, message)
        and _is_unweighted_norm(gate.norm)
        and not _has_any_hook(gate)
        and _is_plain_rmsnorm(norm)
    ):
        gate_hidden = fused_dual_rmsnorm_cat(hidden_states, message, gate.norm.eps, gate.down_proj.weight.dtype)
        gate_hidden = gate.down_proj(gate_hidden)
        fl, ml = _message_gate_packed_logits(gate, gate_hidden)
        return fused_message_mix_rmsnorm(hidden_states, message, fl, ml, norm.weight, norm.variance_epsilon, out_dtype)
    return norm(gate(hidden_states, message)).to(out_dtype)


def _run_fused_post_conv(
    conv: nn.Module,
    hidden_states: torch.Tensor,
    conv_mask: torch.Tensor | None,
    *,
    residual_add: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    doc_pos = _conv_doc_positions(conv, hidden_states)
    return fused_short_conv(
        hidden_states,
        conv.conv1d.weight.squeeze(1),
        conv_mask,
        doc_pos,
        1.0 / math.sqrt(conv.conv_kernel_size + 1),
        residual_add=residual_add,
        out_dtype=out_dtype,
    )


def _can_fuse_decoder_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    cache,
    kwargs: dict,
) -> bool:
    if not env_flag(_FUSED_GLUE_ENV, True) or cache is not None or kwargs.get("seq_idx") is not None:
        return False
    if not _is_fused_cuda(hidden_states, block_states):
        return False
    return _is_plain_short_conv(layer.post_attention_convolution) and _is_plain_short_conv(layer.post_mlp_convolution)


def _run_fused_decoder_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    kwargs: dict,
    *,
    is_full: bool,
    is_loop: bool,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    block_residual = hidden_states
    mlp_message: torch.Tensor | None = None

    if is_full:
        if layer.attention_input is None:
            q_h = k_h = v_h = hidden_states
        else:
            q_h, k_h, v_h = layer.attention_input(block_states, hidden_states)
        if is_loop and messages is not None:
            q_msg, k_msg, v_msg, mlp_message = messages.unbind(-2)
            q_in = _apply_fused_message_gate_norm(layer.q_message_gate, q_h, q_msg, layer.q_input_layernorm, dtype)
            k_in = _apply_fused_message_gate_norm(layer.k_message_gate, k_h, k_msg, layer.k_input_layernorm, dtype)
            v_in = _apply_fused_message_gate_norm(layer.v_message_gate, v_h, v_msg, layer.v_input_layernorm, dtype)
        else:
            q_in = _apply_fused_rmsnorm(layer.q_input_layernorm, q_h, dtype)
            k_in = _apply_fused_rmsnorm(layer.k_input_layernorm, k_h, dtype)
            v_in = _apply_fused_rmsnorm(layer.v_input_layernorm, v_h, dtype)
        attn_kwargs = {"cache_offset": cache_offset} if is_loop else {}
        hidden_states, _ = layer.self_attn(
            hidden_states=q_in,
            key_hidden_states=k_in,
            value_hidden_states=v_in,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=None,
            **attn_kwargs,
            **kwargs,
        )
    else:
        if layer.attention_input is not None:
            hidden_states = layer.attention_input(block_states, hidden_states)[0]
        if is_loop:
            if messages is None:
                q_in = k_in = v_in = _apply_fused_rmsnorm(layer.input_layernorm, hidden_states, dtype)
            else:
                q_msg, k_msg, v_msg, mlp_message = messages.unbind(-2)
                q_in = _apply_fused_message_gate_norm(
                    layer.q_message_gate, hidden_states, q_msg, layer.input_layernorm, dtype
                )
                k_in = _apply_fused_message_gate_norm(
                    layer.k_message_gate, hidden_states, k_msg, layer.input_layernorm, dtype
                )
                v_in = _apply_fused_message_gate_norm(
                    layer.v_message_gate, hidden_states, v_msg, layer.input_layernorm, dtype
                )
            hidden_states, _ = layer.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=None,
                cache_offset=cache_offset,
                **kwargs,
            )
        else:
            attn_in = _apply_fused_rmsnorm(layer.input_layernorm, hidden_states, dtype)
            hidden_states, _ = layer.self_attn(
                hidden_states=attn_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=None,
                **kwargs,
            )

    if layer.is_block_boundary:
        residual = hidden_states = _run_fused_post_conv(
            layer.post_attention_convolution,
            hidden_states,
            conv_mask,
            residual_add=None,
            out_dtype=torch.float32,
        )
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = _run_fused_post_conv(
            layer.post_attention_convolution,
            hidden_states,
            conv_mask,
            residual_add=block_residual,
            out_dtype=torch.float32,
        )

    hidden_states = layer.mlp_input(block_states, hidden_states)[0]
    if is_loop and mlp_message is not None:
        mlp_in = _apply_fused_message_gate_norm(
            layer.mlp_message_gate, hidden_states, mlp_message, layer.post_attention_layernorm, dtype
        )
    else:
        mlp_in = _apply_fused_rmsnorm(layer.post_attention_layernorm, hidden_states, dtype)
    hidden_states = layer.mlp(mlp_in)
    return _run_fused_post_conv(
        layer.post_mlp_convolution,
        hidden_states,
        conv_mask,
        residual_add=residual,
        out_dtype=dtype,
    )


def _decoder_layer_forward(upstream, *, is_full: bool, is_loop: bool):
    """Sets compact relative-logit / document-position state and fuses decoder-layer norms, message gates, short convs,
    residual adds, and dtype casts on uncached CUDA runs."""
    if is_loop:

        @takes_legacy_cache_names
        @functools.wraps(upstream)
        def forward(
            self,
            hidden_states,
            block_states,
            messages=None,
            attention_mask=None,
            relative_distance=None,
            conv_mask=None,
            cache=None,
            cache_offset=0,
            **kwargs,
        ):
            attention = self.self_attn
            attention.relative_position_bias.emits_compact_logits = (
                attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
            )
            positions = kwargs.get("position_ids") if cache is None else None
            convolutions = (
                attention.k_proj.sconv,
                attention.v_proj.sconv,
                self.post_attention_convolution,
                self.post_mlp_convolution,
            )
            for convolution in convolutions:
                convolution.document_positions = positions
            try:
                if _can_fuse_decoder_layer(self, hidden_states, block_states, cache, kwargs):
                    return _run_fused_decoder_layer(
                        self,
                        hidden_states,
                        block_states,
                        messages,
                        attention_mask,
                        relative_distance,
                        conv_mask,
                        cache_offset,
                        kwargs,
                        is_full=is_full,
                        is_loop=True,
                    )
                return upstream(
                    self,
                    hidden_states,
                    block_states,
                    messages=messages,
                    attention_mask=attention_mask,
                    relative_distance=relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    cache_offset=cache_offset,
                    **kwargs,
                )
            finally:
                for convolution in convolutions:
                    convolution.document_positions = None

        return forward

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states,
        block_states,
        attention_mask=None,
        relative_distance=None,
        conv_mask=None,
        cache=None,
        **kwargs,
    ):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if cache is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            if _can_fuse_decoder_layer(self, hidden_states, block_states, cache, kwargs):
                return _run_fused_decoder_layer(
                    self,
                    hidden_states,
                    block_states,
                    None,
                    attention_mask,
                    relative_distance,
                    conv_mask,
                    0,
                    kwargs,
                    is_full=is_full,
                    is_loop=False,
                )
            return upstream(
                self,
                hidden_states,
                block_states,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                **kwargs,
            )
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _conv_doc_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Per-token document positions for fused CUDA convolutions without running ``crossing_taps`` ``nonzero`` syncs."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return None
    if not cached_positions_restart(positions):
        return None
    if positions.shape[0] != 1:
        raise ValueError(
            f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
            "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
        )
    if hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return positions[0]


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    if _conv_doc_positions(convolution, hidden_states) is None:
        return ()
    return crossing_taps(convolution.document_positions, convolution.conv_kernel_size)


def _short_convolution_forward(upstream):
    """Fused [B, T, C] causal short conv + residual + scale on CUDA when uncached (handling both single-doc and packed
    rows), falling back to the upstream/eager path on CPU, fp64, or KV-cache decode."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        weight = self.conv1d.weight
        if cache is None and kwargs.get("seq_idx") is None and _is_fused_cuda(hidden_states, weight):
            if self.conv1d.bias is not None:
                raise ValueError("fused_short_conv does not support conv1d bias")
            doc_pos = _conv_doc_positions(self, hidden_states)
            return fused_short_conv(
                hidden_states, weight.squeeze(1), conv_mask, doc_pos, 1.0 / math.sqrt(self.conv_kernel_size + 1)
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused [B, T, H*D] dynamic short conv + residual + scale on CUDA when uncached (no 5D unfold expansion), falling
    back to the upstream/eager path on CPU, fp64, or KV-cache decode."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        static_weight = self.static_weight
        head_dim = hidden_states.shape[-1] // self.num_heads
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and head_dim <= 256
            and _is_fused_cuda(hidden_states, dynamic_input, static_weight)
        ):
            doc_pos = _conv_doc_positions(self, hidden_states)
            batch_size, seq_len, _ = hidden_states.shape
            k = self.conv_kernel_size
            dynamic_weights = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, k)
            return fused_dynamic_short_conv(
                hidden_states, static_weight, dynamic_weights, conv_mask, doc_pos, 1.0 / math.sqrt(2 * k + 1)
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _is_fused_cuda(hidden_states) and hidden_states.shape[-1] <= 256:
            return fused_head_l2_clip(hidden_states, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        scale = self.scale
        if _is_fused_cuda(hidden_states, scale) and hidden_states.ndim == 4 and hidden_states.shape[-1] <= 256:
            return fused_head_l2_clip(hidden_states, self.threshold, scale=scale)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        scale = self.scale
        if (
            _is_fused_cuda(hidden_states, scale, position_ids)
            and hidden_states.ndim == 4
            and hidden_states.shape[-1] <= 256
        ):
            return fused_head_l2_clip(
                hidden_states,
                self.l2_clip.threshold,
                scale=scale,
                position_ids=position_ids,
                log_alpha=self.log_scale.log_scaling_alpha,
                log_n_floor=self.log_scale.log_scaling_n_floor,
            )
        return upstream(self, hidden_states, position_ids)

    return forward


def _unweighted_rmsnorm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _is_fused_cuda(hidden_states) and hidden_states.shape[-1] <= 256:
            return fused_unweighted_rmsnorm(hidden_states, self.eps)
        return upstream(self, hidden_states)

    return forward


def _rmsnorm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _is_fused_cuda(hidden_states, self.weight) and type(self.weight.data) is torch.Tensor:
            return fused_weighted_rmsnorm(hidden_states, self.weight, self.variance_epsilon)
        return upstream(self, hidden_states)

    return forward


def _gated_output_projection_forward(upstream):
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if _is_fused_cuda(attn_output, hidden_states):
            gate_logit = self.gate_proj(hidden_states)
            gated = fused_sigmoid_mul(attn_output, gate_logit)
            if env_flag(_PACKED_DENSE_ENV, True) and gated.dtype in (torch.bfloat16, torch.float16):
                spec = _extract_frozen_linear_spec(self.linear, gated.dtype)
                if spec is not None:
                    return _apply_frozen_linear_spec(gated, spec)
            return self.linear(gated)
        return upstream(self, attn_output, hidden_states)

    return forward


_FUSED_CE_PRECHECK_EXTRA_KWARGS = frozenset({"return_token_accuracy", "use_token_scaling"})
_LOSS_ONLY_KWARGS = frozenset({"num_items_in_batch", "ignore_index", "label_smoothing"})


def _uses_fused_softcap_ce(
    module: nn.Module, skip_logits: bool | None, *, has_labels: bool, has_shift_labels: bool
) -> bool:
    if skip_logits is True:
        return has_labels or has_shift_labels
    if skip_logits is False or not has_labels:
        return False
    return bool(module.training and liger_flag_applied(getattr(module, "config", None), "cross_entropy"))


def _is_fused_ce_cuda_ready(weight: torch.Tensor) -> bool:
    return weight.is_cuda and is_plain_2d_weight(weight, dtypes=FUSED_CE_DTYPES)


def _find_plain_ce_head(module: nn.Module) -> tuple[nn.Linear, float | None] | None:
    head, softcap = module.get_output_embeddings(), getattr(module, "logit_softcap", None)
    if type(head) is not nn.Linear or head.bias is not None:
        return None
    if softcap is None:
        return head, None
    if not isinstance(softcap, _SOFTCAP_CLASSES):
        return None
    return head, float(softcap.softcap) if softcap.softcap is not None and softcap.softcap > 0.0 else None


def _find_fused_ce_head(
    module: nn.Module, *, use_cache, cache, logits_to_keep, kwargs: dict
) -> tuple[nn.Linear, float | None] | None:
    if (
        use_cache
        or cache is not None
        or kwargs.get("past_key_values") is not None
        or not (isinstance(logits_to_keep, int) and logits_to_keep == 0)
        or kwargs.get("label_smoothing", 0.0) != 0.0
        or kwargs.get("return_dict") is False
        or getattr(module, "loss_function", None) is not ForCausalLMLoss
    ):
        return None
    found = _find_plain_ce_head(module)
    if found is None or not _is_fused_ce_cuda_ready(found[0].weight):
        return None
    return found


def _prepare_fused_ce_call(
    module: nn.Module, *, skip_logits: bool | None, labels, use_cache, cache, logits_to_keep, kwargs: dict
) -> tuple[nn.Linear, float | None, torch.Tensor | None, dict, dict] | None:
    shift_labels = kwargs.get("shift_labels")
    has_labels = labels is not None
    has_shift_labels = shift_labels is not None
    if skip_logits is True and not (has_labels or has_shift_labels):
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if not _uses_fused_softcap_ce(module, skip_logits, has_labels=has_labels, has_shift_labels=has_shift_labels):
        return None
    if kwargs.get("use_token_scaling", False):
        raise ValueError(
            f"Inkling 2 fused softcap cross-entropy on {type(module).__name__} does not support "
            "use_token_scaling (loss_type='dft'); pass skip_logits=False or use loss_type='nll'."
        )
    found = _find_fused_ce_head(module, use_cache=use_cache, cache=cache, logits_to_keep=logits_to_keep, kwargs=kwargs)
    if found is None:
        return None
    head, softcap = found
    loss_kwargs = {k: kwargs[k] for k in _LOSS_ONLY_KWARGS if k in kwargs}
    backbone_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in _FUSED_CE_PRECHECK_EXTRA_KWARGS and k not in _LOSS_ONLY_KWARGS and k != "shift_labels"
    }
    return head, softcap, shift_labels, loss_kwargs, backbone_kwargs


def _finish_head_after_backbone(
    module: nn.Module,
    outputs,
    head: nn.Linear,
    softcap: float | None,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    loss_kwargs: dict,
    output_cls,
    *,
    is_conditional: bool,
):
    hidden_states = outputs.last_hidden_state
    target = shift_labels if shift_labels is not None else labels
    if (
        supports_fused_softcap_ce(hidden_states, head.weight)
        and target is not None
        and hidden_states.shape[:-1] == target.shape
    ):
        h_in = hidden_states.to(head.weight.dtype) if hidden_states.dtype != head.weight.dtype else hidden_states
        loss, token_accuracy = fused_softcap_cross_entropy(
            h_in,
            head.weight,
            labels=labels,
            shift_labels=shift_labels,
            softcap=softcap,
            ignore_index=loss_kwargs.get("ignore_index", -100),
            num_items_in_batch=loss_kwargs.get("num_items_in_batch"),
        )
        logits = None
    else:
        install_aligned_lm_head_forward(head)
        logits = head(hidden_states).float()
        softcap_mod = getattr(module, "logit_softcap", None)
        if softcap_mod is not None:
            logits = softcap_mod(logits)
        loss = module.loss_function(
            logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **loss_kwargs
        )
        token_accuracy = None

    fields = {"loss": loss, "logits": logits, "cache": outputs.cache, "hidden_states": outputs.hidden_states}
    fields.update(attentions=outputs.attentions, router_logits=outputs.router_logits)
    if is_conditional:
        fields.update(image_outputs=outputs.image_outputs, video_outputs=outputs.video_outputs)
    if token_accuracy is None:
        return output_cls(**fields)
    return _FUSED_OUTPUT_CLASSES[output_cls](**fields, token_accuracy=token_accuracy)


def _causal_lm_forward(upstream, *, output_cls, is_conditional: bool):
    """Run compacted, 16-aligned fused softcap cross-entropy on labelled CUDA training/skip-logits steps; otherwise arm
    the 16-aligned split GEMM forward on ``lm_head`` and delegate to upstream."""
    signature = inspect.signature(upstream)

    def forward(self, *args, skip_logits: bool | None = None, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        named = dict(bound.arguments)
        del named["self"]
        kwargs = named.pop("kwargs")
        labels = named["labels"]
        prepared = _prepare_fused_ce_call(
            self,
            skip_logits=skip_logits,
            labels=labels,
            use_cache=named["use_cache"],
            cache=named["cache"],
            logits_to_keep=named["logits_to_keep"],
            kwargs=kwargs,
        )
        if prepared is None:
            install_aligned_lm_head_forward(self.get_output_embeddings())
            for key in _FUSED_CE_PRECHECK_EXTRA_KWARGS:
                kwargs.pop(key, None)
            return upstream(self, **named, **kwargs)
        head, softcap, shift_labels, loss_kwargs, backbone_kwargs = prepared
        del named["labels"], named["logits_to_keep"]
        prepare_per_pass_checkpointing(
            self.model,
            named.get("input_ids"),
            named.get("inputs_embeds"),
            named.get("cache"),
            named.get("use_cache"),
        )
        outputs = run_graphed_backbone(self.model, named, backbone_kwargs)
        if outputs is not None:
            return _finish_head_after_backbone(
                self,
                outputs,
                head,
                softcap,
                labels,
                shift_labels,
                loss_kwargs,
                output_cls,
                is_conditional=is_conditional,
            )
        try:
            outputs = self.model(**named, **backbone_kwargs)
            return _finish_head_after_backbone(
                self,
                outputs,
                head,
                softcap,
                labels,
                shift_labels,
                loss_kwargs,
                output_cls,
                is_conditional=is_conditional,
            )
        except torch.OutOfMemoryError:
            if not fallback_per_pass_checkpointing_on_oom(
                self.model, named.get("input_ids"), named.get("inputs_embeds")
            ):
                raise
            outputs = self.model(**named, **backbone_kwargs)
            return _finish_head_after_backbone(
                self,
                outputs,
                head,
                softcap,
                labels,
                shift_labels,
                loss_kwargs,
                output_cls,
                is_conditional=is_conditional,
            )

    *parameters, var_kwargs = signature.parameters.values()
    skip = inspect.Parameter("skip_logits", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=bool | None)
    forward.__signature__ = signature.replace(parameters=[*parameters, skip, var_kwargs])
    forward.__name__ = upstream.__name__
    forward.__qualname__ = upstream.__qualname__
    forward.__doc__ = upstream.__doc__
    forward._halo_inkling2_causal_lm = True
    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
# Per class: the parameters upstream's forward takes, and the forward that replaces it.
_REPLACED_FORWARDS = (
    ("TopKRouter", ("self", "hidden_states"), _router_forward),
    ("BlockAttentionResidual", ("self", "block_states", "partial_block_states"), _block_attention_residual_forward),
)
_LOOP_REPLACED_FORWARDS = (
    (
        "MessageAttentionResidual",
        ("self", "block_states", "partial_block_states", "loop_layer_idx"),
        _message_attention_residual_forward,
    ),
    ("MessageGate", ("self", "hidden_states", "message"), _message_gate_forward),
)
# Per class: the parameters upstream's forward takes, and the factory that wraps it.
_WRAPPED_FORWARDS = (
    (
        "RelativePositionBias",
        ("self", "hidden_states", "relative_distance", "position_ids"),
        _relative_position_bias_forward,
    ),
    (
        "SlidingAttention",
        (
            "self",
            "hidden_states",
            "attention_mask",
            "relative_distance",
            "conv_mask",
            "cache",
            "key_hidden_states",
            "value_hidden_states",
            "cache_offset",
            "kwargs",
        ),
        _sliding_attention_forward,
    ),
    (
        "FullAttention",
        (
            "self",
            "hidden_states",
            "key_hidden_states",
            "value_hidden_states",
            "attention_mask",
            "relative_distance",
            "conv_mask",
            "cache",
            "cache_offset",
            "kwargs",
        ),
        _full_attention_forward,
    ),
    ("ShortConvolution", _CONVOLUTION_PARAMETERS, _short_convolution_forward),
    ("DynamicShortConvolution", _CONVOLUTION_PARAMETERS, _dynamic_short_convolution_forward),
    ("L2Clip", ("self", "hidden_states"), _l2_clip_forward),
    ("ScaledL2Clip", ("self", "hidden_states", "position_ids"), _scaled_l2_clip_forward),
    ("LogScaledL2Clip", ("self", "hidden_states", "position_ids"), _log_scaled_l2_clip_forward),
    ("UnweightedRMSNorm", ("self", "hidden_states"), _unweighted_rmsnorm_forward),
    ("RMSNorm", ("self", "hidden_states"), _rmsnorm_forward),
    ("GatedOutputProjection", ("self", "attn_output", "hidden_states"), _gated_output_projection_forward),
)
_CAUSAL_LM_FORWARDS = (
    (
        "ForCausalLM",
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "kwargs",
        ),
        False,
    ),
    (
        "ForConditionalGeneration",
        (
            "self",
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "mm_encoder_outputs",
            "kwargs",
        ),
        True,
    ),
)


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...], replaced: tuple[tuple, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    if cls("TopKRouter").forward is _router_forward:
        return
    get_relative_distance = modeling.get_relative_distance
    verify_upstream_parameters(
        get_relative_distance, ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    for name, expected, forward in (*replaced, *_WRAPPED_FORWARDS):
        verify_upstream_parameters(cls(name).forward, expected, forward.__name__)
    # A test may restore the router alone, leaving the causal LMs patched: never wrap a wrapper.
    causal_lms = [row for row in _CAUSAL_LM_FORWARDS if not hasattr(cls(row[0]).forward, "_halo_inkling2_causal_lm")]
    for name, expected, _ in causal_lms:
        verify_upstream_parameters(cls(name).forward, expected, f"_causal_lm_forward({prefix}{name})")
    modeling.get_relative_distance = _relative_distance_forward(get_relative_distance)
    for name, _, forward in replaced:
        patch_layer_forward(cls(name), forward)
    for name, _, wrap in _WRAPPED_FORWARDS:
        patch_layer_forward(cls(name), wrap(cls(name).forward))
    for name in decoder_layers:
        patch_layer_forward(
            cls(name),
            _decoder_layer_forward(cls(name).forward, is_full="Full" in name, is_loop="Loop" in name),
        )
    output_cls = cls("CausalLMOutputWithPast")
    for name, _, is_conditional in causal_lms:
        lm_cls = cls(name)
        patch_layer_forward(
            lm_cls, _causal_lm_forward(lm_cls.forward, output_cls=output_cls, is_conditional=is_conditional)
        )


def _run_compute_dtypes(model: nn.Module) -> tuple[torch.dtype, ...]:
    """Compute dtypes to warm: the load dtype (``config.dtype`` / ``text_config.dtype``) plus the embedding's stored
    dtype, so fp32-master loads still warm the bf16 compute binaries at load."""
    cfg = getattr(model, "config", None)
    embeddings = (m.weight for m in model.modules() if isinstance(m, nn.Embedding) and m.weight.device.type != "meta")
    text_dtype = getattr(getattr(cfg, "text_config", None), "dtype", None)
    candidates = (getattr(cfg, "dtype", None), text_dtype, getattr(next(embeddings, None), "dtype", None))
    return tuple(dict.fromkeys(dt for dt in candidates if isinstance(dt, torch.dtype) and dt in _WARMUP_DTYPES))


def _warm_short_conv_with_residuals(
    device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, channels: int, kernel_size: int
) -> None:
    warm_short_conv_kernels(device, dtype, weight_dtype, channels, kernel_size, warm_residual_variants=True)


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Compile every Inkling 2 Triton kernel signature present on the model at its actual dimensions and compute dtypes
    so no rank compiles a binary mid-step. Rank-local."""
    if not torch.cuda.is_available():
        return
    default_device = torch.device("cuda", torch.cuda.current_device())
    compute_dtypes = _run_compute_dtypes(model)
    calls: set[tuple] = set()

    def dtypes_for(fallback: torch.dtype) -> tuple[torch.dtype, ...]:
        return compute_dtypes or ((fallback,) if fallback in _WARMUP_DTYPES else ())

    def with_stored(dt: torch.dtype, stored: torch.dtype) -> set[torch.dtype]:
        return {dt, stored} if stored in _WARMUP_DTYPES else {dt}

    def cuda_device_for(tensor: torch.Tensor | None) -> torch.device | None:
        if tensor is None or tensor.device.type == "meta":
            return None
        return tensor.device if tensor.device.type == "cuda" else default_device

    for module in model.modules():
        if isinstance(module, (*_BLOCK_RESIDUAL_CLASSES, *_MESSAGE_RESIDUAL_CLASSES)):
            query, is_message = module.query, isinstance(module, _MESSAGE_RESIDUAL_CLASSES)
            device, hidden, dts = cuda_device_for(query), query.shape[-1], dtypes_for(query.dtype)
            q_count = query.shape[-2] if is_message else query.numel() // hidden
            if device is not None:
                calls.update(
                    (
                        warm_attention_residual_kernels,
                        device,
                        blk_dt,
                        part_dt,
                        q_dt,
                        q_count,
                        hidden,
                        not is_message and q_count > 1,
                    )
                    for blk_dt in dts
                    for part_dt in dict.fromkeys((*dts, torch.float32))
                    for q_dt in with_stored(blk_dt, query.dtype)
                )
        elif isinstance(module, _MESSAGE_GATE_CLASSES):
            weights = (module.down_proj.weight, module.forget_gate_proj.weight, module.message_gate_proj.weight)
            device, hidden = cuda_device_for(weights[0]), module.down_proj.in_features // 2
            if device is not None:
                if all(w.dtype in _WARMUP_DTYPES for w in weights):
                    calls.add((warm_message_gate_kernels, device, *(w.dtype for w in weights), hidden))
                calls.update((warm_message_gate_kernels, device, dt, dt, dt, hidden) for dt in compute_dtypes)
                fg_dt, mg_dt = weights[1].dtype, weights[2].dtype
                dts = dtypes_for(weights[0].dtype)
                gate_dts = tuple(dict.fromkeys((*dts, fg_dt)))
                for dt in dts:
                    for norm_dt in dict.fromkeys((dt, torch.float32)):
                        for h_dt in dict.fromkeys((dt, torch.float32)):
                            for m_dt in dict.fromkeys((dt, torch.float32)):
                                calls.add(
                                    (
                                        warm_message_mix_rmsnorm_kernels,
                                        device,
                                        h_dt,
                                        m_dt,
                                        fg_dt,
                                        mg_dt,
                                        norm_dt,
                                        dt,
                                        hidden,
                                    )
                                )
                                for g_dt in gate_dts:
                                    calls.add(
                                        (
                                            warm_message_mix_rmsnorm_kernels,
                                            device,
                                            h_dt,
                                            m_dt,
                                            g_dt,
                                            g_dt,
                                            norm_dt,
                                            dt,
                                            hidden,
                                        )
                                    )
        elif isinstance(module, _RMSNORM_CLASSES):
            w = module.weight
            device = cuda_device_for(w)
            if device is not None:
                width = w.shape[0]
                for dt in dtypes_for(w.dtype):
                    for w_dt in with_stored(dt, w.dtype):
                        calls.add((warm_weighted_rmsnorm_kernels, device, dt, w_dt, dt, width))
                        calls.add((warm_weighted_rmsnorm_kernels, device, torch.float32, w_dt, dt, width))
                        calls.add((warm_weighted_rmsnorm_kernels, device, torch.float32, w_dt, torch.float32, width))
        elif isinstance(module, _SHORT_CONV_CLASSES):
            w = module.conv1d.weight
            device = cuda_device_for(w)
            if device is not None:
                calls.update(
                    (_warm_short_conv_with_residuals, device, dt, w_dt, w.shape[0], w.shape[-1])
                    for dt in dtypes_for(w.dtype)
                    for w_dt in with_stored(dt, w.dtype)
                )
        elif isinstance(module, _DYN_SHORT_CONV_CLASSES):
            sw, wp = module.static_weight, next(module.weight_proj.parameters(), None)
            device, head_dim = cuda_device_for(sw), sw.shape[1] // module.num_heads
            if device is not None and wp is not None:
                calls.update(
                    (warm_dynamic_short_conv_kernels, device, dt, sw_dt, dw_dt, head_dim, module.conv_kernel_size)
                    for dt in dtypes_for(sw.dtype)
                    for sw_dt in with_stored(dt, sw.dtype)
                    for dw_dt in with_stored(dt, wp.dtype)
                )
        elif isinstance(module, (*_SCALED_L2_CLIP_CLASSES, *_LOG_SCALED_L2_CLIP_CLASSES)):
            sc, has_log = module.scale, isinstance(module, _LOG_SCALED_L2_CLIP_CLASSES)
            device = cuda_device_for(sc)
            if device is not None:
                calls.update(
                    (warm_head_l2_clip_kernels, device, dt, sc_dt, sc.shape[-1], has_log)
                    for dt in dtypes_for(sc.dtype)
                    for sc_dt in with_stored(dt, sc.dtype)
                )
        elif isinstance(module, _GATED_OUT_PROJ_CLASSES):
            gp = next(module.gate_proj.parameters(), None)
            device = cuda_device_for(gp)
            if device is not None:
                calls.update(
                    (warm_sigmoid_mul_kernels, device, dt, g_dt, module.linear.in_features)
                    for dt in dtypes_for(gp.dtype)
                    for g_dt in with_stored(dt, gp.dtype)
                )
        elif isinstance(module, _CAUSAL_LM_CLASSES) and (found := _find_plain_ce_head(module)) is not None:
            w, has_softcap = found[0].weight, found[1] is not None
            device = cuda_device_for(w)
            if device is not None:
                calls.update(
                    (warm_softcap_ce_kernels, device, dt, *w.shape, has_softcap)
                    for dt in dtypes_for(w.dtype)
                    if dt in FUSED_CE_DTYPES
                )

        # Warm frozen Inkling 2 EP MoE router + DeepGEMM FP8 paths when already installed on CUDA.
        if hasattr(module, "gate_up_proj") and hasattr(module, "gate") and hasattr(module, "experts_per_rank"):
            w_gu = getattr(module, "gate_up_proj", None)
            device = cuda_device_for(w_gu)
            if device is not None and w_gu is not None and w_gu.is_cuda:
                hidden = w_gu.shape[1]
                for dt in dtypes_for(w_gu.dtype):
                    probe = torch.zeros((16, hidden), device=device, dtype=dt)
                    if uses_fused_inkling2_router(module, probe):
                        get_cached_router_weight_fp32(module, module.gate.weight)
                        target = module._native_balancing_target()
                        bias_dt = getattr(*target).dtype if target is not None else None
                        calls.add(
                            (
                                warm_inkling2_router_kernels,
                                device,
                                dt,
                                bias_dt,
                                hidden,
                                module.num_experts,
                                module.top_k,
                            )
                        )
                    if uses_frozen_fp8_moe(module, probe):
                        warm_frozen_fp8_moe_layer(module, device, dt, hidden, module.top_k)

        # The fused residuals and message gate bypass their own norms; only a projection's per-head norm runs.
        norm, head_dim = getattr(module, "norm", None), getattr(module, "head_dim", None)
        if isinstance(norm, (*_L2_CLIP_CLASSES, *_UNWEIGHTED_RMSNORM_CLASSES)) and isinstance(head_dim, int):
            param = next(module.parameters(), None)
            device = cuda_device_for(param)
            if device is not None:
                is_clip = isinstance(norm, _L2_CLIP_CLASSES)
                calls.update(
                    (warm_head_l2_clip_kernels, device, dt, None, head_dim, False)
                    if is_clip
                    else (warm_unweighted_rmsnorm_kernels, device, dt, head_dim)
                    for dt in dtypes_for(param.dtype)
                )

    if not calls:
        return
    for warm, *args in sorted(calls, key=lambda call: (call[0].__name__, str(call[1:]))):
        warm(*args)
    logger.info(f"Compiled Inkling 2 Triton kernels across {len(calls)} signature(s) (forward and backward)")


def _patch_ep_inkling2_moe_layer() -> None:
    """Attach fused frozen router and DeepGEMM FP8 frozen MoE hooks to ``EPInkling2MoELayer`` (and its loop subclass)."""
    from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer  # noqa: PLC0415

    if getattr(EPInkling2MoELayer, "_halo_inkling2_ep_patched", False):
        return

    base_route = EPInkling2MoELayer._route_hidden_states
    base_compute = EPInkling2MoELayer._compute_experts_grouped
    base_warm = EPInkling2MoELayer._warm_expert_kernels

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        if uses_fused_inkling2_router(self, flat):
            target = self._native_balancing_target()
            bias = getattr(*target) if target is not None else None
            w_fp32 = get_cached_router_weight_fp32(self, self.gate.weight)
            return fused_frozen_sigmoid_router(
                flat, w_fp32, bias, self.top_k, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
            )
        return base_route(self, flat, **kwargs)

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        if recv_counts is None and output_dtype is torch.bfloat16 and uses_frozen_fp8_moe(self, tokens):
            return frozen_fp8_softcapped_moe(self, tokens, experts, weights)
        return base_compute(self, tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        if not self._expert_kernels_warmed and device.type == "cuda":
            probe = torch.zeros((16, hidden), device=device, dtype=dtype)
            use_fp8 = uses_frozen_fp8_moe(self, probe)
            use_router = uses_fused_inkling2_router(self, probe)
            if use_fp8 or use_router:
                with (
                    torch.inference_mode(False),
                    torch.enable_grad(),
                    torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
                ):
                    if use_router:
                        get_cached_router_weight_fp32(self, self.gate.weight)
                        target = self._native_balancing_target()
                        bias_dt = getattr(*target).dtype if target is not None else None
                        warm_inkling2_router_kernels(device, dtype, bias_dt, hidden, self.num_experts, top_k)
                    if use_fp8:
                        self._expert_kernels_warmed = True
                        warm_frozen_fp8_moe_layer(self, device, dtype, hidden, top_k)
                        return
        base_warm(self, device, dtype, hidden, top_k)

    EPInkling2MoELayer._route_hidden_states = _route_hidden_states
    EPInkling2MoELayer._compute_experts_grouped = _compute_experts_grouped
    EPInkling2MoELayer._warm_expert_kernels = _warm_expert_kernels
    EPInkling2MoELayer._halo_inkling2_ep_patched = True


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"), _REPLACED_FORWARDS)
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
        (*_REPLACED_FORWARDS, *_LOOP_REPLACED_FORWARDS),
    )
    _patch_ep_inkling2_moe_layer()
    patch_inkling2_per_pass_checkpointing()
    register_kernel_warmup(warm_inkling2_kernels)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
