"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, fused Triton kernels on CUDA
for short convolutions, L2-clipping norms, output gates, attention residuals, and fused softcap cross-entropy."""

from __future__ import annotations

import dataclasses
import functools
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.loss.loss_utils import ForCausalLMLoss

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
    fused_head_l2_clip,
    fused_sigmoid_mul,
    fused_unweighted_rmsnorm,
    warm_head_l2_clip_kernels,
    warm_sigmoid_mul_kernels,
    warm_unweighted_rmsnorm_kernels,
)
from halo.kernels.inkling2_residuals import (
    fused_attention_residual,
    fused_dual_rmsnorm_cat,
    fused_message_mix,
    warm_attention_residual_kernels,
    warm_message_gate_kernels,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import liger_flag_applied
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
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

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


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
_GATED_OUT_PROJ_CLASSES = _both("GatedOutputProjection")
_SOFTCAP_CLASSES = _both("Softcap")
_CAUSAL_LM_CLASSES = (*_both("ForCausalLM"), *_both("ForConditionalGeneration"))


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


def _is_fused_cuda(a: torch.Tensor) -> bool:
    return a.is_cuda and a.dtype is not torch.float64


def _are_fused_cuda(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.is_cuda and b.is_cuda and a.dtype is not torch.float64 and b.dtype is not torch.float64


def _are_fused_cuda3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> bool:
    return (
        a.is_cuda
        and b.is_cuda
        and c.is_cuda
        and a.dtype is not torch.float64
        and b.dtype is not torch.float64
        and c.dtype is not torch.float64
    )


def _is_unweighted_norm(norm: nn.Module) -> bool:
    return not norm._parameters and not norm._modules and hasattr(norm, "eps") and not hasattr(norm, "weight")


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as a fused RMSNorm + attention kernel on CUDA and two
    matmuls with softmax on CPU."""
    query = self.query
    if _are_fused_cuda3(partial_block_states, block_states, query) and _is_unweighted_norm(self.norm):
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


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Keeps the three linear projections as module calls
    so FSDP2 and PEFT hooks stay intact, fusing the surrounding norms, concat, tanh and mix on CUDA."""
    if _are_fused_cuda(hidden_states, message) and _is_unweighted_norm(self.norm):
        gate_hidden = fused_dual_rmsnorm_cat(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden = self.down_proj(gate_hidden)
        fg_dt = self.forget_gate_proj.weight.dtype
        mg_dt = self.message_gate_proj.weight.dtype
        forget_logit = self.forget_gate_proj(gate_hidden if gate_hidden.dtype is fg_dt else gate_hidden.to(fg_dt))
        message_logit = self.message_gate_proj(gate_hidden if gate_hidden.dtype is mg_dt else gate_hidden.to(mg_dt))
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
    if _are_fused_cuda3(partial_block_states, block_states, query) and _is_unweighted_norm(self.norm):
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
        proj = self.proj
        if not proj.requires_grad and not proj.is_inference() and not torch.is_inference_mode_enabled():
            key = (proj.data_ptr(), proj._version)
            cached = getattr(self, "_halo_proj_flipped", None)
            if cached is not None and cached[0] == key and not cached[1].is_inference():
                proj_flipped = cached[1]
            else:
                proj_flipped = proj.flip(-1)
                self._halo_proj_flipped = (key, proj_flipped)
        else:
            proj_flipped = proj.flip(-1)
        return (relative_states @ proj_flipped).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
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


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _conv_doc_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Per-token document positions for fused CUDA convolutions without running ``crossing_taps`` ``nonzero`` syncs."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return None
    if not _has_restart(positions):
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
        if cache is None and kwargs.get("seq_idx") is None and _are_fused_cuda(hidden_states, weight):
            doc_pos = _conv_doc_positions(self, hidden_states)
            return fused_short_conv(
                hidden_states,
                weight.squeeze(1),
                self.conv1d.bias,
                conv_mask,
                doc_pos,
                1.0 / math.sqrt(self.conv_kernel_size + 1),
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
            and _are_fused_cuda3(hidden_states, dynamic_input, static_weight)
        ):
            doc_pos = _conv_doc_positions(self, hidden_states)
            batch_size, seq_len, _ = hidden_states.shape
            k = self.conv_kernel_size
            dynamic_weights = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, k)
            return fused_dynamic_short_conv(
                hidden_states,
                static_weight,
                dynamic_weights,
                conv_mask,
                doc_pos,
                1.0 / math.sqrt(2 * k + 1),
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
        if _are_fused_cuda(hidden_states, scale) and hidden_states.ndim == 4 and hidden_states.shape[-1] <= 256:
            return fused_head_l2_clip(hidden_states, self.threshold, scale=scale)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        scale = self.scale
        if (
            _are_fused_cuda(hidden_states, scale)
            and position_ids.is_cuda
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


def _gated_output_projection_forward(upstream):
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if _are_fused_cuda(attn_output, hidden_states):
            gate_logit = self.gate_proj(hidden_states)
            return self.linear(fused_sigmoid_mul(attn_output, gate_logit))
        return upstream(self, attn_output, hidden_states)

    return forward


_FUSED_CE_PRECHECK_EXTRA_KWARGS = frozenset({"return_token_accuracy", "use_token_scaling"})
_LOSS_ONLY_KWARGS = frozenset({"num_items_in_batch", "ignore_index", "label_smoothing"})


def _softcap_value(module: nn.Module) -> tuple[bool, float | None]:
    """``(supported, softcap)`` for ``module.logit_softcap``."""
    softcap_mod = getattr(module, "logit_softcap", None)
    if softcap_mod is None:
        return True, None
    if isinstance(softcap_mod, _SOFTCAP_CLASSES):
        val = softcap_mod.softcap
        return True, float(val) if val is not None and val > 0.0 else None
    return False, None


def _uses_fused_softcap_ce(
    module: nn.Module,
    skip_logits: bool | None,
    *,
    has_labels: bool,
    has_shift_labels: bool,
) -> bool:
    if skip_logits is True:
        return has_labels or has_shift_labels
    if skip_logits is False or not has_labels:
        return False
    return bool(module.training and liger_flag_applied(getattr(module, "config", None), "cross_entropy"))


def _is_fused_ce_cuda_ready(weight: torch.Tensor) -> bool:
    return weight.is_cuda and is_plain_2d_weight(weight, dtypes=FUSED_CE_DTYPES)


def _reject_unsupported_fused_ce_options(
    module: nn.Module,
    *,
    skip_logits: bool | None,
    has_labels: bool,
    has_shift_labels: bool,
    use_token_scaling: bool,
) -> None:
    if skip_logits is True and not (has_labels or has_shift_labels):
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if use_token_scaling:
        raise ValueError(
            f"Inkling 2 fused softcap cross-entropy on {type(module).__name__} does not support "
            "use_token_scaling (loss_type='dft'); pass skip_logits=False or use loss_type='nll'."
        )


def _find_plain_ce_head(module: nn.Module) -> tuple[nn.Linear, float | None] | None:
    head = module.get_output_embeddings()
    if type(head) is not nn.Linear or head.bias is not None:
        return None
    ok_softcap, softcap = _softcap_value(module)
    if not ok_softcap:
        return None
    return head, softcap


def _find_fused_ce_head(
    module: nn.Module,
    *,
    use_cache,
    cache,
    logits_to_keep,
    kwargs: dict,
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
    module: nn.Module,
    *,
    skip_logits: bool | None,
    labels,
    use_cache,
    cache,
    logits_to_keep,
    kwargs: dict,
) -> tuple[nn.Linear, float | None, torch.Tensor | None, dict, dict] | None:
    shift_labels = kwargs.get("shift_labels")
    has_labels = labels is not None
    has_shift_labels = shift_labels is not None
    if skip_logits is True and not (has_labels or has_shift_labels):
        _reject_unsupported_fused_ce_options(
            module,
            skip_logits=skip_logits,
            has_labels=has_labels,
            has_shift_labels=has_shift_labels,
            use_token_scaling=False,
        )
    if not _uses_fused_softcap_ce(module, skip_logits, has_labels=has_labels, has_shift_labels=has_shift_labels):
        return None
    _reject_unsupported_fused_ce_options(
        module,
        skip_logits=skip_logits,
        has_labels=has_labels,
        has_shift_labels=has_shift_labels,
        use_token_scaling=bool(kwargs.get("use_token_scaling", False)),
    )
    found = _find_fused_ce_head(
        module,
        use_cache=use_cache,
        cache=cache,
        logits_to_keep=logits_to_keep,
        kwargs=kwargs,
    )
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
            return_token_accuracy=True,
        )
        logits = None
    else:
        install_aligned_lm_head_forward(head)
        logits = head(hidden_states).float()
        softcap_mod = getattr(module, "logit_softcap", None)
        if softcap_mod is not None:
            logits = softcap_mod(logits)
        loss = module.loss_function(
            logits=logits,
            labels=labels,
            shift_labels=shift_labels,
            vocab_size=logits.shape[-1],
            **loss_kwargs,
        )
        token_accuracy = None

    extra = {"image_outputs": outputs.image_outputs, "video_outputs": outputs.video_outputs} if is_conditional else {}
    if token_accuracy is not None:
        return _FUSED_OUTPUT_CLASSES[output_cls](
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            token_accuracy=token_accuracy,
            **extra,
        )
    return output_cls(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        router_logits=outputs.router_logits,
        **extra,
    )


def _causal_lm_forward(upstream, *, output_cls, is_conditional: bool):
    """Run compacted, 16-aligned fused softcap cross-entropy on labelled CUDA training/skip-logits steps; otherwise arm
    the 16-aligned split GEMM forward on ``lm_head`` and delegate to upstream."""
    if is_conditional:

        def forward(
            self,
            input_ids=None,
            pixel_values=None,
            image_grid_thw=None,
            attention_mask=None,
            position_ids=None,
            cache=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            logits_to_keep=0,
            mm_encoder_outputs=None,
            *,
            skip_logits: bool | None = None,
            **kwargs,
        ):
            prepared = _prepare_fused_ce_call(
                self,
                skip_logits=skip_logits,
                labels=labels,
                use_cache=use_cache,
                cache=cache,
                logits_to_keep=logits_to_keep,
                kwargs=kwargs,
            )
            if prepared is not None:
                head, softcap, shift_labels, loss_kwargs, backbone_kwargs = prepared
                outputs = self.model(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    mm_encoder_outputs=mm_encoder_outputs,
                    **backbone_kwargs,
                )
                return _finish_head_after_backbone(
                    self,
                    outputs,
                    head,
                    softcap,
                    labels,
                    shift_labels,
                    loss_kwargs,
                    output_cls,
                    is_conditional=True,
                )
            install_aligned_lm_head_forward(self.get_output_embeddings())
            for key in _FUSED_CE_PRECHECK_EXTRA_KWARGS:
                kwargs.pop(key, None)
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

    else:

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            cache=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            logits_to_keep=0,
            *,
            skip_logits: bool | None = None,
            **kwargs,
        ):
            prepared = _prepare_fused_ce_call(
                self,
                skip_logits=skip_logits,
                labels=labels,
                use_cache=use_cache,
                cache=cache,
                logits_to_keep=logits_to_keep,
                kwargs=kwargs,
            )
            if prepared is not None:
                head, softcap, shift_labels, loss_kwargs, backbone_kwargs = prepared
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    **backbone_kwargs,
                )
                return _finish_head_after_backbone(
                    self,
                    outputs,
                    head,
                    softcap,
                    labels,
                    shift_labels,
                    loss_kwargs,
                    output_cls,
                    is_conditional=False,
                )
            install_aligned_lm_head_forward(self.get_output_embeddings())
            for key in _FUSED_CE_PRECHECK_EXTRA_KWARGS:
                kwargs.pop(key, None)
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

    forward.__name__ = upstream.__name__
    forward.__qualname__ = upstream.__qualname__
    forward.__doc__ = upstream.__doc__
    forward._halo_inkling2_causal_lm = True
    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "l2_clip": cls("L2Clip").forward,
        "scaled_l2_clip": cls("ScaledL2Clip").forward,
        "log_scaled_l2_clip": cls("LogScaledL2Clip").forward,
        "unweighted_rmsnorm": cls("UnweightedRMSNorm").forward,
        "gated_output_projection": cls("GatedOutputProjection").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(upstream["l2_clip"], ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        upstream["scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["log_scaled_l2_clip"], ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        upstream["unweighted_rmsnorm"], ("self", "hidden_states"), "_unweighted_rmsnorm_forward"
    )
    verify_upstream_parameters(
        upstream["gated_output_projection"],
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(upstream["l2_clip"]))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(upstream["scaled_l2_clip"]))
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward(upstream["log_scaled_l2_clip"]))
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rmsnorm_forward(upstream["unweighted_rmsnorm"]))
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(upstream["gated_output_projection"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    output_cls = cls("CausalLMOutputWithPast")
    for name, expected_params, is_cond in (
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
    ):
        lm_cls = cls(name)
        if not getattr(lm_cls.forward, "_halo_inkling2_causal_lm", False):
            verify_upstream_parameters(lm_cls.forward, expected_params, f"_causal_lm_forward({prefix}{name})")
            patch_layer_forward(
                lm_cls, _causal_lm_forward(lm_cls.forward, output_cls=output_cls, is_conditional=is_cond)
            )


def _run_compute_dtypes(model: nn.Module) -> tuple[torch.dtype, ...]:
    """Compute dtypes to warm: the load dtype (``config.dtype`` / ``text_config.dtype``) plus the embedding's stored
    dtype, so fp32-master loads still warm the bf16 compute binaries at load."""
    dtypes: list[torch.dtype] = []
    cfg = getattr(model, "config", None)
    for candidate in (
        getattr(cfg, "dtype", None),
        getattr(getattr(cfg, "text_config", None), "dtype", None),
        next(
            (
                m.weight.dtype
                for m in model.modules()
                if isinstance(m, nn.Embedding) and m.weight.device.type != "meta"
            ),
            None,
        ),
    ):
        if isinstance(candidate, torch.dtype) and candidate in _WARMUP_DTYPES and candidate not in dtypes:
            dtypes.append(candidate)
    return tuple(dtypes)


def _parent_head_dim(parent: nn.Module) -> int | None:
    if hasattr(parent, "head_dim") and isinstance(parent.head_dim, int):
        return parent.head_dim
    linear = getattr(parent, "linear", None)
    num_heads = getattr(parent, "num_heads", None)
    if linear is not None and hasattr(linear, "out_features") and isinstance(num_heads, int) and num_heads > 0:
        return linear.out_features // num_heads
    if hasattr(parent, "hidden_size") and isinstance(parent.hidden_size, int):
        return parent.hidden_size
    return None


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Compile every Inkling 2 Triton kernel signature present on the model at its actual dimensions and compute dtypes
    so no rank compiles a binary mid-step. Rank-local."""
    if not torch.cuda.is_available():
        return
    default_device = torch.device("cuda", torch.cuda.current_device())
    compute_dtypes = _run_compute_dtypes(model)
    calls: set[tuple] = set()

    bypassed_norms = {
        module.norm
        for module in model.modules()
        if isinstance(module, (*_BLOCK_RESIDUAL_CLASSES, *_MESSAGE_RESIDUAL_CLASSES, *_MESSAGE_GATE_CLASSES))
    }
    log_l2_children = {module.l2_clip for module in model.modules() if isinstance(module, _LOG_SCALED_L2_CLIP_CLASSES)}

    def dtypes_for(fallback: torch.dtype) -> tuple[torch.dtype, ...]:
        return compute_dtypes or ((fallback,) if fallback in _WARMUP_DTYPES else ())

    def cuda_device_for(tensor: torch.Tensor) -> torch.device | None:
        if tensor.device.type == "meta":
            return None
        return tensor.device if tensor.device.type == "cuda" else default_device

    for module in model.modules():
        if isinstance(module, (*_BLOCK_RESIDUAL_CLASSES, *_MESSAGE_RESIDUAL_CLASSES)):
            device = cuda_device_for(module.query)
            if device is not None:
                hidden = module.query.shape[-1]
                q_count = (
                    module.query.shape[-2]
                    if isinstance(module, _MESSAGE_RESIDUAL_CLASSES)
                    else module.query.numel() // hidden
                )
                use_qf = isinstance(module, _BLOCK_RESIDUAL_CLASSES) and q_count > 1
                dts = dtypes_for(module.query.dtype)
                for blk_dt in dts:
                    q_dts = {blk_dt} | ({module.query.dtype} if module.query.dtype in _WARMUP_DTYPES else set())
                    for part_dt in dict.fromkeys((*dts, torch.float32)):
                        for q_dt in q_dts:
                            calls.add(("res", device, blk_dt, part_dt, q_dt, q_count, hidden, use_qf))
        elif isinstance(module, _MESSAGE_GATE_CLASSES):
            down_w, fg_w, mg_w = (
                module.down_proj.weight,
                module.forget_gate_proj.weight,
                module.message_gate_proj.weight,
            )
            device = cuda_device_for(down_w)
            if device is not None:
                hidden = module.down_proj.in_features // 2
                if down_w.dtype in _WARMUP_DTYPES and fg_w.dtype in _WARMUP_DTYPES and mg_w.dtype in _WARMUP_DTYPES:
                    calls.add(("gate", device, down_w.dtype, fg_w.dtype, mg_w.dtype, hidden))
                for dt in compute_dtypes:
                    calls.add(("gate", device, dt, dt, dt, hidden))
        elif isinstance(module, _SHORT_CONV_CLASSES):
            w = module.conv1d.weight
            device = cuda_device_for(w)
            if device is not None:
                for dt in dtypes_for(w.dtype):
                    w_dts = {dt} | ({w.dtype} if w.dtype in _WARMUP_DTYPES else set())
                    for w_dt in w_dts:
                        calls.add(("sconv", device, dt, w_dt, w.shape[0], w.shape[-1], module.conv1d.bias is not None))
        elif isinstance(module, _DYN_SHORT_CONV_CLASSES):
            sw, wp = module.static_weight, next(module.weight_proj.parameters(), None)
            device = cuda_device_for(sw)
            if device is not None and wp is not None:
                head_dim = sw.shape[1] // module.num_heads
                for dt in dtypes_for(sw.dtype):
                    sw_dts = {dt} | ({sw.dtype} if sw.dtype in _WARMUP_DTYPES else set())
                    dw_dts = {dt} | ({wp.dtype} if wp.dtype in _WARMUP_DTYPES else set())
                    for sw_dt in sw_dts:
                        for dw_dt in dw_dts:
                            calls.add(("dconv", device, dt, sw_dt, dw_dt, head_dim, module.conv_kernel_size))
        elif isinstance(module, (*_SCALED_L2_CLIP_CLASSES, *_LOG_SCALED_L2_CLIP_CLASSES)):
            sc = module.scale
            device = cuda_device_for(sc)
            if device is not None:
                has_log = isinstance(module, _LOG_SCALED_L2_CLIP_CLASSES)
                for dt in dtypes_for(sc.dtype):
                    sc_dts = {dt} | ({sc.dtype} if sc.dtype in _WARMUP_DTYPES else set())
                    for sc_dt in sc_dts:
                        calls.add(("clip", device, dt, sc_dt, sc.shape[-1], has_log))
        elif isinstance(module, _GATED_OUT_PROJ_CLASSES):
            gp = next(module.gate_proj.parameters(), None)
            device = cuda_device_for(gp) if gp is not None else None
            if gp is not None and device is not None:
                width = module.linear.in_features
                for dt in dtypes_for(gp.dtype):
                    g_dts = {dt} | ({gp.dtype} if gp.dtype in _WARMUP_DTYPES else set())
                    for g_dt in g_dts:
                        calls.add(("out_gate", device, dt, g_dt, width))
        elif isinstance(module, _CAUSAL_LM_CLASSES):
            found_head = _find_plain_ce_head(module)
            if found_head is not None:
                head, softcap = found_head
                w = head.weight
                device = cuda_device_for(w)
                if device is not None:
                    has_softcap = softcap is not None
                    for dt in dtypes_for(w.dtype):
                        if dt in FUSED_CE_DTYPES:
                            calls.add(("softcap_ce", device, dt, w.shape[0], w.shape[1], has_softcap))

        norm = getattr(module, "norm", None)
        if norm is not None and isinstance(norm, (*_L2_CLIP_CLASSES, *_UNWEIGHTED_RMSNORM_CLASSES)):
            dim, param = _parent_head_dim(module), next(module.parameters(), None)
            device = cuda_device_for(param) if param is not None else None
            if dim is not None and param is not None and device is not None:
                for dt in dtypes_for(param.dtype):
                    if isinstance(norm, _L2_CLIP_CLASSES) and norm not in log_l2_children:
                        calls.add(("clip", device, dt, None, dim, False))
                    elif isinstance(norm, _UNWEIGHTED_RMSNORM_CLASSES) and norm not in bypassed_norms:
                        calls.add(("rms", device, dt, dim))

    if not calls:
        return
    dispatch = {
        "res": warm_attention_residual_kernels,
        "gate": warm_message_gate_kernels,
        "sconv": warm_short_conv_kernels,
        "dconv": warm_dynamic_short_conv_kernels,
        "clip": warm_head_l2_clip_kernels,
        "rms": warm_unweighted_rmsnorm_kernels,
        "out_gate": warm_sigmoid_mul_kernels,
        "softcap_ce": warm_softcap_ce_kernels,
    }
    with torch.inference_mode(False), torch.enable_grad():
        for kind, *args in sorted(calls, key=str):
            dispatch[kind](*args)
    logger.info(f"Compiled Inkling 2 Triton kernels across {len(calls)} signature(s) (forward and backward)")


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    register_kernel_warmup(warm_inkling2_kernels)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
