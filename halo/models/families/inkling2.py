"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, and fused Triton kernels on CUDA
for short convolutions, L2-clipping norms, output gates, and attention residuals (with eager CPU fallbacks)."""

from __future__ import annotations

import functools
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.inkling2_conv import (
    fused_dynamic_short_conv,
    fused_short_conv,
    warm_dynamic_short_conv_kernels,
    warm_short_conv_kernels,
)
from halo.kernels.inkling2_lm_head import install_aligned_lm_head_forward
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


def _use_fused_residual(norm: nn.Module, *tensors: torch.Tensor) -> bool:
    return (
        all(t.is_cuda and t.dtype != torch.float64 for t in tensors)
        and hasattr(norm, "eps")
        and not hasattr(norm, "weight")
        and next(norm.parameters(), None) is None
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as a fused RMSNorm + attention kernel on CUDA and two
    matmuls with softmax on CPU."""
    if _use_fused_residual(self.norm, block_states, partial_block_states, self.query):
        hidden_size = partial_block_states.shape[-1]
        queries = self.query.view(-1, hidden_size)
        return fused_attention_residual(
            block_states, partial_block_states, queries, self.norm.eps, query_first=True
        ).unbind(0)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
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
    if _use_fused_residual(self.norm, hidden_states, message):
        gate_hidden = fused_dual_rmsnorm_cat(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden = self.down_proj(gate_hidden)
        forget_logit = self.forget_gate_proj(gate_hidden.to(self.forget_gate_proj.weight.dtype))
        message_logit = self.message_gate_proj(gate_hidden.to(self.message_gate_proj.weight.dtype))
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
    if _use_fused_residual(self.norm, block_states, partial_block_states, self.query):
        return fused_attention_residual(block_states, partial_block_states, self.query[loop_layer_idx], self.norm.eps)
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
        return (relative_states @ self.proj.flip(-1)).transpose(1, 2)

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


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _can_fuse_cuda(*tensors: torch.Tensor) -> bool:
    return all(t.is_cuda and t.dtype != torch.float64 for t in tensors)


def _short_convolution_forward(upstream):
    """Fused [B, T, C] causal short conv + residual + scale on CUDA when uncached (handling both single-doc and packed
    rows), falling back to the upstream/eager path on CPU, fp64, or KV-cache decode."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and kwargs.get("seq_idx") is None and _can_fuse_cuda(hidden_states, self.conv1d.weight):
            doc_pos = self.document_positions[0] if taps else None
            return fused_short_conv(
                hidden_states,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                conv_mask,
                doc_pos,
                1.0 / math.sqrt(self.conv_kernel_size + 1),
            )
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
        weight = self.conv1d.weight.squeeze(1)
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
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        head_dim = hidden_states.shape[-1] // self.num_heads
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and head_dim <= 256
            and _can_fuse_cuda(hidden_states, dynamic_input, self.static_weight)
        ):
            batch_size, seq_len, _ = hidden_states.shape
            dynamic_weights = self.weight_proj(dynamic_input).view(
                batch_size, seq_len, self.num_heads, self.conv_kernel_size
            )
            doc_pos = self.document_positions[0] if taps else None
            return fused_dynamic_short_conv(
                hidden_states,
                self.static_weight,
                dynamic_weights,
                conv_mask,
                doc_pos,
                1.0 / math.sqrt(2 * self.conv_kernel_size + 1),
            )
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
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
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
        if _can_fuse_cuda(hidden_states) and hidden_states.shape[-1] <= 256:
            return fused_head_l2_clip(hidden_states, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if _can_fuse_cuda(hidden_states, self.scale) and hidden_states.ndim == 4 and hidden_states.shape[-1] <= 256:
            return fused_head_l2_clip(hidden_states, self.threshold, scale=self.scale)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            _can_fuse_cuda(hidden_states, self.scale)
            and position_ids.is_cuda
            and hidden_states.ndim == 4
            and hidden_states.shape[-1] <= 256
        ):
            return fused_head_l2_clip(
                hidden_states,
                self.l2_clip.threshold,
                scale=self.scale,
                position_ids=position_ids,
                log_alpha=self.log_scale.log_scaling_alpha,
                log_n_floor=self.log_scale.log_scaling_n_floor,
            )
        return upstream(self, hidden_states, position_ids)

    return forward


def _unweighted_rmsnorm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _can_fuse_cuda(hidden_states) and hidden_states.shape[-1] <= 256:
            return fused_unweighted_rmsnorm(hidden_states, self.eps)
        return upstream(self, hidden_states)

    return forward


def _gated_output_projection_forward(upstream):
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if _can_fuse_cuda(attn_output, hidden_states):
            gate_logit = self.gate_proj(hidden_states)
            return self.linear(fused_sigmoid_mul(attn_output, gate_logit))
        return upstream(self, attn_output, hidden_states)

    return forward


def _causal_lm_forward(upstream):
    """Install the 16-aligned split GEMM forward on an unaligned CUDA ``lm_head`` before running upstream's forward."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        install_aligned_lm_head_forward(self.get_output_embeddings())
        return upstream(self, *args, **kwargs)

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
    for name in ("ForCausalLM", "ForConditionalGeneration"):
        lm_cls = cls(name)
        patch_layer_forward(lm_cls, _causal_lm_forward(lm_cls.forward))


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
    """Compile Inkling 2's residual, message-gate, short-conv, L2-clip, norm, and output-gate Triton kernels at the
    model's actual dimensions and compute dtypes so no rank compiles a binary mid-step. Rank-local."""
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
