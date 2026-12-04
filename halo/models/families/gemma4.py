"""Gemma 4 family patches: fused QK-norm/proportional-RoPE, atomic-free MoE router, sandwich norms, and MLP/EP overlap.

Every patch preserves the upstream forward as reference and fallback (gated independently by
``HALO_GEMMA4_FUSED_ROPE``, ``HALO_GEMMA4_FUSED_ROUTER``, ``HALO_GEMMA4_FUSED_NORMS``, and
``HALO_GEMMA4_MLP_EP_OVERLAP``) and verifies upstream signatures at install time so transformers drift fails loudly.
"""

from __future__ import annotations

import functools
import logging

import torch
import transformers.models.gemma4.modeling_gemma4 as modeling_gemma4
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.gemma4_norms import (
    gemma4_post_attn_split_pre_ffn,
    gemma4_post_ffn_sandwich,
    gemma4_rmsnorm,
    warm_gemma4_norm_kernels,
)
from halo.kernels.gemma4_rope import (
    gemma4_keqv_norm_rope,
    gemma4_qk_norm_rope,
    gemma4_v_norm_transpose,
    warm_gemma4_rope_kernels,
)
from halo.kernels.gemma4_router import (
    gemma4_router_norm_scale,
    gemma4_router_topk_scale,
    warm_gemma4_router_kernels,
)
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_FUSED_EXPERTS = 1024
_MAX_FUSED_HIDDEN = 8192
_EXPECTED_FALLBACK = "off CUDA, empty or unsupported shape"
_warned_fallbacks: set[str] = set()
_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}

# Upstream forwards captured before patching, kept as reference and fallback.
UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_gemma4.Gemma4TextDecoderLayer.forward


def uses_gemma4_fused_rope() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling."""
    return env_flag("HALO_GEMMA4_FUSED_ROPE", True)


def uses_gemma4_fused_router() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling."""
    return env_flag("HALO_GEMMA4_FUSED_ROUTER", True)


def uses_gemma4_fused_norms() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling."""
    return env_flag("HALO_GEMMA4_FUSED_NORMS", True)


def uses_gemma4_mlp_ep_overlap() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling (opt-in until B300 A/B passes)."""
    return env_flag("HALO_GEMMA4_MLP_EP_OVERLAP", False)


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """True for a plain Tensor or Parameter (not a DTensor or tensor subclass)."""
    if hasattr(tensor, "_local_tensor"):
        return False
    return type(tensor) is torch.Tensor or (type(tensor) is nn.Parameter and type(tensor.data) is torch.Tensor)


def _is_fusable_param(tensor: torch.Tensor, device: torch.device) -> bool:
    return _is_plain_tensor(tensor) and tensor.device == device and tensor.dtype in _SUPPORTED_DTYPES


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or hasattr(module, "modules_to_save")
    )


def _is_fusable_dtype(x: torch.Tensor) -> bool:
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    device_type = x.device.type
    return not torch.is_autocast_enabled(device_type) or x.dtype == torch.get_autocast_dtype(device_type)


def _log_fallback(component: str, reason: str) -> None:
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            f"{component}:{reason}",
            "Gemma 4 fused %s fell back to upstream eager forward: %s.",
            component,
            reason,
        )


def _mlp_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _mlp_overlap_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _mlp_overlap_streams[idx] = stream
    return stream


class _SideStreamBackwardSync(torch.autograd.Function):
    """Zero-copy identity whose backward joins ``side`` back onto the current stream at layer backward end.

    Placed at the entry of ``Gemma4TextDecoderLayer.forward`` so its backward runs last in the layer's backward graph,
    covering gradients accumulated on the side stream (e.g., gradient accumulation) before FSDP2 post-backward hooks.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
        ctx.side = side
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor | None):
        if grad_output is not None and grad_output.is_cuda:
            torch.cuda.current_stream(grad_output.device).wait_stream(ctx.side)
        return grad_output, None


def gemma4_rot_half(attn: nn.Module) -> int | None:
    """Number of rotated half-head dimensions for a Gemma 4 attention layer.

    Global layers with ``rope_type == "proportional"`` rotate ``int(partial_rotary_factor * head_dim // 2)`` pairs
    and leave the remaining ``head_dim - 2 * rot_half`` dimensions as exact identity (``cos=1, sin=0``).
    """
    head_dim = getattr(attn, "head_dim", 0)
    if head_dim <= 0 or head_dim % 2 != 0:
        return None
    half = head_dim // 2
    rope_map = getattr(getattr(attn, "config", None), "rope_parameters", None) or {}
    rope_params = rope_map.get(getattr(attn, "layer_type", None)) or {}
    if rope_params.get("rope_type") == "proportional":
        factor = float(rope_params.get("partial_rotary_factor", 1.0))
        rot_half = int(factor * head_dim // 2)
        return rot_half if 0 < rot_half <= half else None
    return half


def _attention_unfusable_reason(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
) -> str | None:
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.ndim != 3:
        return _EXPECTED_FALLBACK
    if not _is_fusable_dtype(hidden_states):
        return f"dtype {hidden_states.dtype} incompatible with fused kernel or active autocast"
    if position_embeddings is None or len(position_embeddings) != 2:
        return "missing position_embeddings"
    cos, sin = position_embeddings
    if cos.device != hidden_states.device or sin.device != hidden_states.device:
        return "cos/sin on different device than hidden_states"
    if cos.requires_grad or sin.requires_grad:
        return "cos/sin require grad"
    batch, seq_len, _ = hidden_states.shape
    head_dim = attn.head_dim
    if cos.shape[0] not in (1, batch) or cos.shape[1:] != (seq_len, head_dim):
        return f"unexpected cos shape {tuple(cos.shape)}"
    if sin.shape[0] not in (1, batch) or sin.shape[1:] != (seq_len, head_dim):
        return f"unexpected sin shape {tuple(sin.shape)}"
    if gemma4_rot_half(attn) is None:
        return f"unsupported head_dim/rope configuration (head_dim={head_dim})"
    q_norm = attn.q_norm
    if (
        not getattr(q_norm, "with_scale", False)
        or _has_hooks(q_norm)
        or not _is_fusable_param(q_norm.weight, hidden_states.device)
    ):
        return "q_norm has hooks, unsupported weight, or disabled scale"
    if not attn.is_kv_shared_layer:
        k_norm, v_norm = attn.k_norm, attn.v_norm
        if (
            not getattr(k_norm, "with_scale", False)
            or _has_hooks(k_norm)
            or not _is_fusable_param(k_norm.weight, hidden_states.device)
        ):
            return "k_norm has hooks, unsupported weight, or disabled scale"
        if getattr(v_norm, "with_scale", True) or _has_hooks(v_norm):
            return "v_norm has hooks or unexpected scale weight"
    return None


def _fused_attention_body(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings
    rot_half = gemma4_rot_half(self)

    raw_q = self.q_proj(hidden_states).view(hidden_shape)
    query_states = gemma4_qk_norm_rope(raw_q, self.q_norm.weight, cos, sin, self.q_norm.eps, rot_half)

    if self.is_kv_shared_layer:
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        raw_k = self.k_proj(hidden_states).view(hidden_shape)
        if self.v_proj is None and self.k_norm.eps == self.v_norm.eps:
            key_states, value_states = gemma4_keqv_norm_rope(
                raw_k, self.k_norm.weight, cos, sin, self.k_norm.eps, rot_half
            )
        else:
            raw_v = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else raw_k
            key_states = gemma4_qk_norm_rope(raw_k, self.k_norm.weight, cos, sin, self.k_norm.eps, rot_half)
            value_states = gemma4_v_norm_transpose(raw_v, self.v_norm.eps)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_gemma4.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


@functools.wraps(UPSTREAM_ATTENTION_FORWARD)
def _gemma4_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not uses_gemma4_fused_rope():
        return UPSTREAM_ATTENTION_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
        )
    reason = _attention_unfusable_reason(self, hidden_states, position_embeddings)
    if reason is not None:
        _log_fallback("attention_rope", reason)
        return UPSTREAM_ATTENTION_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
        )
    past_kv = kwargs.pop("past_key_values", None)
    if cache is None:
        cache = past_kv
    return _fused_attention_body(
        self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
    )


def _router_unfusable_reason(router: nn.Module, hidden_states: torch.Tensor) -> str | None:
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.ndim != 2:
        return _EXPECTED_FALLBACK
    if not _is_fusable_dtype(hidden_states):
        return f"dtype {hidden_states.dtype} incompatible with fused kernel or active autocast"
    if hidden_states.shape[-1] != router.hidden_size:
        return _EXPECTED_FALLBACK
    if _has_hooks(router) or getattr(router.norm, "with_scale", True) or _has_hooks(router.norm):
        return "router or router.norm has hooks or unexpected scale weight"
    if not _is_fusable_param(router.scale, hidden_states.device) or not _is_fusable_param(
        router.per_expert_scale, hidden_states.device
    ):
        return "router scale parameters are not fusable plain tensors"
    if router.scale.dtype != hidden_states.dtype:
        return f"router.scale dtype {router.scale.dtype} differs from hidden_states dtype {hidden_states.dtype}"
    num_experts = router.config.num_experts
    top_k = router.config.top_k_experts
    if num_experts <= 0 or num_experts > _MAX_FUSED_EXPERTS or not (1 <= top_k <= num_experts):
        return f"unsupported expert/top_k shape ({num_experts}, {top_k})"
    return None


def _fused_router_body(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scaled = gemma4_router_norm_scale(hidden_states, self.scale, self.scalar_root_size, self.norm.eps)
    expert_scores = self.proj(scaled)
    return gemma4_router_topk_scale(expert_scores, self.per_expert_scale, self.config.top_k_experts)


@functools.wraps(UPSTREAM_ROUTER_FORWARD)
def _gemma4_router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not uses_gemma4_fused_router():
        return UPSTREAM_ROUTER_FORWARD(self, hidden_states)
    reason = _router_unfusable_reason(self, hidden_states)
    if reason is not None:
        _log_fallback("router", reason)
        return UPSTREAM_ROUTER_FORWARD(self, hidden_states)
    return _fused_router_body(self, hidden_states)


def _decoder_norms_unfusable_reason(layer: nn.Module, hidden_states: torch.Tensor) -> str | None:
    if not getattr(layer, "enable_moe_block", False) or getattr(layer, "hidden_size_per_layer_input", 0):
        return _EXPECTED_FALLBACK
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.ndim != 3:
        return _EXPECTED_FALLBACK
    if not _is_fusable_dtype(hidden_states):
        return f"dtype {hidden_states.dtype} incompatible with fused kernel or active autocast"
    hidden_size = hidden_states.shape[-1]
    if hidden_size <= 0 or hidden_size > _MAX_FUSED_HIDDEN or hidden_size != layer.router.hidden_size:
        return f"unsupported hidden_size {hidden_size}"
    norms = (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.pre_feedforward_layernorm_2,
        layer.post_feedforward_layernorm_1,
        layer.post_feedforward_layernorm_2,
        layer.post_feedforward_layernorm,
    )
    for norm in norms:
        if (
            not getattr(norm, "with_scale", False)
            or _has_hooks(norm)
            or not _is_fusable_param(norm.weight, hidden_states.device)
        ):
            return "decoder norm has hooks, unsupported weight, or disabled scale"
    router = layer.router
    if _has_hooks(router) or _has_hooks(router.norm) or getattr(router.norm, "with_scale", True):
        return "router or router.norm has hooks or unexpected scale"
    if not _is_fusable_param(router.scale, hidden_states.device) or not _is_fusable_param(
        router.per_expert_scale, hidden_states.device
    ):
        return "router scale parameters are not fusable plain tensors"
    if uses_gemma4_fused_router() and router.scale.dtype != hidden_states.dtype:
        return f"router.scale dtype {router.scale.dtype} differs from hidden_states dtype {hidden_states.dtype}"
    num_experts = router.config.num_experts
    top_k = router.config.top_k_experts
    if num_experts <= 0 or num_experts > _MAX_FUSED_EXPERTS or not (1 <= top_k <= num_experts):
        return f"unsupported expert/top_k shape ({num_experts}, {top_k})"
    pre_eps = {
        layer.post_attention_layernorm.eps,
        layer.pre_feedforward_layernorm.eps,
        layer.pre_feedforward_layernorm_2.eps,
        router.norm.eps,
    }
    post_eps = {
        layer.post_feedforward_layernorm_1.eps,
        layer.post_feedforward_layernorm_2.eps,
        layer.post_feedforward_layernorm.eps,
    }
    if len(pre_eps) != 1 or len(post_eps) != 1:
        return "mismatched norm epsilons across sandwich block"
    lscale = layer.layer_scalar
    if not _is_fusable_param(lscale, hidden_states.device) or lscale.numel() != 1 or lscale.requires_grad:
        return "layer_scalar is unsupported, non-scalar, or requires grad"
    return None


def _can_overlap_mlp_ep(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    include_norms: bool = False,
) -> bool:
    experts = getattr(layer, "experts", None)
    if not (
        uses_gemma4_mlp_ep_overlap()
        and bool(getattr(layer, "enable_moe_block", False))
        and layer.training
        and torch.is_grad_enabled()
        and hidden_states.requires_grad
        and getattr(experts, "ep_size", 1) > 1
        and hidden_states.is_cuda
        and hidden_states.numel() > 0
        and not torch.cuda.is_current_stream_capturing()
    ):
        return False
    roots = (
        (layer.pre_feedforward_layernorm, layer.mlp, layer.post_feedforward_layernorm_1)
        if include_norms
        else (layer.mlp,)
    )
    for root in roots:
        for mod in root.modules():
            if any(cls.__name__ == "FSDPModule" for cls in type(mod).__mro__):
                return False
        for param in root.parameters():
            if not param.is_cuda or not _is_plain_tensor(param):
                return False
    return True


def _route_fused_or_upstream(
    layer: nn.Module,
    residual_2: torch.Tensor,
    h_router: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused top-k routing on ``h_router`` when enabled, else delegate to ``layer.router`` (keeping flags independent)."""
    if uses_gemma4_fused_router():
        expert_scores = layer.router.proj(h_router)
        _, top_k_weights, top_k_index = gemma4_router_topk_scale(
            expert_scores, layer.router.per_expert_scale, layer.router.config.top_k_experts
        )
        return top_k_weights, top_k_index
    _, top_k_weights, top_k_index = layer.router(residual_2.reshape(-1, residual_2.shape[-1]))
    return top_k_weights, top_k_index


def _fused_decoder_layer_body(
    self,
    hidden_states: torch.Tensor,
    position_embeddings,
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    position_ids: torch.LongTensor | None,
    cache,
    *,
    overlap_mlp_ep: bool,
    **kwargs,
) -> torch.Tensor:
    side = _mlp_overlap_stream(hidden_states.device) if overlap_mlp_ep else None
    if side is not None and hidden_states.requires_grad:
        hidden_states = _SideStreamBackwardSync.apply(hidden_states, side)

    residual = hidden_states
    h_in = gemma4_rmsnorm(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps)
    attn_out, _ = self.self_attn(
        hidden_states=h_in,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    residual_2, h_mlp, h_moe, h_router = gemma4_post_attn_split_pre_ffn(
        residual,
        attn_out,
        self.post_attention_layernorm.weight,
        self.pre_feedforward_layernorm.weight,
        self.pre_feedforward_layernorm_2.weight,
        self.router.scale,
        self.router.scalar_root_size,
        self.post_attention_layernorm.eps,
    )

    top_k_weights, top_k_index = _route_fused_or_upstream(self, residual_2, h_router)
    if side is not None:
        current = torch.cuda.current_stream(h_mlp.device)
        side.wait_stream(current)
        h_mlp.record_stream(side)
        with torch.cuda.stream(side):
            mlp_out = self.mlp(h_mlp)
        moe_out = self.experts(h_moe, top_k_index, top_k_weights).reshape(residual_2.shape)
        current.wait_stream(side)
        mlp_out.record_stream(current)
    else:
        mlp_out = self.mlp(h_mlp)
        moe_out = self.experts(h_moe, top_k_index, top_k_weights).reshape(residual_2.shape)

    return gemma4_post_ffn_sandwich(
        residual_2,
        mlp_out,
        moe_out,
        self.post_feedforward_layernorm_1.weight,
        self.post_feedforward_layernorm_2.weight,
        self.post_feedforward_layernorm.weight,
        self.layer_scalar,
        self.post_feedforward_layernorm.eps,
    )


def _overlap_only_decoder_layer_body(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None,
    shared_kv_states,
    position_embeddings,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    **kwargs,
) -> torch.Tensor:
    """Upstream norms with dense ``Gemma4TextMLP`` overlapped on a side stream beside DeepEP experts."""
    side = _mlp_overlap_stream(hidden_states.device)
    if hidden_states.requires_grad:
        hidden_states = _SideStreamBackwardSync.apply(hidden_states, side)

    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = residual + hidden_states
    residual = hidden_states

    hidden_states_flat = residual.reshape(-1, residual.shape[-1])
    _, top_k_weights, top_k_index = self.router(hidden_states_flat)
    hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)

    current = torch.cuda.current_stream(residual.device)
    side.wait_stream(current)
    residual.record_stream(side)
    with torch.cuda.stream(side):
        hidden_states_1 = self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(residual)))

    hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
    hidden_states_2 = hidden_states_2.reshape(residual.shape)
    hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)

    current.wait_stream(side)
    hidden_states_1.record_stream(current)
    hidden_states = hidden_states_1 + hidden_states_2
    hidden_states = self.post_feedforward_layernorm(hidden_states)
    hidden_states = residual + hidden_states

    if self.hidden_size_per_layer_input:
        residual = hidden_states
        hidden_states = self.per_layer_input_gate(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = hidden_states * per_layer_input
        hidden_states = self.per_layer_projection(hidden_states)
        hidden_states = self.post_per_layer_input_norm(hidden_states)
        hidden_states = residual + hidden_states

    hidden_states *= self.layer_scalar
    return hidden_states


@functools.wraps(UPSTREAM_DECODER_LAYER_FORWARD)
def _gemma4_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings=None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if uses_gemma4_fused_norms():
        reason = _decoder_norms_unfusable_reason(self, hidden_states)
        if reason is None:
            past_kv = kwargs.pop("past_key_values", None)
            if cache is None:
                cache = past_kv
            return _fused_decoder_layer_body(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                shared_kv_states,
                position_ids,
                cache,
                overlap_mlp_ep=_can_overlap_mlp_ep(self, hidden_states, include_norms=False),
                **kwargs,
            )
        _log_fallback("decoder_norms", reason)

    if _can_overlap_mlp_ep(self, hidden_states, include_norms=True):
        past_kv = kwargs.pop("past_key_values", None)
        if cache is None:
            cache = past_kv
        return _overlap_only_decoder_layer_body(
            self,
            hidden_states,
            per_layer_input,
            shared_kv_states,
            position_embeddings,
            attention_mask,
            position_ids,
            cache,
            **kwargs,
        )

    return UPSTREAM_DECODER_LAYER_FORWARD(
        self,
        hidden_states,
        per_layer_input=per_layer_input,
        shared_kv_states=shared_kv_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )


def _resolve_compute_dtypes(model: nn.Module) -> tuple[torch.dtype, ...]:
    dtypes: list[torch.dtype] = []
    if torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        if dt in _SUPPORTED_DTYPES:
            dtypes.append(dt)
    for param in model.parameters():
        if param.dtype in _SUPPORTED_DTYPES:
            if param.dtype not in dtypes:
                dtypes.append(param.dtype)
            break
    cfg = text_config(getattr(model, "config", None))
    for attr in ("dtype", "torch_dtype"):
        val = getattr(cfg, attr, None)
        if isinstance(val, torch.dtype) and val in _SUPPORTED_DTYPES and val not in dtypes:
            dtypes.append(val)
    return tuple(dtypes) if dtypes else (torch.bfloat16,)


def warm_gemma4_kernels(model: nn.Module) -> None:
    """Rank-local load-time Triton compilation for Gemma 4's fused RoPE, router, and sandwich-norm kernels."""
    if not torch.cuda.is_available():
        return
    attns = [m for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextAttention)]
    routers = [m for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextRouter)]
    layers = [m for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextDecoderLayer)]
    if not attns and not routers and not layers:
        return

    device = next((p.device for p in model.parameters() if p.is_cuda), None)
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    compute_dtypes = _resolve_compute_dtypes(model)

    if uses_gemma4_fused_rope() and attns:
        seen_rope: set[tuple[int, int, bool, float, torch.dtype, torch.dtype, bool]] = set()
        for compute_dtype in compute_dtypes:
            for attn in attns:
                rot_half = gemma4_rot_half(attn)
                if rot_half is None:
                    continue
                q_wdtypes = {compute_dtype}
                if attn.q_norm.weight.dtype in _SUPPORTED_DTYPES:
                    q_wdtypes.add(attn.q_norm.weight.dtype)
                if not attn.is_kv_shared_layer and attn.k_norm.weight.dtype in _SUPPORTED_DTYPES:
                    q_wdtypes.add(attn.k_norm.weight.dtype)
                for w_dtype in q_wdtypes:
                    for w_grad in (True, False):
                        q_key = (attn.head_dim, rot_half, False, attn.q_norm.eps, compute_dtype, w_dtype, w_grad)
                        if q_key not in seen_rope:
                            seen_rope.add(q_key)
                            warm_gemma4_rope_kernels(
                                device,
                                compute_dtype,
                                w_dtype,
                                ((1, attn.head_dim, rot_half, False, attn.q_norm.eps),),
                                weight_requires_grad=w_grad,
                            )
                if not attn.is_kv_shared_layer and attn.v_proj is None and attn.k_norm.eps == attn.v_norm.eps:
                    k_wdtypes = {compute_dtype}
                    if attn.k_norm.weight.dtype in _SUPPORTED_DTYPES:
                        k_wdtypes.add(attn.k_norm.weight.dtype)
                    for kw_dtype in k_wdtypes:
                        for k_grad in (True, False):
                            kv_key = (attn.head_dim, rot_half, True, attn.k_norm.eps, compute_dtype, kw_dtype, k_grad)
                            if kv_key not in seen_rope:
                                seen_rope.add(kv_key)
                                warm_gemma4_rope_kernels(
                                    device,
                                    compute_dtype,
                                    kw_dtype,
                                    ((1, attn.head_dim, rot_half, True, attn.k_norm.eps),),
                                    weight_requires_grad=k_grad,
                                )

    if uses_gemma4_fused_router() and routers:
        seen_router: set[tuple[int, int, int, float, torch.dtype, torch.dtype, torch.dtype, bool]] = set()
        for compute_dtype in compute_dtypes:
            for router in routers:
                num_experts = router.config.num_experts
                top_k = router.config.top_k_experts
                if num_experts > _MAX_FUSED_EXPERTS:
                    continue
                s_dtype = router.scale.dtype if router.scale.dtype in _SUPPORTED_DTYPES else compute_dtype
                p_dtypes = {compute_dtype}
                if router.per_expert_scale.dtype in _SUPPORTED_DTYPES:
                    p_dtypes.add(router.per_expert_scale.dtype)
                for p_dtype in p_dtypes:
                    for grad_flag in (True, False):
                        r_key = (
                            router.hidden_size,
                            num_experts,
                            top_k,
                            router.norm.eps,
                            compute_dtype,
                            s_dtype,
                            p_dtype,
                            grad_flag,
                        )
                        if r_key not in seen_router:
                            seen_router.add(r_key)
                            warm_gemma4_router_kernels(
                                device,
                                compute_dtype,
                                s_dtype,
                                p_dtype,
                                router.hidden_size,
                                num_experts,
                                top_k,
                                router.norm.eps,
                                scale_requires_grad=grad_flag,
                                pes_requires_grad=grad_flag,
                            )

    if uses_gemma4_fused_norms() and layers:
        router_fused = uses_gemma4_fused_router()
        seen_norms: set[tuple[int, float, torch.dtype, torch.dtype, torch.dtype, bool, bool]] = set()
        for compute_dtype in compute_dtypes:
            for layer in layers:
                if not getattr(layer, "enable_moe_block", False) or getattr(layer, "hidden_size_per_layer_input", 0):
                    continue
                hidden_size = layer.hidden_size
                if hidden_size > _MAX_FUSED_HIDDEN:
                    continue
                w_dtypes = {compute_dtype}
                if layer.input_layernorm.weight.dtype in _SUPPORTED_DTYPES:
                    w_dtypes.add(layer.input_layernorm.weight.dtype)
                l_dtype = layer.layer_scalar.dtype if layer.layer_scalar.dtype in _SUPPORTED_DTYPES else compute_dtype
                for w_dtype in w_dtypes:
                    for w_grad in (True, False):
                        n_key = (
                            hidden_size,
                            layer.input_layernorm.eps,
                            compute_dtype,
                            w_dtype,
                            l_dtype,
                            w_grad,
                            router_fused,
                        )
                        if n_key not in seen_norms:
                            seen_norms.add(n_key)
                            warm_gemma4_norm_kernels(
                                device,
                                compute_dtype,
                                w_dtype,
                                l_dtype,
                                hidden_size,
                                layer.input_layernorm.eps,
                                weights_require_grad=w_grad,
                                warm_router_branch=router_fused,
                            )


def apply_gemma4_patches() -> None:
    """Idempotently install Gemma 4's fused attention, router, and decoder-layer forwards and register warm-up."""
    attn_cls = modeling_gemma4.Gemma4TextAttention
    if attn_cls.forward is not _gemma4_attention_forward:
        verify_upstream_parameters(
            attn_cls.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "shared_kv_states", "cache", "kwargs"),
            "apply_gemma4_patches(Gemma4TextAttention)",
        )
        patch_layer_forward(attn_cls, _gemma4_attention_forward)

    router_cls = modeling_gemma4.Gemma4TextRouter
    if router_cls.forward is not _gemma4_router_forward:
        verify_upstream_parameters(
            router_cls.forward,
            ("self", "hidden_states"),
            "apply_gemma4_patches(Gemma4TextRouter)",
        )
        patch_layer_forward(router_cls, _gemma4_router_forward)

    layer_cls = modeling_gemma4.Gemma4TextDecoderLayer
    if not getattr(layer_cls.forward, "_halo_gemma4_patched", False):
        verify_upstream_parameters(
            layer_cls.forward,
            (
                "self",
                "hidden_states",
                "per_layer_input",
                "shared_kv_states",
                "position_embeddings",
                "attention_mask",
                "position_ids",
                "cache",
                "kwargs",
            ),
            "apply_gemma4_patches(Gemma4TextDecoderLayer)",
        )
        _gemma4_decoder_layer_forward._halo_gemma4_patched = True
        patch_layer_forward(layer_cls, _gemma4_decoder_layer_forward)

    register_kernel_warmup(warm_gemma4_kernels)
