"""Gemma 4 family patches: fused QK-norm/proportional-RoPE, atomic-free MoE router, and sandwich norms.

Each patch keeps the upstream forward as reference and fallback, gated by ``HALO_GEMMA4_FUSED_ROPE``,
``HALO_GEMMA4_FUSED_ROUTER`` and ``HALO_GEMMA4_FUSED_NORMS``, and checks upstream signatures at install time.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import logging
import os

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
_flag_cache: dict[str, tuple[str | None, bool]] = {}

# Upstream forwards captured before patching, kept as reference and fallback.
UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_gemma4.Gemma4TextDecoderLayer.forward


def _cached_env_flag(name: str, default: bool) -> bool:
    """``env_flag(name, default)``, re-parsed only when the raw value changes, so hot forwards still honour toggles."""
    raw = os.environ.get(name)
    cached = _flag_cache.get(name)
    if cached is not None and cached[0] == raw:
        return cached[1]
    val = env_flag(name, default)
    _flag_cache[name] = (raw, val)
    return val


def uses_gemma4_fused_rope() -> bool:
    """Whether Gemma 4's fused QK-norm/proportional-RoPE attention kernels are enabled."""
    return _cached_env_flag("HALO_GEMMA4_FUSED_ROPE", True)


def uses_gemma4_fused_router() -> bool:
    """Whether Gemma 4's fused MoE router kernels are enabled."""
    return _cached_env_flag("HALO_GEMMA4_FUSED_ROUTER", True)


def uses_gemma4_fused_norms() -> bool:
    """Whether Gemma 4's fused decoder-layer sandwich RMSNorm kernels are enabled."""
    return _cached_env_flag("HALO_GEMMA4_FUSED_NORMS", True)


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """True for a plain Tensor or Parameter (not a DTensor or tensor subclass)."""
    t = type(tensor)
    if t is nn.Parameter:
        return type(tensor.data) is torch.Tensor
    return t is torch.Tensor


def _is_fusable_param(tensor: torch.Tensor, device: torch.device) -> bool:
    return _is_plain_tensor(tensor) and tensor.device == device and tensor.dtype in _SUPPORTED_DTYPES


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or "modules_to_save" in module._modules
        or "modules_to_save" in module.__dict__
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


def gemma4_rot_half(attn: nn.Module) -> int | None:
    """Rotated half-head pairs of a Gemma 4 attention layer, or ``None`` for an unsupported geometry.

    A ``proportional`` layer rotates ``int(partial_rotary_factor * head_dim // 2)`` pairs and keeps the rest identity
    (``cos=1, sin=0``); other modes rotate all ``head_dim // 2`` pairs of HF's ``cat(freqs, freqs)`` layout.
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


def _cached_on_module(attr: str):
    """Build a module's static plan on its first call and keep it on the module as ``attr``."""

    def decorate(build):
        @functools.wraps(build)
        def plan(module: nn.Module) -> tuple:
            cached = getattr(module, attr, None)
            if cached is None:
                cached = build(module)
                setattr(module, attr, cached)
            return cached

        return plan

    return decorate


@_cached_on_module("_halo_gemma4_attn_plan")
def _attention_static_plan(attn: nn.Module) -> tuple:
    """Structural/config eligibility of a ``Gemma4TextAttention``; a reason leads an unfusable plan."""
    head_dim, rot_half, q_norm = attn.head_dim, gemma4_rot_half(attn), attn.q_norm
    unfusable = (head_dim, 0, False, False, 0.0, 0.0, 0.0, ())
    if rot_half is None:
        return (f"unsupported head_dim/rope configuration (head_dim={head_dim})", *unfusable)
    if not getattr(q_norm, "with_scale", False):
        return ("q_norm has disabled scale", *unfusable)
    if attn.is_kv_shared_layer:
        return (None, head_dim, rot_half, True, False, q_norm.eps, 0.0, 0.0, (q_norm,))
    k_norm, v_norm = attn.k_norm, attn.v_norm
    if not getattr(k_norm, "with_scale", False):
        return ("k_norm has disabled scale", *unfusable)
    if getattr(v_norm, "with_scale", True):
        return ("v_norm has unexpected scale weight", *unfusable)
    use_keqv = attn.v_proj is None and k_norm.eps == v_norm.eps
    return (None, head_dim, rot_half, False, use_keqv, q_norm.eps, k_norm.eps, v_norm.eps, (q_norm, k_norm, v_norm))


def _attention_unfusable_reason(
    attn: nn.Module, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None
) -> str | None:
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.ndim != 3:
        return _EXPECTED_FALLBACK
    if not _is_fusable_dtype(hidden_states):
        return f"dtype {hidden_states.dtype} incompatible with fused kernel or active autocast"
    if position_embeddings is None or len(position_embeddings) != 2:
        return "missing position_embeddings"
    static_reason, head_dim, _, is_kv_shared, *_, hook_mods = _attention_static_plan(attn)
    if static_reason is not None:
        return static_reason
    cos, sin = position_embeddings
    dev = hidden_states.device
    if cos.device != dev or sin.device != dev:
        return "cos/sin on different device than hidden_states"
    if cos.dtype != sin.dtype or cos.dtype != hidden_states.dtype:
        return f"mismatched cos/sin/hidden dtypes ({cos.dtype}, {sin.dtype}, {hidden_states.dtype})"
    if cos.requires_grad or sin.requires_grad:
        return "cos/sin require grad"
    batch, seq_len, _ = hidden_states.shape
    for name, table in (("cos", cos), ("sin", sin)):
        if table.shape[0] not in (1, batch) or table.shape[1:] != (seq_len, head_dim):
            return f"unexpected {name} shape {tuple(table.shape)}"
    for mod in hook_mods:
        if _has_hooks(mod):
            return "q/k/v_norm has hooks"
    if not _is_fusable_param(attn.q_norm.weight, dev):
        return "q_norm weight is not a fusable plain tensor"
    if not is_kv_shared and not _is_fusable_param(attn.k_norm.weight, dev):
        return "k_norm weight is not a fusable plain tensor"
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
    _reason, head_dim, rot_half, is_kv_shared, use_keqv, q_eps, k_eps, v_eps, _hooks = _attention_static_plan(self)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, head_dim)
    cos, sin = position_embeddings

    raw_q = self.q_proj(hidden_states).view(hidden_shape)
    query_states = gemma4_qk_norm_rope(raw_q, self.q_norm.weight, cos, sin, q_eps, rot_half)

    if is_kv_shared:
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        raw_k = self.k_proj(hidden_states).view(hidden_shape)
        if use_keqv:
            key_states, value_states = gemma4_keqv_norm_rope(raw_k, self.k_norm.weight, cos, sin, k_eps, rot_half)
        else:
            raw_v = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else raw_k
            key_states = gemma4_qk_norm_rope(raw_k, self.k_norm.weight, cos, sin, k_eps, rot_half)
            value_states = gemma4_v_norm_transpose(raw_v, v_eps)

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
    if uses_gemma4_fused_rope():
        reason = _attention_unfusable_reason(self, hidden_states, position_embeddings)
        if reason is None:
            past_kv = kwargs.pop("past_key_values", None)
            if cache is None:
                cache = past_kv
            return _fused_attention_body(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
            )
        _log_fallback("attention_rope", reason)
    return UPSTREAM_ATTENTION_FORWARD(
        self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
    )


def _router_static_reason(router: nn.Module) -> str | None:
    num_experts, top_k = router.config.num_experts, router.config.top_k_experts
    if getattr(router.norm, "with_scale", True):
        return "router.norm has unexpected scale weight"
    if num_experts <= 0 or num_experts > _MAX_FUSED_EXPERTS or not (1 <= top_k <= num_experts):
        return f"unsupported expert/top_k shape ({num_experts}, {top_k})"
    return None


@_cached_on_module("_halo_gemma4_router_plan")
def _router_static_plan(router: nn.Module) -> tuple:
    """Structural/config eligibility of a ``Gemma4TextRouter``; a reason leads an unfusable plan."""
    hidden_size, top_k = router.hidden_size, router.config.top_k_experts
    reason = _router_static_reason(router)
    if reason is not None:
        return (reason, hidden_size, top_k, 0.0, 0.0, ())
    return (None, hidden_size, top_k, router.norm.eps, router.scalar_root_size, (router, router.norm))


def _router_unfusable_reason(router: nn.Module, hidden_states: torch.Tensor) -> str | None:
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.ndim != 2:
        return _EXPECTED_FALLBACK
    if not _is_fusable_dtype(hidden_states):
        return f"dtype {hidden_states.dtype} incompatible with fused kernel or active autocast"
    static_reason, hidden_size, *_, hook_mods = _router_static_plan(router)
    if hidden_states.shape[-1] != hidden_size:
        return _EXPECTED_FALLBACK
    if static_reason is not None:
        return static_reason
    for mod in hook_mods:
        if _has_hooks(mod):
            return "router or router.norm has hooks"
    dev = hidden_states.device
    if not _is_fusable_param(router.scale, dev) or not _is_fusable_param(router.per_expert_scale, dev):
        return "router scale parameters are not fusable plain tensors"
    if router.scale.dtype != hidden_states.dtype:
        return f"router.scale dtype {router.scale.dtype} differs from hidden_states dtype {hidden_states.dtype}"
    return None


def _fused_router_body(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _reason, _hidden, top_k, eps, root_s, _hooks = _router_static_plan(self)
    scaled = gemma4_router_norm_scale(hidden_states, self.scale, root_s, eps)
    expert_scores = self.proj(scaled)
    return gemma4_router_topk_scale(expert_scores, self.per_expert_scale, top_k)


@functools.wraps(UPSTREAM_ROUTER_FORWARD)
def _gemma4_router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not uses_gemma4_fused_router():
        return UPSTREAM_ROUTER_FORWARD(self, hidden_states)
    reason = _router_unfusable_reason(self, hidden_states)
    if reason is not None:
        _log_fallback("router", reason)
        return UPSTREAM_ROUTER_FORWARD(self, hidden_states)
    return _fused_router_body(self, hidden_states)


@_cached_on_module("_halo_gemma4_norms_plan")
def _decoder_norms_static_plan(layer: nn.Module) -> tuple:
    """Structural/config eligibility of a ``Gemma4TextDecoderLayer``; a reason leads an unfusable plan."""
    if not getattr(layer, "enable_moe_block", False) or getattr(layer, "hidden_size_per_layer_input", 0):
        return (_EXPECTED_FALLBACK, 0, 0.0, 0.0, 0.0, 0, 0.0, (), ())
    router = layer.router
    hidden_size, top_k = router.hidden_size, router.config.top_k_experts
    norms = (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.pre_feedforward_layernorm_2,
        layer.post_feedforward_layernorm_1,
        layer.post_feedforward_layernorm_2,
        layer.post_feedforward_layernorm,
    )
    pre_eps, post_eps = layer.post_attention_layernorm.eps, layer.post_feedforward_layernorm.eps
    unfusable = (hidden_size, 0.0, 0.0, 0.0, top_k, 0.0, (), ())
    if hidden_size <= 0 or hidden_size > _MAX_FUSED_HIDDEN:
        return (f"unsupported hidden_size {hidden_size}", *unfusable)
    if any(not getattr(norm, "with_scale", False) for norm in norms):
        return ("decoder norm has disabled scale", *unfusable)
    if (router_reason := _router_static_reason(router)) is not None:
        return (router_reason, *unfusable)
    # norms[2:4] are the pre-FFN norms and norms[4:6] the two post-FFN branch norms.
    if any(n.eps != pre_eps for n in (*norms[2:4], router.norm)) or any(n.eps != post_eps for n in norms[4:6]):
        return ("mismatched norm epsilons across sandwich block", *unfusable)
    in_eps, root_s = layer.input_layernorm.eps, router.scalar_root_size
    return (None, hidden_size, in_eps, pre_eps, post_eps, top_k, root_s, norms, (*norms, router, router.norm))


def _decoder_norms_unfusable_reason(layer: nn.Module, hidden_states: torch.Tensor) -> str | None:
    if not hidden_states.is_cuda or hidden_states.numel() == 0 or hidden_states.ndim != 3:
        return _EXPECTED_FALLBACK
    static_reason, hidden_size, *_, norms, hook_mods = _decoder_norms_static_plan(layer)
    if static_reason is not None:
        return static_reason
    if not _is_fusable_dtype(hidden_states):
        return f"dtype {hidden_states.dtype} incompatible with fused kernel or active autocast"
    if hidden_states.shape[-1] != hidden_size:
        return f"unsupported hidden_size {hidden_states.shape[-1]}"
    for mod in hook_mods:
        if _has_hooks(mod):
            return "decoder norm or router has hooks"
    dev = hidden_states.device
    for norm in norms:
        if not _is_fusable_param(norm.weight, dev):
            return "decoder norm weight is not a fusable plain tensor"
    router = layer.router
    if not _is_fusable_param(router.scale, dev) or not _is_fusable_param(router.per_expert_scale, dev):
        return "router scale parameters are not fusable plain tensors"
    if uses_gemma4_fused_router() and router.scale.dtype != hidden_states.dtype:
        return f"router.scale dtype {router.scale.dtype} differs from hidden_states dtype {hidden_states.dtype}"
    lscale = layer.layer_scalar
    if not _is_fusable_param(lscale, dev) or lscale.numel() != 1 or lscale.requires_grad:
        return "layer_scalar is unsupported, non-scalar, or requires grad"
    return None


def _fused_decoder_layer_body(
    self,
    hidden_states: torch.Tensor,
    position_embeddings,
    attention_mask: torch.Tensor | None,
    shared_kv_states,
    position_ids: torch.LongTensor | None,
    cache,
    **kwargs,
) -> torch.Tensor:
    _reason, _hidden, in_eps, pre_eps, post_eps, top_k, root_s, _norms, _hooks = _decoder_norms_static_plan(self)
    residual = hidden_states
    h_in = gemma4_rmsnorm(hidden_states, self.input_layernorm.weight, in_eps)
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
        root_s,
        pre_eps,
    )

    # The router flag stays independent of the norms flag: off, routing runs through ``self.router``.
    if uses_gemma4_fused_router():
        expert_scores = self.router.proj(h_router)
        _, top_k_weights, top_k_index = gemma4_router_topk_scale(expert_scores, self.router.per_expert_scale, top_k)
    else:
        _, top_k_weights, top_k_index = self.router(residual_2.reshape(-1, residual_2.shape[-1]))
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
        post_eps,
    )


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
                **kwargs,
            )
        _log_fallback("decoder_norms", reason)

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
    cfg = text_config(getattr(model, "config", None))
    candidates = (
        torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None,
        next((p.dtype for p in model.parameters() if p.dtype in _SUPPORTED_DTYPES), None),
        getattr(cfg, "dtype", None),
        getattr(cfg, "torch_dtype", None),
    )
    dtypes = tuple(dict.fromkeys(d for d in candidates if isinstance(d, torch.dtype) and d in _SUPPORTED_DTYPES))
    return dtypes or (torch.bfloat16,)


def _resolve_weight_dtypes(compute_dtype: torch.dtype, *weights: torch.Tensor) -> set[torch.dtype]:
    return {compute_dtype, *(w.dtype for w in weights if w.dtype in _SUPPORTED_DTYPES)}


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

    # functools.cache warms each distinct argument set once across layers.
    if uses_gemma4_fused_rope():
        warm_rope = functools.cache(functools.partial(warm_gemma4_rope_kernels, device))
        for compute_dtype, attn in itertools.product(compute_dtypes, attns):
            rot_half = gemma4_rot_half(attn)
            if rot_half is None:
                continue
            kv_shared = attn.is_kv_shared_layer
            q_specs = ((1, attn.head_dim, rot_half, False, attn.q_norm.eps),)
            q_weights = (attn.q_norm.weight,) if kv_shared else (attn.q_norm.weight, attn.k_norm.weight)
            for w_dtype, grad in itertools.product(_resolve_weight_dtypes(compute_dtype, *q_weights), (True, False)):
                warm_rope(compute_dtype, w_dtype, q_specs, weight_requires_grad=grad)
            if not kv_shared and attn.v_proj is None and attn.k_norm.eps == attn.v_norm.eps:
                kv_specs = ((1, attn.head_dim, rot_half, True, attn.k_norm.eps),)
                k_dtypes = _resolve_weight_dtypes(compute_dtype, attn.k_norm.weight)
                for w_dtype, grad in itertools.product(k_dtypes, (True, False)):
                    warm_rope(compute_dtype, w_dtype, kv_specs, weight_requires_grad=grad)

    if uses_gemma4_fused_router():
        warm_router = functools.cache(functools.partial(warm_gemma4_router_kernels, device))
        for compute_dtype, router in itertools.product(compute_dtypes, routers):
            num_experts, top_k = router.config.num_experts, router.config.top_k_experts
            if num_experts > _MAX_FUSED_EXPERTS:
                continue
            s_dtype = router.scale.dtype if router.scale.dtype in _SUPPORTED_DTYPES else compute_dtype
            dims = (router.hidden_size, num_experts, top_k, router.norm.eps)
            p_dtypes = _resolve_weight_dtypes(compute_dtype, router.per_expert_scale)
            for p_dtype, grad in itertools.product(p_dtypes, (True, False)):
                warm_router(compute_dtype, s_dtype, p_dtype, *dims, scale_requires_grad=grad, pes_requires_grad=grad)

    if uses_gemma4_fused_norms():
        router_fused = uses_gemma4_fused_router()
        warm_norms = functools.cache(
            functools.partial(warm_gemma4_norm_kernels, device, warm_router_branch=router_fused)
        )
        for compute_dtype, layer in itertools.product(compute_dtypes, layers):
            if not getattr(layer, "enable_moe_block", False) or getattr(layer, "hidden_size_per_layer_input", 0):
                continue
            if layer.hidden_size > _MAX_FUSED_HIDDEN:
                continue
            norm, scalar = layer.input_layernorm, layer.layer_scalar
            l_dtype = scalar.dtype if scalar.dtype in _SUPPORTED_DTYPES else compute_dtype
            for w_dtype, grad in itertools.product(_resolve_weight_dtypes(compute_dtype, norm.weight), (True, False)):
                warm_norms(compute_dtype, w_dtype, l_dtype, layer.hidden_size, norm.eps, weights_require_grad=grad)


def apply_gemma4_patches() -> None:
    """Idempotently install Gemma 4's fused attention, router, and decoder-layer forwards and register warm-up."""
    for owner, forward in (
        (modeling_gemma4.Gemma4TextAttention, _gemma4_attention_forward),
        (modeling_gemma4.Gemma4TextRouter, _gemma4_router_forward),
        (modeling_gemma4.Gemma4TextDecoderLayer, _gemma4_decoder_layer_forward),
    ):
        # The marker survives the checkpointing wrapper ``patch_layer_forward`` puts around a decoder layer's forward.
        if getattr(owner.forward, "_halo_gemma4_patched", False):
            continue
        # follow_wrapped=False reads the replacement's own parameters, not the upstream ones functools.wraps exposes.
        expected = tuple(inspect.signature(forward, follow_wrapped=False).parameters)
        verify_upstream_parameters(owner.forward, expected, f"apply_gemma4_patches({owner.__name__})")
        forward._halo_gemma4_patched = True
        patch_layer_forward(owner, forward)

    register_kernel_warmup(warm_gemma4_kernels)
