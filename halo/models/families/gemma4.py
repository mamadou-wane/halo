"""Gemma 4 family patches: fused QK-norm + proportional RoPE (with shared-KV ``k_eq_v`` fusion) and fused MoE router.

Every patch preserves the upstream forward as reference and fallback (gated by ``HALO_GEMMA4_FUSED_ROPE`` and
``HALO_GEMMA4_FUSED_ROUTER``) and verifies upstream signatures at install time so transformers drift fails loudly.
"""

from __future__ import annotations

import functools
import logging

import torch
import transformers.models.gemma4.modeling_gemma4 as modeling_gemma4
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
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
_EXPECTED_FALLBACK = "off CUDA, empty or unsupported shape"
_warned_fallbacks: set[str] = set()

# Upstream forwards captured before patching, kept as reference and fallback.
UPSTREAM_ATTENTION_FORWARD = modeling_gemma4.Gemma4TextAttention.forward
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward


def uses_gemma4_fused_rope() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling."""
    return env_flag("HALO_GEMMA4_FUSED_ROPE", True)


def uses_gemma4_fused_router() -> bool:
    """Read per call so tests and A/B benchmarks toggle without reinstalling."""
    return env_flag("HALO_GEMMA4_FUSED_ROUTER", True)


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """True for a plain Tensor or Parameter (not a DTensor or tensor subclass)."""
    if hasattr(tensor, "_local_tensor"):
        return False
    return type(tensor) is torch.Tensor or (type(tensor) is nn.Parameter and type(tensor.data) is torch.Tensor)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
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
    if not getattr(q_norm, "with_scale", False) or _has_hooks(q_norm) or not _is_plain_tensor(q_norm.weight):
        return "q_norm has hooks, non-plain weight, or disabled scale"
    if not attn.is_kv_shared_layer:
        k_norm, v_norm = attn.k_norm, attn.v_norm
        if not getattr(k_norm, "with_scale", False) or _has_hooks(k_norm) or not _is_plain_tensor(k_norm.weight):
            return "k_norm has hooks, non-plain weight, or disabled scale"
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
    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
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
    if getattr(router.norm, "with_scale", True) or _has_hooks(router.norm):
        return "router.norm has hooks or unexpected scale weight"
    if not _is_plain_tensor(router.scale) or not _is_plain_tensor(router.per_expert_scale):
        return "router scale parameters are not plain tensors"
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


def _resolve_compute_dtype(model: nn.Module) -> torch.dtype:
    cfg = text_config(getattr(model, "config", None))
    for attr in ("dtype", "torch_dtype"):
        val = getattr(cfg, attr, None)
        if isinstance(val, torch.dtype) and val in _SUPPORTED_DTYPES:
            return val
    if torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        if dt in _SUPPORTED_DTYPES:
            return dt
    for param in model.parameters():
        if param.dtype in _SUPPORTED_DTYPES:
            return param.dtype
    return torch.bfloat16


def warm_gemma4_kernels(model: nn.Module) -> None:
    """Rank-local load-time Triton compilation for Gemma 4's fused attention RoPE and MoE router kernels."""
    if not torch.cuda.is_available():
        return
    attns = [m for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextAttention)]
    routers = [m for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextRouter)]
    if not attns and not routers:
        return

    device = next((p.device for p in model.parameters() if p.is_cuda), None)
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    compute_dtype = _resolve_compute_dtype(model)

    if uses_gemma4_fused_rope() and attns:
        seen_rope: set[tuple[int, int, bool, float, torch.dtype, bool]] = set()
        for attn in attns:
            rot_half = gemma4_rot_half(attn)
            if rot_half is None:
                continue
            w_dtype = attn.q_norm.weight.dtype if attn.q_norm.weight.dtype in _SUPPORTED_DTYPES else compute_dtype
            q_grad = bool(attn.q_norm.weight.requires_grad)
            q_key = (attn.head_dim, rot_half, False, attn.q_norm.eps, w_dtype, q_grad)
            if q_key not in seen_rope:
                seen_rope.add(q_key)
                warm_gemma4_rope_kernels(
                    device,
                    compute_dtype,
                    w_dtype,
                    ((1, attn.head_dim, rot_half, False, attn.q_norm.eps),),
                    weight_requires_grad=q_grad,
                )
            if not attn.is_kv_shared_layer and attn.v_proj is None and attn.k_norm.eps == attn.v_norm.eps:
                kw_dtype = attn.k_norm.weight.dtype if attn.k_norm.weight.dtype in _SUPPORTED_DTYPES else compute_dtype
                k_grad = bool(attn.k_norm.weight.requires_grad)
                kv_key = (attn.head_dim, rot_half, True, attn.k_norm.eps, kw_dtype, k_grad)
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
        seen_router: set[tuple[int, int, int, float, torch.dtype, torch.dtype, bool, bool]] = set()
        for router in routers:
            num_experts = router.config.num_experts
            top_k = router.config.top_k_experts
            if num_experts > _MAX_FUSED_EXPERTS:
                continue
            s_dtype = router.scale.dtype if router.scale.dtype in _SUPPORTED_DTYPES else compute_dtype
            p_dtype = (
                router.per_expert_scale.dtype if router.per_expert_scale.dtype in _SUPPORTED_DTYPES else compute_dtype
            )
            r_key = (
                router.hidden_size,
                num_experts,
                top_k,
                router.norm.eps,
                s_dtype,
                p_dtype,
                bool(router.scale.requires_grad),
                bool(router.per_expert_scale.requires_grad),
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
                    scale_requires_grad=bool(router.scale.requires_grad),
                    pes_requires_grad=bool(router.per_expert_scale.requires_grad),
                )


def apply_gemma4_patches() -> None:
    """Idempotently install Gemma 4's fused QK-norm/RoPE and router forwards and register their load-time warm-up."""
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

    register_kernel_warmup(warm_gemma4_kernels)
