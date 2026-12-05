"""Muse Glimmer patched forwards on CUDA: fused centered (1 + w) sandwich RMSNorms with residual adds, fused weightless
QK-norm + RoPE (and NoPE), and upstream fused SwiGLU MLP."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextAttention,
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextMLP,
    MuseGlimmerTextModel,
    eager_attention_forward,
)

from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.muse_glimmer import (
    can_fuse_muse_norm,
    can_fuse_muse_qk_norm_rope,
    fused_muse_centered_rmsnorm,
    fused_muse_qk_norm_rope,
    fused_muse_sandwich,
    uses_muse_glimmer_kernels,
    warm_muse_glimmer_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

UPSTREAM_DECODER_LAYER_FORWARD = MuseGlimmerTextDecoderLayer.forward
UPSTREAM_ATTENTION_FORWARD = MuseGlimmerTextAttention.forward
UPSTREAM_MLP_FORWARD = MuseGlimmerTextMLP.forward
UPSTREAM_CENTERED_NORM_FORWARD = MuseGlimmerTextCenteredRMSNorm.forward

_glu_by_act_type: dict[type, GluCombine | None] = {}


def _is_plain_tensor(t: object) -> bool:
    return type(t) in (torch.Tensor, nn.Parameter)


def _is_plain_centered_norm(mod: object, device: torch.device) -> bool:
    return type(mod) is MuseGlimmerTextCenteredRMSNorm and _is_plain_tensor(mod.weight) and mod.weight.device == device


def _centered_rmsnorm_forward(self: MuseGlimmerTextCenteredRMSNorm, x: torch.Tensor) -> torch.Tensor:
    if can_fuse_muse_norm(x, x.shape[-1]) and _is_plain_tensor(self.weight) and self.weight.device == x.device:
        return fused_muse_centered_rmsnorm(x, self.weight, self.eps)
    return UPSTREAM_CENTERED_NORM_FORWARD(self, x)


def _decoder_layer_forward(
    self: MuseGlimmerTextDecoderLayer,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
    dev = hidden_states.device
    if not (
        can_fuse_muse_norm(hidden_states, self.hidden_size)
        and hidden_states.shape[-1] == self.hidden_size
        and _is_plain_centered_norm(self.input_layernorm, dev)
        and _is_plain_centered_norm(self.post_attention_layernorm, dev)
        and _is_plain_centered_norm(self.pre_feedforward_layernorm, dev)
        and _is_plain_centered_norm(self.post_feedforward_layernorm, dev)
    ):
        return UPSTREAM_DECODER_LAYER_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
    residual = hidden_states
    hidden_states = fused_muse_centered_rmsnorm(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    residual, hidden_states = fused_muse_sandwich(
        residual,
        hidden_states,
        self.post_attention_layernorm.weight,
        self.pre_feedforward_layernorm.weight,
        self.post_attention_layernorm.eps,
        self.pre_feedforward_layernorm.eps,
    )
    hidden_states = self.mlp(hidden_states)
    return fused_muse_centered_rmsnorm(
        hidden_states, self.post_feedforward_layernorm.weight, self.post_feedforward_layernorm.eps, residual=residual
    )


def _attention_forward(
    self: MuseGlimmerTextAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    rope_ok = cos is None or (
        sin is not None
        and cos.is_cuda
        and sin.is_cuda
        and cos.ndim == 3
        and cos.shape[-1] == self.head_dim
        and sin.shape == cos.shape
    )
    if not (
        hidden_states.ndim == 3
        and can_fuse_muse_qk_norm_rope(hidden_states, self.head_dim)
        and isinstance(self.qk_norm, MuseGlimmerRMSNorm)
        and not self.qk_norm.with_scale
        and rope_ok
    ):
        return UPSTREAM_ATTENTION_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    input_shape = hidden_states.shape[:-1]
    q_raw = self.q_proj(hidden_states)
    k_raw = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states).view(*input_shape, -1, self.head_dim).transpose(1, 2)
    query_states, key_states = fused_muse_qk_norm_rope(
        q_raw, k_raw, cos, sin, self.head_dim, self.qk_norm.eps, self.qk_scale_factor
    )
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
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
    attn_output = attn_output * torch.sigmoid(self.gate_proj(hidden_states))
    return self.o_proj(attn_output), attn_weights


def _mlp_forward(self: MuseGlimmerTextMLP, x: torch.Tensor) -> torch.Tensor:
    if uses_muse_glimmer_kernels() and x.is_cuda:
        act_type = type(self.act_fn)
        combine = _glu_by_act_type.get(act_type)
        if act_type not in _glu_by_act_type:
            combine = resolve_fused_glu_mul(self.act_fn)
            _glu_by_act_type[act_type] = combine
        if combine is not None:
            return self.down_proj(combine(self.gate_proj(x), self.up_proj(x)))
    return UPSTREAM_MLP_FORWARD(self, x)


def _warm_muse_glimmer_model(model: nn.Module) -> None:
    text_model = next((m for m in model.modules() if isinstance(m, MuseGlimmerTextModel)), None)
    if text_model is None or not uses_muse_glimmer_kernels():
        return
    cfg = text_model.config
    sample = next((p for p in text_model.parameters() if p.device.type == "cuda"), None)
    if sample is None:
        return
    device, dtype = sample.device, sample.dtype
    thetas = getattr(cfg, "layer_rope_theta", None) or [1.0]
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    warm_muse_glimmer_kernels(
        device=device,
        dtype=dtype,
        hidden_size=cfg.hidden_size,
        head_dim=head_dim,
        num_q_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        has_rope=any(bool(t) for t in thetas),
        has_nope=any(not bool(t) for t in thetas),
    )
    if getattr(cfg, "intermediate_size", 0) > 0:
        g = torch.randn((2, cfg.intermediate_size), device=device, dtype=dtype, requires_grad=True)
        u = torch.randn((2, cfg.intermediate_size), device=device, dtype=dtype, requires_grad=True)
        GluCombine.silu()(g, u).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Installs Muse Glimmer's fused Triton forwards and registers their warm-up."""
    if getattr(MuseGlimmerTextDecoderLayer.forward, "_muse_glimmer_patched", False):
        return
    verify_upstream_parameters(
        MuseGlimmerTextDecoderLayer.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "_decoder_layer_forward",
    )
    verify_upstream_parameters(
        MuseGlimmerTextAttention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_attention_forward",
    )
    verify_upstream_parameters(MuseGlimmerTextMLP.forward, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(MuseGlimmerTextCenteredRMSNorm.forward, ("self", "x"), "_centered_rmsnorm_forward")
    _decoder_layer_forward._muse_glimmer_patched = True  # type: ignore[attr-defined]
    patch_layer_forward(MuseGlimmerTextDecoderLayer, _decoder_layer_forward)
    patch_layer_forward(MuseGlimmerTextAttention, _attention_forward)
    patch_layer_forward(MuseGlimmerTextMLP, _mlp_forward)
    patch_layer_forward(MuseGlimmerTextCenteredRMSNorm, _centered_rmsnorm_forward)
    register_kernel_warmup(_warm_muse_glimmer_model)
    MuseGlimmerTextDecoderLayer.forward._muse_glimmer_patched = True  # type: ignore[attr-defined]
