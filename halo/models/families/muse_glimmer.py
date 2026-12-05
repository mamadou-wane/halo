"""Muse Glimmer patched forwards on CUDA: fused centered (1 + w) sandwich RMSNorms with residual adds, fused weightless
QK-norm + RoPE (and NoPE), scoped multi-projection and gated-activation LoRA fusions, and in-place bf16/fp16 logit
softcap."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerCausalLMOutputWithPast,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerRMSNorm,
    MuseGlimmerTextAttention,
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextMLP,
    MuseGlimmerTextModel,
    eager_attention_forward,
    slice_logits_to_keep,
)

from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.fused_lora import (
    fused_gated_lora_linear,
    fused_lora_multi_linear,
    uses_fused_lora,
    warm_fused_lora_kernels,
)
from halo.kernels.muse_glimmer import (
    can_fuse_muse_norm,
    can_fuse_muse_qk_norm_rope,
    fused_muse_centered_rmsnorm,
    fused_muse_logit_softcap,
    fused_muse_qk_norm_rope,
    fused_muse_sandwich,
    uses_muse_glimmer_kernels,
    warm_muse_glimmer_kernels,
)
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

UPSTREAM_DECODER_LAYER_FORWARD = MuseGlimmerTextDecoderLayer.forward
UPSTREAM_ATTENTION_FORWARD = MuseGlimmerTextAttention.forward
UPSTREAM_MLP_FORWARD = MuseGlimmerTextMLP.forward
UPSTREAM_CENTERED_NORM_FORWARD = MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_FOR_CONDITIONAL_GENERATION_FORWARD = MuseGlimmerForConditionalGeneration.forward

_LORA_FAST_DTYPES = (torch.bfloat16, torch.float16)
_NORM_FAST_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_glu_by_act_type: dict[type, GluCombine | None] = {}
_warned_fallbacks: set[tuple[str, str]] = set()


def _warn_fallback(path: str, reason: str) -> None:
    if is_global_main_process():
        warn_once(logger, _warned_fallbacks, (path, reason), "Muse Glimmer %s off: %s.", path, reason)


def _is_plain_tensor(t: object) -> bool:
    return type(t) in (torch.Tensor, nn.Parameter)


def _is_plain_centered_norm(mod: object, device: torch.device) -> bool:
    return type(mod) is MuseGlimmerTextCenteredRMSNorm and _is_plain_tensor(mod.weight) and mod.weight.device == device


def _norm_fallback_reason(x: torch.Tensor, width: int, norms: tuple[object, ...]) -> str:
    if torch.is_autocast_enabled("cuda"):
        return "CUDA autocast is active"
    if x.dtype not in _NORM_FAST_DTYPES:
        return f"input dtype is {x.dtype}"
    if x.shape[-1] != width:
        return f"input width {x.shape[-1]} != hidden_size {width}"
    if not can_fuse_muse_norm(x, width):
        return f"hidden_size={width} exceeds fused norm limit"
    if any(not _is_plain_centered_norm(n, x.device) for n in norms):
        return "norm weights are not plain tensors on input device"
    return "ineligible norm configuration"


def _extract_plain_linear(mod: object, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    if not isinstance(mod, nn.Linear) or type(mod).forward is not nn.Linear.forward:
        return None
    w, b = mod.weight, mod.bias
    if (
        _is_plain_tensor(w)
        and w.device == x.device
        and w.dtype == x.dtype
        and (b is None or (_is_plain_tensor(b) and b.device == x.device and b.dtype == x.dtype))
    ):
        return w, b
    return None


def extract_fused_lora_args(
    mod: object, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float, float] | None:
    """Return ``(base_w, base_b, lora_a, lora_b, scaling, dropout_p)`` if ``mod`` is an eligible single-adapter CUDA
    vanilla bf16/fp16 PEFT LoRA Linear, else ``None`` (logging once per reason on rank 0 when CUDA LoRA falls back)."""
    if (
        not isinstance(mod, PeftLoraLinear)
        or not uses_fused_lora()
        or mod.disable_adapters
        or mod.merged
        or not x.is_cuda
    ):
        return None
    if x.dtype not in _LORA_FAST_DTYPES:
        _warn_fallback("fused LoRA", f"input dtype is {x.dtype}")
        return None
    if torch.is_autocast_enabled("cuda"):
        _warn_fallback("fused LoRA", "CUDA autocast is active")
        return None
    active = mod.active_adapters
    if len(active) != 1:
        _warn_fallback("fused LoRA", f"{len(active)} active adapters")
        return None
    adapter = active[0]
    if adapter not in mod.lora_A or adapter in mod.lora_variant:
        _warn_fallback("fused LoRA", "unsupported LoRA adapter variant")
        return None
    base = mod.base_layer
    if not isinstance(base, nn.Linear) or type(base).forward is not nn.Linear.forward:
        _warn_fallback("fused LoRA", "base layer is not a plain nn.Linear")
        return None
    la_mod, lb_mod = mod.lora_A[adapter], mod.lora_B[adapter]
    if (
        not isinstance(la_mod, nn.Linear)
        or not isinstance(lb_mod, nn.Linear)
        or la_mod.bias is not None
        or lb_mod.bias is not None
    ):
        _warn_fallback("fused LoRA", "LoRA modules are not bias-free nn.Linear")
        return None
    bw, bb, la, lb = base.weight, base.bias, la_mod.weight, lb_mod.weight
    if la.dtype != x.dtype or lb.dtype != x.dtype:
        _warn_fallback("fused LoRA", f"adapters are {la.dtype}/{lb.dtype} for {x.dtype} input")
        return None
    if not (
        _is_plain_tensor(bw)
        and (bb is None or (_is_plain_tensor(bb) and bb.dtype == x.dtype and bb.device == x.device))
        and _is_plain_tensor(la)
        and _is_plain_tensor(lb)
        and bw.device == x.device
        and la.device == x.device
        and lb.device == x.device
        and bw.dtype == x.dtype
    ):
        _warn_fallback("fused LoRA", "base/LoRA weights are not plain tensors matching input device and dtype")
        return None
    drop_mod = mod.lora_dropout[adapter]
    if isinstance(drop_mod, nn.Identity):
        p = 0.0
    elif isinstance(drop_mod, nn.Dropout) and not drop_mod.inplace:
        p = float(drop_mod.p) if mod.training else 0.0
    else:
        _warn_fallback("fused LoRA", f"unsupported dropout module {type(drop_mod).__name__}")
        return None
    if not (0.0 <= p < 1.0):
        _warn_fallback("fused LoRA", f"dropout probability {p} out of [0, 1)")
        return None
    return bw, bb, la, lb, float(mod.scaling[adapter]), p


def _is_silu_act(act_fn: object) -> bool:
    return isinstance(act_fn, nn.SiLU) or type(act_fn).__name__ == "SiLUActivation"


def _centered_rmsnorm_forward(self: MuseGlimmerTextCenteredRMSNorm, x: torch.Tensor) -> torch.Tensor:
    if can_fuse_muse_norm(x, x.shape[-1]) and _is_plain_tensor(self.weight) and self.weight.device == x.device:
        return fused_muse_centered_rmsnorm(x, self.weight, self.eps)
    if uses_muse_glimmer_kernels() and x.is_cuda:
        _warn_fallback("centered RMSNorm", _norm_fallback_reason(x, x.shape[-1], (self,)))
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
        if uses_muse_glimmer_kernels() and hidden_states.is_cuda:
            norms = (
                self.input_layernorm,
                self.post_attention_layernorm,
                self.pre_feedforward_layernorm,
                self.post_feedforward_layernorm,
            )
            _warn_fallback("fused decoder norms", _norm_fallback_reason(hidden_states, self.hidden_size, norms))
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
        if uses_muse_glimmer_kernels() and hidden_states.is_cuda:
            if torch.is_autocast_enabled("cuda"):
                reason = "CUDA autocast is active"
            elif hidden_states.ndim != 3:
                reason = f"hidden_states rank is {hidden_states.ndim}"
            elif not can_fuse_muse_qk_norm_rope(hidden_states, self.head_dim):
                reason = f"dtype={hidden_states.dtype}, head_dim={self.head_dim}"
            elif not (isinstance(self.qk_norm, MuseGlimmerRMSNorm) and not self.qk_norm.with_scale):
                reason = "qk_norm is not weightless MuseGlimmerRMSNorm"
            else:
                reason = "incompatible RoPE cos/sin shape or device"
            _warn_fallback("fused QK-norm/RoPE", reason)
        return UPSTREAM_ATTENTION_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    input_shape = hidden_states.shape[:-1]
    qa = extract_fused_lora_args(self.q_proj, hidden_states)
    ka = extract_fused_lora_args(self.k_proj, hidden_states)
    va = extract_fused_lora_args(self.v_proj, hidden_states)
    if qa is not None and ka is not None and va is not None and qa[5] == ka[5] == va[5]:
        ga = _extract_plain_linear(self.gate_proj, hidden_states)
        outs = fused_lora_multi_linear(hidden_states, (qa[:5], ka[:5], va[:5]), qa[5], extra=ga)
        q_raw, k_raw, v_raw = outs[0], outs[1], outs[2]
        gate = outs[3] if ga is not None else self.gate_proj(hidden_states)
    else:
        if qa is not None or ka is not None or va is not None:
            _warn_fallback("fused QKV LoRA", "partially adapted Q/K/V or mismatched dropout probabilities")
        q_raw = self.q_proj(hidden_states)
        k_raw = self.k_proj(hidden_states)
        v_raw = self.v_proj(hidden_states)
        gate = self.gate_proj(hidden_states)
    value_states = v_raw.view(*input_shape, -1, self.head_dim).transpose(1, 2)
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
    attn_output = attn_output.reshape(*input_shape, -1)
    oa = extract_fused_lora_args(self.o_proj, attn_output)
    if oa is not None and gate.shape == attn_output.shape and gate.dtype == attn_output.dtype:
        return fused_gated_lora_linear(gate, attn_output, *oa, is_swiglu=False), attn_weights
    if oa is not None:
        _warn_fallback("fused attention-gate LoRA", "gate shape/dtype differs from attention output")
    attn_output = attn_output.contiguous() * torch.sigmoid(gate)
    return self.o_proj(attn_output), attn_weights


def _mlp_forward(self: MuseGlimmerTextMLP, x: torch.Tensor) -> torch.Tensor:
    if uses_muse_glimmer_kernels() and x.is_cuda and not torch.is_autocast_enabled("cuda"):
        ga = extract_fused_lora_args(self.gate_proj, x)
        ua = extract_fused_lora_args(self.up_proj, x)
        if ga is not None and ua is not None and ga[5] == ua[5]:
            gate, up = fused_lora_multi_linear(x, (ga[:5], ua[:5]), ga[5])
        else:
            if ga is not None or ua is not None:
                _warn_fallback("fused MLP gate/up LoRA", "partially adapted gate/up or mismatched dropout")
            gate, up = self.gate_proj(x), self.up_proj(x)
        if _is_silu_act(self.act_fn):
            da = extract_fused_lora_args(self.down_proj, gate)
            if da is not None and gate.shape == up.shape and gate.dtype == up.dtype:
                return fused_gated_lora_linear(gate, up, *da, is_swiglu=True)
            if da is not None:
                _warn_fallback("fused SwiGLU LoRA", "gate and up shapes or dtypes differ")
        act_type = type(self.act_fn)
        combine = _glu_by_act_type.get(act_type)
        if act_type not in _glu_by_act_type:
            combine = resolve_fused_glu_mul(self.act_fn)
            _glu_by_act_type[act_type] = combine
        if combine is not None:
            return self.down_proj(combine(gate, up))
        return self.down_proj(self.act_fn(gate) * up)
    if uses_muse_glimmer_kernels() and x.is_cuda:
        _warn_fallback("fused MLP", "CUDA autocast is active")
    return UPSTREAM_MLP_FORWARD(self, x)


def _for_conditional_generation_forward(
    self: MuseGlimmerForConditionalGeneration,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs: dict | None = None,
    **kwargs,
):
    if cache is None and "past_key_values" in kwargs:
        cache = kwargs.pop("past_key_values")
    return_dict = kwargs.get("return_dict")
    use_rd = getattr(self.config, "return_dict", True) if return_dict is None else return_dict
    tc = self.config.text_config
    mult = getattr(tc, "output_multiplier", None)
    cap = getattr(tc, "final_logit_softcapping", None)
    if not (
        uses_muse_glimmer_kernels()
        and use_rd
        and mult is not None
        and cap is not None
        and cap > 0
        and not torch.is_autocast_enabled("cuda")
    ):
        if uses_muse_glimmer_kernels() and torch.is_autocast_enabled("cuda"):
            _warn_fallback("fused logit softcap", "CUDA autocast is active")
        return UPSTREAM_FOR_CONDITIONAL_GENERATION_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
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
    kwargs.pop("return_dict", None)
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )
    hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
    logits = self.lm_head(hidden_states)
    # Limit in-place softcap to bf16/fp16: Liger CE mutates fp32 logits in place, which would overwrite saved `y`.
    if logits.is_cuda and logits.dtype in _LORA_FAST_DTYPES:
        logits = fused_muse_logit_softcap(logits, mult, cap, inplace=not logits.is_leaf)
    else:
        if logits.is_cuda:
            _warn_fallback("fused logit softcap", f"logits are {logits.dtype} (requires bf16/fp16)")
        logits = torch.tanh((logits * mult) / cap) * cap
    loss = self.loss_function(logits, labels, tc.vocab_size, **kwargs) if labels is not None else None
    return MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )


def _warm_muse_glimmer_model(model: nn.Module) -> None:
    text_model = next((m for m in model.modules() if isinstance(m, MuseGlimmerTextModel)), None)
    if text_model is None or not uses_muse_glimmer_kernels():
        return
    cfg = text_model.config
    sample = next((p for p in text_model.parameters() if p.device.type == "cuda"), None)
    if sample is None:
        return
    device, dtype = sample.device, sample.dtype
    warm_dtypes = (torch.float32, torch.bfloat16) if dtype == torch.float32 else (dtype,)
    thetas = getattr(cfg, "layer_rope_theta", None) or [1.0]
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    for dt in warm_dtypes:
        warm_muse_glimmer_kernels(
            device=device,
            dtype=dt,
            hidden_size=cfg.hidden_size,
            head_dim=head_dim,
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            has_rope=any(bool(t) for t in thetas),
            has_nope=any(not bool(t) for t in thetas),
        )
        if getattr(cfg, "intermediate_size", 0) > 0:
            g = torch.randn((2, cfg.intermediate_size), device=device, dtype=dt, requires_grad=True)
            u = torch.randn((2, cfg.intermediate_size), device=device, dtype=dt, requires_grad=True)
            GluCombine.silu()(g, u).sum().backward()
        if dt in _LORA_FAST_DTYPES:
            warm_fused_lora_kernels(device=device, dtype=dt)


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
    verify_upstream_parameters(
        MuseGlimmerForConditionalGeneration.forward,
        (
            "self",
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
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
        "_for_conditional_generation_forward",
    )
    _decoder_layer_forward._muse_glimmer_patched = True  # type: ignore[attr-defined]
    patch_layer_forward(MuseGlimmerTextDecoderLayer, _decoder_layer_forward)
    patch_layer_forward(MuseGlimmerTextAttention, _attention_forward)
    patch_layer_forward(MuseGlimmerTextMLP, _mlp_forward)
    patch_layer_forward(MuseGlimmerTextCenteredRMSNorm, _centered_rmsnorm_forward)
    patch_layer_forward(MuseGlimmerForConditionalGeneration, _for_conditional_generation_forward)
    register_kernel_warmup(_warm_muse_glimmer_model)
    MuseGlimmerTextDecoderLayer.forward._muse_glimmer_patched = True  # type: ignore[attr-defined]
