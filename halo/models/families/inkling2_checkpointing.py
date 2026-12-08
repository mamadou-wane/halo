"""Memory-budgeted per-pass selective gradient checkpointing for single-GPU Inkling 2 backbones.

Inkling-2-Mini executes 48 sequential decoder-layer passes across 24 physical modules (looping layers 6..17 three
times). Keeping every pass checkpointed avoids holding activation sets across passes, at the cost of recomputing all
48 passes during backward. When single-GPU VRAM headroom allows, this module skips activation checkpointing on a
subset of passes (prioritizing high-FLOP-per-byte passes, notably full-attention passes on long sequences and cheaper
non-message passes) while preserving:

- Step-0 calibration with full checkpointing (no extra memory on first contact with a shape).
- A live free-VRAM gate via ``torch.cuda.mem_get_info`` plus a strict ceiling below both a GPU headroom reserve and
  the unoptimized base peak on large token counts (``T >= 24,576``).
- Automatic permanent fallback to full checkpointing for any shape that triggers ``torch.OutOfMemoryError`` or lacks
  headroom, without overriding ``gradient_checkpointing=False`` or explicit ``every_n_layers > 1`` policies.
- Full compatibility with Inkling 2 CUDA graph capture (plans lock once outside capture so replay/capture execute with
  zero host syncs or allocator queries).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import logging
import threading
from collections.abc import Callable

import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.families.inkling2_graph import MAX_GRAPH_TOKENS
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

INKLING2_PER_PASS_GC_ENV = "HALO_INKLING2_PER_PASS_GC"
INKLING2_RECOMPUTE_BIAS_ENV = "HALO_INKLING2_RECOMPUTE_BIAS"

_STATE_ATTR = "_halo_inkling2_per_pass_gc_state"
_MEMORY_PROBE_ATTR = "_halo_inkling2_per_pass_memory_probe"

_MAX_CACHED_PLANS = 16
# Conservative VRAM ceilings: leave ample reserve on every GPU class and keep large points below base's peak.
_LARGE_GPU_THRESHOLD_BYTES = 200 << 30
_LARGE_GPU_FRACTION = 0.80
_LARGE_GPU_MIN_RESERVE_BYTES = 32 << 30
_SMALL_GPU_FRACTION = 0.78
_SMALL_GPU_MIN_RESERVE_BYTES = 12 << 30
# Above this token count, also enforce a ceiling strictly below base's uncompacted peak (weights + 4.0 MiB/tok).
_LARGE_POINT_TOKENS = 24_576
_BASE_SLOPE_CEILING_BYTES_PER_TOKEN = 4 << 20
# Reserve room for Inkling 2 CUDA graph private pool when T <= MAX_GRAPH_TOKENS (applied identically for eager & graph).
_GRAPH_RESERVE_BYTES_PER_TOKEN = 2 << 20
# Conservative safety multiplier over analytical per-pass activation bytes for allocator alignment and fragmentation.
_PASS_BYTES_SAFETY_MULTIPLIER = 1.15

_TEXT_CLASSES = (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)
_DECODER_LAYER_CLASSES = (
    inkling2_modeling.Inkling2SlidingDecoderLayer,
    inkling2_modeling.Inkling2FullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopSlidingDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer,
    inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer,
)

# Signature: (device) -> (free_bytes, total_bytes, reserved_bytes) | None
MemoryProbe = Callable[[torch.device], tuple[int, int, int] | None]

_local = threading.local()


@dataclasses.dataclass(frozen=True)
class _PassSpec:
    pass_idx: int
    layer_idx: int
    layer: nn.Module
    is_full: bool
    has_messages: bool


@dataclasses.dataclass
class _PerPassGCState:
    calibrated_shapes: set[tuple[int, int, bool]] = dataclasses.field(default_factory=set)
    plans: dict[tuple[int, int, bool], tuple[bool, ...]] = dataclasses.field(default_factory=dict)
    plan_summaries: dict[tuple[int, int, bool], dict] = dataclasses.field(default_factory=dict)
    model_param_bytes: int | None = None
    oom_fallbacks: int = 0
    active_shape_key: tuple[int, int, bool] | None = None


@dataclasses.dataclass
class _PassContext:
    specs: tuple[_PassSpec, ...]
    keep_mask: tuple[bool, ...]
    cursor: int = 0
    current_uncheckpointed: bool = False

    def next_pass_uncheckpointed(self, layer: nn.Module) -> bool:
        idx = self.cursor
        self.cursor = idx + 1
        if idx >= len(self.specs) or self.specs[idx].layer is not layer:
            return False
        return self.keep_mask[idx]


def uses_inkling2_per_pass_gc() -> bool:
    return env_flag(INKLING2_PER_PASS_GC_ENV, True)


def uses_inkling2_recompute_bias() -> bool:
    return env_flag(INKLING2_RECOMPUTE_BIAS_ENV, True)


def _ctx_stack() -> list[_PassContext]:
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


def _active_pass_context() -> _PassContext | None:
    stack = _ctx_stack()
    return stack[-1] if stack else None


def is_current_pass_uncheckpointed() -> bool:
    """True inside a decoder-layer forward whose activation checkpointing was skipped by per-pass selection."""
    ctx = _active_pass_context()
    return bool(ctx is not None and ctx.current_uncheckpointed)


@contextlib.contextmanager
def _use_pass_context(ctx: _PassContext):
    stack = _ctx_stack()
    stack.append(ctx)
    try:
        yield ctx
    finally:
        stack.pop()


def _unwrap_text_backbone(backbone: nn.Module) -> nn.Module | None:
    if isinstance(backbone, _TEXT_CLASSES):
        return backbone
    text = getattr(backbone, "language_model", None)
    if isinstance(text, _TEXT_CLASSES):
        return text
    return None


def _get_state(text_model: nn.Module) -> _PerPassGCState:
    state = getattr(text_model, _STATE_ATTR, None)
    if state is None:
        state = _PerPassGCState()
        setattr(text_model, _STATE_ATTR, state)
    return state


def _default_memory_probe(device: torch.device) -> tuple[int, int, int] | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    reserved_bytes = torch.cuda.memory_reserved(device)
    return int(free_bytes), int(total_bytes), int(reserved_bytes)


def _has_activation_offload(layer: nn.Module) -> bool:
    fn = getattr(layer, "_gradient_checkpointing_func", None)
    seen: set[int] = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        name = f"{getattr(fn, '__qualname__', '')} {getattr(fn, '__name__', '')}".lower()
        if "offload" in name:
            return True
        fn = getattr(fn, "__wrapped__", None) or getattr(fn, "func", None)
    return False


def _has_non_plain_params(text_model: nn.Module, *, require_cuda: bool) -> bool:
    for param in text_model.parameters():
        if require_cuda and not param.is_cuda:
            return True
        raw = param.data if type(param) is nn.Parameter else param
        if type(raw) is not torch.Tensor:
            return True
    return False


def _is_fp8_moe_active(text_model: nn.Module) -> bool:
    for layer in getattr(text_model, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if getattr(mlp, "_halo_frozen_fp8_cache", None) is not None:
            return True
        if getattr(mlp, "_fp8_cache", None) is not None:
            return True
    # Also check device capability + VRAM gate when cache is lazily built on first forward.
    try:
        from halo.kernels.lowp.frozen_fp8_moe import uses_frozen_fp8_moe  # noqa: PLC0415
    except Exception:
        return False
    for layer in getattr(text_model, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        w_gu = getattr(mlp, "gate_up_proj", None)
        if w_gu is not None and w_gu.is_cuda:
            probe = torch.empty((1, w_gu.shape[1]), device=w_gu.device, dtype=w_gu.dtype)
            return bool(uses_frozen_fp8_moe(mlp, probe))
    return False


def _rel_bias_dim(text_model: nn.Module) -> int:
    for layer in getattr(text_model, "layers", ()):
        attn = getattr(layer, "self_attn", None)
        rb = getattr(attn, "relative_position_bias", None)
        proj = getattr(rb, "proj", None)
        if isinstance(proj, torch.Tensor) and proj.ndim == 2:
            return int(proj.shape[0])
    return int(getattr(text_model.config, "relative_position_bias_dim", 32))


def _compute_dtype_bytes(text_model: nn.Module, inputs_embeds: torch.Tensor | None) -> int:
    if inputs_embeds is not None:
        return int(inputs_embeds.element_size())
    embed = getattr(text_model, "embed_tokens", None)
    w = getattr(embed, "weight", None)
    if isinstance(w, torch.Tensor):
        return int(w.element_size())
    return 2


def enumerate_pass_specs(text_model: nn.Module) -> tuple[_PassSpec, ...]:
    """Enumerate every decoder-layer pass in the exact chronological execution order of ``text_model.forward``."""
    layers = list(getattr(text_model, "layers", ()))
    cfg = text_model.config
    specs: list[_PassSpec] = []

    def _add(layer_idx: int, *, has_messages: bool) -> None:
        layer = layers[layer_idx]
        is_full = getattr(layer, "attention_type", "") == "full_attention"
        specs.append(
            _PassSpec(
                pass_idx=len(specs),
                layer_idx=layer_idx,
                layer=layer,
                is_full=is_full,
                has_messages=has_messages,
            )
        )

    loop_num_passes = getattr(cfg, "loop_num_passes", None)
    loop_start = getattr(cfg, "loop_layer_index_start", None)
    loop_end = getattr(cfg, "loop_layer_index_end", None)
    if (
        isinstance(loop_num_passes, int)
        and isinstance(loop_start, int)
        and isinstance(loop_end, int)
        and loop_num_passes > 1
        and 0 <= loop_start < loop_end <= len(layers)
    ):
        for idx in range(0, loop_start):
            _add(idx, has_messages=False)
        for idx in range(loop_start, loop_end):
            _add(idx, has_messages=False)
        for _loop_idx in range(1, loop_num_passes):
            for idx in range(loop_start, loop_end):
                _add(idx, has_messages=True)
        for idx in range(loop_end, len(layers)):
            _add(idx, has_messages=False)
    else:
        for idx in range(len(layers)):
            _add(idx, has_messages=False)
    return tuple(specs)


def estimate_pass_bytes(
    tokens: int,
    config,
    spec: _PassSpec,
    *,
    dtype_bytes: int = 2,
    fp8_active: bool = False,
    recompute_bias: bool = True,
    rel_dim: int = 32,
) -> int:
    """Conservative upper bound on extra GPU memory retained when ``spec`` runs without activation checkpointing."""
    hidden = int(getattr(config, "hidden_size", 2304))
    n_heads = int(getattr(config, "num_attention_heads", 24))
    n_kv = int(getattr(config, "num_key_value_heads", n_heads))
    head_dim = int(getattr(config, "head_dim", hidden // max(1, n_heads)))
    rel_extent = int(getattr(config, "rel_extent", getattr(config, "sliding_window", 1024) or 1024))
    top_k = int(getattr(config, "num_experts_per_tok", 8))
    moe_inter = int(getattr(config, "moe_intermediate_size", getattr(config, "intermediate_size", hidden)))
    n_experts = int(getattr(config, "num_routed_experts", getattr(config, "num_experts", 128)))

    # 1. Attention saved tensors: Q, K, V, fp32 exact output, lse, sinks, plus either rel_states or full compact bias.
    bias_per_tok = n_heads * (rel_dim if recompute_bias else rel_extent) * dtype_bytes
    attn_per_tok = (
        (n_heads + 2 * n_kv) * head_dim * dtype_bytes
        + n_heads * head_dim * 4
        + n_heads * (4 + dtype_bytes)
        + bias_per_tok
    )

    # 2. Dense projections, short convolutions, norms, and gated output projection.
    qkv_in_copies = 3 if (spec.is_full or spec.has_messages) else 1
    dense_per_tok = (
        qkv_in_copies * hidden * dtype_bytes
        + (4 * n_heads + 4 * n_kv) * head_dim * dtype_bytes
        + n_heads * rel_dim * dtype_bytes
    )

    # 3. Inter-block residuals, post-convs, layernorms, and optional loop message gates (4 gates on loop passes >= 1).
    res_per_tok = hidden * (4 * dtype_bytes + 8)
    if spec.has_messages:
        res_per_tok += hidden * (6 * dtype_bytes + 16)

    # 4. MoE saved activations: gate_up, expert_out, and routing indices (plus 128-row alignment padding when FP8).
    rows_cap = tokens * top_k + (n_experts * 127 if fp8_active else 0)
    moe_bytes = rows_cap * ((2 * moe_inter + hidden) * dtype_bytes + 20)

    raw_bytes = tokens * (attn_per_tok + dense_per_tok + res_per_tok) + moe_bytes
    return int(raw_bytes * _PASS_BYTES_SAFETY_MULTIPLIER)


def estimate_pass_flops(seq_len: int, config, spec: _PassSpec) -> float:
    """Relative per-token forward recompute work of ``spec`` for greedy FLOPs-per-byte pass prioritization."""
    hidden = float(getattr(config, "hidden_size", 2304))
    n_heads = float(getattr(config, "num_attention_heads", 24))
    n_kv = float(getattr(config, "num_key_value_heads", n_heads))
    head_dim = float(getattr(config, "head_dim", hidden / max(1.0, n_heads)))
    top_k = float(getattr(config, "num_experts_per_tok", 8))
    moe_inter = float(getattr(config, "moe_intermediate_size", getattr(config, "intermediate_size", hidden)))
    window = int(getattr(config, "sliding_window", 1024) or 1024)

    # MoE + dense attention projection FLOPs per token (2 * MACs).
    moe_flops = 6.0 * top_k * hidden * moe_inter
    dense_flops = 2.0 * hidden * (3.0 * n_heads * head_dim + 2.0 * n_kv * head_dim)
    msg_flops = 6.0 * hidden * hidden * 0.25 if spec.has_messages else 0.0
    eff_ctx = float(seq_len) if spec.is_full else float(min(seq_len, window))
    # Causal average attended keys = eff_ctx / 2, QK + PV = 4 * n_heads * head_dim * attended_keys.
    attn_flops = 2.0 * n_heads * head_dim * eff_ctx
    return moe_flops + dense_flops + msg_flops + attn_flops


def select_uncheckpointed_passes(
    pass_specs: tuple[_PassSpec, ...],
    *,
    batch_size: int,
    seq_len: int,
    config,
    free_bytes: int,
    total_bytes: int,
    model_param_bytes: int,
    dtype_bytes: int = 2,
    fp8_active: bool = False,
    recompute_bias: bool = True,
    rel_dim: int = 32,
) -> tuple[tuple[bool, ...], dict]:
    """Select which passes may run uncheckpointed within live free VRAM and strict headroom/base-peak ceilings."""
    n_passes = len(pass_specs)
    tokens = batch_size * seq_len
    if n_passes == 0 or tokens <= 0 or total_bytes <= 0 or free_bytes <= 0:
        return (False,) * n_passes, {"uncheckpointed": 0, "total_passes": n_passes, "reason": "empty_or_no_vram"}

    step0_used = max(0, total_bytes - free_bytes)
    if total_bytes >= _LARGE_GPU_THRESHOLD_BYTES:
        gpu_ceiling = min(int(total_bytes * _LARGE_GPU_FRACTION), total_bytes - _LARGE_GPU_MIN_RESERVE_BYTES)
    else:
        gpu_ceiling = min(int(total_bytes * _SMALL_GPU_FRACTION), total_bytes - _SMALL_GPU_MIN_RESERVE_BYTES)

    ceiling = gpu_ceiling
    if tokens >= _LARGE_POINT_TOKENS:
        base_large_cap = model_param_bytes + tokens * _BASE_SLOPE_CEILING_BYTES_PER_TOKEN
        ceiling = min(ceiling, base_large_cap)

    graph_reserve = tokens * _GRAPH_RESERVE_BYTES_PER_TOKEN if tokens <= MAX_GRAPH_TOKENS else 0
    extra_budget = ceiling - step0_used - graph_reserve
    if extra_budget <= 0:
        return (False,) * n_passes, {
            "uncheckpointed": 0,
            "full_uncheckpointed": 0,
            "total_passes": n_passes,
            "step0_used_gib": round(step0_used / (1 << 30), 2),
            "ceiling_gib": round(ceiling / (1 << 30), 2),
            "extra_budget_gib": 0.0,
            "est_extra_gib": 0.0,
            "reason": "no_headroom",
        }

    scored: list[tuple[float, int, int, int, int]] = []
    for spec in pass_specs:
        cost = estimate_pass_bytes(
            tokens,
            config,
            spec,
            dtype_bytes=dtype_bytes,
            fp8_active=fp8_active,
            recompute_bias=recompute_bias,
            rel_dim=rel_dim,
        )
        flops = estimate_pass_flops(seq_len, config, spec)
        roi = flops / max(1, cost)
        # Highest FLOPs-per-byte first; tie-break full attention, non-message, deeper passes first.
        scored.append((roi, int(spec.is_full), int(not spec.has_messages), spec.pass_idx, cost))

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    keep = [False] * n_passes
    used_extra = 0
    for _, _, _, pass_idx, cost in scored:
        if cost > 0 and used_extra + cost <= extra_budget:
            keep[pass_idx] = True
            used_extra += cost

    keep_tuple = tuple(keep)
    full_selected = sum(1 for spec, flag in zip(pass_specs, keep_tuple, strict=True) if flag and spec.is_full)
    full_total = sum(1 for spec in pass_specs if spec.is_full)
    summary = {
        "uncheckpointed": sum(keep_tuple),
        "total_passes": n_passes,
        "full_uncheckpointed": full_selected,
        "full_total": full_total,
        "step0_used_gib": round(step0_used / (1 << 30), 2),
        "ceiling_gib": round(ceiling / (1 << 30), 2),
        "extra_budget_gib": round(extra_budget / (1 << 30), 2),
        "est_extra_gib": round(used_extra / (1 << 30), 2),
        "recompute_bias": recompute_bias,
    }
    return keep_tuple, summary


def _extract_input_shape_and_device(
    input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None
) -> tuple[int, int, torch.device] | None:
    tensor = inputs_embeds if inputs_embeds is not None else input_ids
    if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
        return None
    batch_size, seq_len = int(tensor.shape[0]), int(tensor.shape[1])
    if batch_size <= 0 or seq_len <= 0:
        return None
    return batch_size, seq_len, tensor.device


def _check_eligibility(
    text_model: nn.Module,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    cache,
    use_cache: bool | None,
) -> tuple[int, int, torch.device, MemoryProbe] | None:
    if not uses_inkling2_per_pass_gc():
        return None
    if not text_model.training or not torch.is_grad_enabled():
        return None
    if get_global_world_size() != 1:
        return None
    effective_use_cache = (
        bool(getattr(getattr(text_model, "config", None), "use_cache", False))
        if use_cache is None
        else bool(use_cache)
    )
    if cache is not None or effective_use_cache:
        return None
    extracted = _extract_input_shape_and_device(input_ids, inputs_embeds)
    if extracted is None:
        return None
    batch_size, seq_len, device = extracted
    probe: MemoryProbe | None = getattr(text_model, _MEMORY_PROBE_ATTR, None)
    require_cuda = probe is None
    if probe is None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        probe = _default_memory_probe

    layers = getattr(text_model, "layers", None)
    if not layers:
        return None
    for layer in layers:
        if not isinstance(layer, GradientCheckpointingLayer):
            return None
        # Never override gradient_checkpointing=False or explicit every_n_layers > 1 policies.
        if not getattr(layer, "gradient_checkpointing", False):
            return None
        if getattr(layer, "_compiled_call_impl", None) is not None:
            return None
        if _has_activation_offload(layer):
            return None
    if _has_non_plain_params(text_model, require_cuda=require_cuda):
        return None
    return batch_size, seq_len, device, probe


def _resolve_plan_for_step(
    text_model: nn.Module,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    probe: MemoryProbe,
    inputs_embeds: torch.Tensor | None,
    allow_plan_creation: bool,
) -> tuple[tuple[_PassSpec, ...], tuple[int, int, bool], tuple[bool, ...], bool]:
    """Return ``(pass_specs, shape_key, keep_mask, is_calibrating)`` for this step."""
    state = _get_state(text_model)
    pass_specs = enumerate_pass_specs(text_model)
    fp8_active = _is_fp8_moe_active(text_model)
    shape_key = (batch_size, seq_len, fp8_active)

    cached = state.plans.get(shape_key)
    if cached is not None and len(cached) == len(pass_specs):
        return pass_specs, shape_key, cached, False

    if shape_key not in state.calibrated_shapes:
        return pass_specs, shape_key, (False,) * len(pass_specs), True

    if not allow_plan_creation or (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        return pass_specs, shape_key, (False,) * len(pass_specs), False

    mem = probe(device)
    if mem is None:
        return pass_specs, shape_key, (False,) * len(pass_specs), False
    free_bytes, total_bytes, _reserved_bytes = mem

    if state.model_param_bytes is None:
        state.model_param_bytes = sum(p.numel() * p.element_size() for p in text_model.parameters())

    recompute_bias = uses_inkling2_recompute_bias()
    keep_mask, summary = select_uncheckpointed_passes(
        pass_specs,
        batch_size=batch_size,
        seq_len=seq_len,
        config=text_model.config,
        free_bytes=free_bytes,
        total_bytes=total_bytes,
        model_param_bytes=state.model_param_bytes,
        dtype_bytes=_compute_dtype_bytes(text_model, inputs_embeds),
        fp8_active=fp8_active,
        recompute_bias=recompute_bias,
        rel_dim=_rel_bias_dim(text_model),
    )
    if len(state.plans) >= _MAX_CACHED_PLANS:
        oldest_key = next(iter(state.plans))
        state.plans.pop(oldest_key, None)
        state.plan_summaries.pop(oldest_key, None)
    state.plans[shape_key] = keep_mask
    state.plan_summaries[shape_key] = summary
    logger.info(
        "Inkling 2 per-pass selective checkpointing for shape=(%d, %d) fp8=%s: uncheckpointing %d/%d passes "
        "(full_attn %d/%d, est +%.2f GiB, step0_used %.2f GiB, ceiling %.2f GiB, recompute_bias=%s)",
        batch_size,
        seq_len,
        fp8_active,
        summary["uncheckpointed"],
        summary["total_passes"],
        summary.get("full_uncheckpointed", 0),
        summary.get("full_total", 0),
        summary.get("est_extra_gib", 0.0),
        summary.get("step0_used_gib", 0.0),
        summary.get("ceiling_gib", 0.0),
        recompute_bias,
    )
    return pass_specs, shape_key, keep_mask, False


def prepare_per_pass_checkpointing(
    backbone: nn.Module,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    cache,
    use_cache: bool | None,
) -> None:
    """Lock the calibrated per-pass plan on step 1 before CUDA graph capture clears cache or enters sync-error mode."""
    text_model = _unwrap_text_backbone(backbone)
    if text_model is None:
        return
    eligible = _check_eligibility(text_model, input_ids, inputs_embeds, cache, use_cache)
    if eligible is None:
        return
    batch_size, seq_len, device, probe = eligible
    _resolve_plan_for_step(
        text_model,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
        probe=probe,
        inputs_embeds=inputs_embeds,
        allow_plan_creation=True,
    )


def fallback_per_pass_checkpointing_on_oom(
    backbone: nn.Module,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
) -> bool:
    """Permanently revert the active shape's plan to full checkpointing after an OOM; returns True if retryable."""
    text_model = _unwrap_text_backbone(backbone)
    if text_model is None:
        return False
    state = getattr(text_model, _STATE_ATTR, None)
    if state is None:
        return False
    shape_key = state.active_shape_key
    if shape_key is None:
        extracted = _extract_input_shape_and_device(input_ids, inputs_embeds)
        if extracted is None:
            return False
        batch_size, seq_len, _ = extracted
        shape_key = (batch_size, seq_len, _is_fp8_moe_active(text_model))
    plan = state.plans.get(shape_key)
    if plan is None or not any(plan):
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    state.plans[shape_key] = (False,) * len(plan)
    state.plan_summaries[shape_key] = {
        "uncheckpointed": 0,
        "total_passes": len(plan),
        "reason": "oom_fallback",
    }
    state.oom_fallbacks += 1
    logger.warning(
        "Inkling 2 per-pass selective checkpointing hit OOM for shape=%s (%d/%d uncheckpointed); "
        "reverting permanently to full checkpointing.",
        shape_key,
        sum(plan),
        len(plan),
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True


def _wrap_text_model_forward(text_cls: type[nn.Module]) -> None:
    if getattr(text_cls.forward, "_halo_per_pass_gc_wrapped", False):
        return
    upstream = text_cls.forward
    sig = inspect.signature(upstream)

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        bound = sig.bind_partial(self, *args, **kwargs)
        arguments = bound.arguments
        input_ids = arguments.get("input_ids")
        inputs_embeds = arguments.get("inputs_embeds")
        cache = arguments.get("cache")
        use_cache = arguments.get("use_cache")

        eligible = _check_eligibility(self, input_ids, inputs_embeds, cache, use_cache)
        if eligible is None:
            return upstream(self, *args, **kwargs)

        batch_size, seq_len, device, probe = eligible
        pass_specs, shape_key, keep_mask, is_calibrating = _resolve_plan_for_step(
            self,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            probe=probe,
            inputs_embeds=inputs_embeds,
            allow_plan_creation=True,
        )
        state = _get_state(self)
        state.active_shape_key = shape_key

        if is_calibrating:
            out = upstream(self, *args, **kwargs)
            state.calibrated_shapes.add(shape_key)
            return out

        if not any(keep_mask):
            return upstream(self, *args, **kwargs)

        pass_ctx = _PassContext(specs=pass_specs, keep_mask=keep_mask)
        try:
            with _use_pass_context(pass_ctx):
                return upstream(self, *args, **kwargs)
        except torch.OutOfMemoryError:
            if not fallback_per_pass_checkpointing_on_oom(self, input_ids, inputs_embeds):
                raise
            return upstream(self, *args, **kwargs)

    forward._halo_per_pass_gc_wrapped = True
    text_cls.forward = forward


def _wrap_decoder_layer_call(layer_cls: type[nn.Module]) -> None:
    if getattr(layer_cls, "_halo_per_pass_gc_call_wrapped", False):
        return
    base_call = layer_cls.__call__

    @functools.wraps(base_call)
    def _per_pass_gc_call(self, *args, **kwargs):
        ctx = _active_pass_context()
        if ctx is None or not self.gradient_checkpointing or not self.training or not torch.is_grad_enabled():
            return base_call(self, *args, **kwargs)
        if not ctx.next_pass_uncheckpointed(self):
            return base_call(self, *args, **kwargs)
        # Temporarily skip checkpointing for this single pass only; always restore before returning.
        self.gradient_checkpointing = False
        prev_unckpt = ctx.current_uncheckpointed
        ctx.current_uncheckpointed = True
        try:
            return base_call(self, *args, **kwargs)
        finally:
            ctx.current_uncheckpointed = prev_unckpt
            self.gradient_checkpointing = True

    layer_cls.__call__ = _per_pass_gc_call
    layer_cls._halo_per_pass_gc_call_wrapped = True


def patch_inkling2_per_pass_checkpointing() -> None:
    """Install per-pass selective checkpointing wrappers on Inkling 2 text backbones and decoder layers (idempotent)."""
    for text_cls in _TEXT_CLASSES:
        _wrap_text_model_forward(text_cls)
    for layer_cls in _DECODER_LAYER_CLASSES:
        _wrap_decoder_layer_call(layer_cls)
