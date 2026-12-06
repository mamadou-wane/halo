"""Short-sequence CUDA graph capture for single-GPU Inkling 2 text backbones."""

from __future__ import annotations

import dataclasses
import logging
from collections import OrderedDict

import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, clear_row_masks
from halo.models.moe.balancing import BALANCING_BIASES_ATTR, NATIVE_BALANCING_BIAS_ADOPTED_ATTR
from halo.models.segment_markers import cached_positions_restart, set_positions_restart
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

INKLING2_CUDA_GRAPH_ENV = "HALO_INKLING2_CUDA_GRAPH"
MAX_GRAPH_TOKENS = 4096
MAX_CACHED_GRAPHS = 2
MAX_CAPTURES_PER_BACKBONE = 4
_GRAPH_STATE_ATTR = "_halo_inkling2_graph_state"

_TEXT_CLASSES = (
    inkling2_modeling.Inkling2TextModel,
    inkling2_loop_modeling.Inkling2LoopTextModel,
)
_COMPOSITE_OUT = {
    inkling2_modeling.Inkling2Model: inkling2_modeling.Inkling2ModelOutputWithPast,
    inkling2_loop_modeling.Inkling2LoopModel: inkling2_loop_modeling.Inkling2LoopModelOutputWithPast,
}
_FORBIDDEN_INPUTS = (
    "inputs_embeds",
    "cache",
    "use_cache",
    "pixel_values",
    "image_grid_thw",
    "mm_encoder_outputs",
)
_ALLOWED_NAMED = frozenset({"input_ids", "attention_mask", "position_ids", *_FORBIDDEN_INPUTS})
_OUTPUT_CONTRACT = (
    ("output_attentions", "output_attentions", False),
    ("output_hidden_states", "output_hidden_states", False),
    ("output_router_logits", "output_router_logits", False),
    ("return_dict", "return_dict", True),
)
_OUTPUT_KEYS = frozenset(name for name, _, _ in _OUTPUT_CONTRACT)


@dataclasses.dataclass(frozen=True)
class _PreparedGraphCall:
    composite: nn.Module | None
    text: nn.Module
    output_cls: type
    input_ids: torch.Tensor
    position_ids: torch.Tensor | None
    key: tuple
    restarts: bool


@dataclasses.dataclass(frozen=True)
class _ModuleSnapshot:
    module: nn.Module
    allow_input_req_grad: bool
    num_children: int


@dataclasses.dataclass(frozen=True)
class _ParamSlot:
    module: nn.Module
    name: str
    param: nn.Parameter
    data_ptr: int
    requires_grad: bool
    frozen_version: int


@dataclasses.dataclass(frozen=True)
class _BufferSlot:
    module: nn.Module
    name: str
    tensor: torch.Tensor
    data_ptr: int


@dataclasses.dataclass(frozen=True)
class _BackbonePlan:
    trainable: tuple[nn.Parameter, ...]
    modules: tuple[_ModuleSnapshot, ...]
    param_slots: tuple[_ParamSlot, ...]
    buffer_slots: tuple[_BufferSlot, ...]


@dataclasses.dataclass
class _GraphEntry:
    composite: nn.Module | None
    trainable: tuple[nn.Parameter, ...]
    modules: tuple[_ModuleSnapshot, ...]
    param_slots: tuple[_ParamSlot, ...]
    buffer_slots: tuple[_BufferSlot, ...]
    static_ids: torch.Tensor
    static_pos: torch.Tensor
    static_out: torch.Tensor
    static_grad_out: torch.Tensor
    static_grads: tuple[torch.Tensor, ...]
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    in_flight: bool = False
    replays: int = 0


@dataclasses.dataclass
class _GraphState:
    last_key: tuple | None = None
    cache: OrderedDict[tuple, _GraphEntry] = dataclasses.field(default_factory=OrderedDict)
    failed_keys: set[tuple] = dataclasses.field(default_factory=set)
    captures: int = 0


class _InFlightToken:
    """Tracks one forward awaiting its backward; also releases on GC if the loss is discarded."""

    __slots__ = ("_active", "_entry")

    def __init__(self, entry: _GraphEntry) -> None:
        self._entry = entry
        self._active = True
        entry.in_flight = True

    def release(self) -> None:
        if self._active:
            self._active = False
            self._entry.in_flight = False

    def __del__(self) -> None:
        self.release()


def uses_inkling2_cuda_graph() -> bool:
    return env_flag(INKLING2_CUDA_GRAPH_ENV, True)


def _is_present(value: object) -> bool:
    return value is not None and (isinstance(value, torch.Tensor) or bool(value))


def _is_plain_cuda_tensor(tensor: torch.Tensor | None, device: torch.device | None = None) -> bool:
    if tensor is None or not tensor.is_cuda:
        return False
    if device is not None and tensor.device != device:
        return False
    raw = tensor.data if type(tensor) is nn.Parameter else tensor
    return type(raw) is torch.Tensor


def _has_module_hooks(module: nn.Module, *, allow_input_req_grad: bool = False) -> bool:
    fwd_hooks = module._forward_hooks.values()
    if allow_input_req_grad:
        # PEFT + gradient checkpointing installs ``make_inputs_require_grads`` on embed_tokens; it only flips
        # requires_grad on the embedding output and captures cleanly, while arbitrary hooks may carry host side effects.
        has_fwd = any(getattr(hook, "__name__", "") != "make_inputs_require_grads" for hook in fwd_hooks)
    else:
        has_fwd = bool(fwd_hooks)
    return bool(has_fwd or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks)


def _has_param_hooks(param: nn.Parameter) -> bool:
    # Parameter hooks run on AccumulateGrad during capture warmup and replay, which would execute them twice.
    return bool(param._backward_hooks or getattr(param, "_post_accumulate_grad_hooks", None))


def _outputs_match_graph_contract(backbone: nn.Module, text: nn.Module, kwargs: dict) -> bool:
    if any(key not in _OUTPUT_KEYS for key in kwargs):
        return False
    configs = [cfg for cfg in (getattr(text, "config", None), getattr(backbone, "config", None)) if cfg is not None]
    for key, config_attr, required in _OUTPUT_CONTRACT:
        value = kwargs.get(key)
        if value is None:
            if any(bool(getattr(cfg, config_attr, required)) != required for cfg in configs):
                return False
        elif bool(value) != required:
            return False
    return True


def _resolve_text_backbone(backbone: nn.Module) -> tuple[nn.Module | None, nn.Module, type] | None:
    if isinstance(backbone, _TEXT_CLASSES):
        return None, backbone, MoeModelOutputWithPast
    output_cls = _COMPOSITE_OUT.get(type(backbone))
    if output_cls is None or _has_module_hooks(backbone):
        return None
    text = getattr(backbone, "language_model", None)
    if not isinstance(text, _TEXT_CLASSES):
        return None
    if text.get_input_embeddings() is not backbone.get_input_embeddings():
        return None
    return backbone, text, output_cls


def _prepare_graph_call(backbone: nn.Module, named: dict, backbone_kwargs: dict) -> _PreparedGraphCall | None:
    if not uses_inkling2_cuda_graph():
        return None
    if not backbone.training or not torch.is_grad_enabled() or get_global_world_size() != 1:
        return None
    autocast_enabled = torch.is_autocast_enabled("cuda")
    if autocast_enabled and torch.is_autocast_cache_enabled():
        # PyTorch's autocast cast-cache tensors are freed on autocast exit and would dangle inside a captured graph.
        return None
    if not set(named).issubset(_ALLOWED_NAMED):
        return None
    if any(_is_present(named.get(name)) for name in _FORBIDDEN_INPUTS):
        return None
    resolved = _resolve_text_backbone(backbone)
    if resolved is None:
        return None
    composite, text, output_cls = resolved
    if not _outputs_match_graph_contract(backbone, text, backbone_kwargs):
        return None
    input_ids = named.get("input_ids")
    if not _is_plain_cuda_tensor(input_ids) or input_ids.ndim != 2:
        return None
    if not (0 < input_ids.numel() <= MAX_GRAPH_TOKENS):
        return None
    batch_size, seq_len = input_ids.shape
    attention_mask = named.get("attention_mask")
    if attention_mask is not None:
        if not _is_plain_cuda_tensor(attention_mask, input_ids.device) or attention_mask.shape != (
            batch_size,
            seq_len,
        ):
            return None
        if not bool(attention_mask.bool().all().item()):
            return None
    position_ids = named.get("position_ids")
    pos_key: tuple[tuple[int, ...] | None, torch.dtype | None, bool] = (None, None, False)
    restarts = False
    if position_ids is not None:
        if not _is_plain_cuda_tensor(position_ids, input_ids.device) or position_ids.ndim != 2:
            return None
        if position_ids.shape[1] != seq_len or position_ids.shape[0] not in (1, batch_size):
            return None
        restarts = cached_positions_restart(position_ids)
        if restarts and (batch_size != 1 or position_ids.shape[0] != 1):
            return None
        pos_key = (tuple(position_ids.shape), position_ids.dtype, restarts)
    autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else None
    key = ((batch_size, seq_len), input_ids.dtype, pos_key, (autocast_enabled, autocast_dtype))
    return _PreparedGraphCall(
        composite=composite,
        text=text,
        output_cls=output_cls,
        input_ids=input_ids,
        position_ids=position_ids,
        key=key,
        restarts=restarts,
    )


def _find_backbone_plan(text: nn.Module, device: torch.device) -> _BackbonePlan | None:
    if getattr(getattr(text, "config", None), "_attn_implementation", None) != INKLING2_RELATIVE_FLEX:
        return None
    embed = text.get_input_embeddings()
    modules: list[_ModuleSnapshot] = []
    param_slots: list[_ParamSlot] = []
    buffer_slots: list[_BufferSlot] = []
    trainable: list[nn.Parameter] = []
    seen_params: set[int] = set()
    for module in text.modules():
        allow_input_req_grad = module is embed
        if _has_module_hooks(module, allow_input_req_grad=allow_input_req_grad):
            return None
        if isinstance(module, nn.Dropout) and module.p > 0.0:
            return None
        if getattr(module, "ep_size", 1) != 1:
            return None
        if hasattr(module, "_use_grouped_mm") and not module._use_grouped_mm:
            return None
        if getattr(module, BALANCING_BIASES_ATTR, None) is not None:
            # Bias-update balancing records expert counts inside forward; warmup passes would double-count them.
            return None
        modules.append(_ModuleSnapshot(module, allow_input_req_grad, len(module._modules)))
        for name, param in module._parameters.items():
            if param is None:
                continue
            if not _is_plain_cuda_tensor(param, device) or not param.is_leaf or _has_param_hooks(param):
                return None
            param_slots.append(
                _ParamSlot(
                    module=module,
                    name=name,
                    param=param,
                    data_ptr=param.data_ptr(),
                    requires_grad=param.requires_grad,
                    frozen_version=0 if param.requires_grad else param._version,
                )
            )
            param_id = id(param)
            if param.requires_grad and param_id not in seen_params:
                seen_params.add(param_id)
                trainable.append(param)
        for name, buf in module._buffers.items():
            if buf is None:
                continue
            if not _is_plain_cuda_tensor(buf, device):
                return None
            buffer_slots.append(_BufferSlot(module=module, name=name, tensor=buf, data_ptr=buf.data_ptr()))
    if not trainable:
        return None
    return _BackbonePlan(
        trainable=tuple(trainable),
        modules=tuple(modules),
        param_slots=tuple(param_slots),
        buffer_slots=tuple(buffer_slots),
    )


def _entry_valid(entry: _GraphEntry) -> bool:
    if entry.composite is not None and _has_module_hooks(entry.composite):
        return False
    for snap in entry.modules:
        mod = snap.module
        if _has_module_hooks(mod, allow_input_req_grad=snap.allow_input_req_grad):
            return False
        if len(mod._modules) != snap.num_children:
            return False
        if BALANCING_BIASES_ATTR in mod.__dict__ or NATIVE_BALANCING_BIAS_ADOPTED_ATTR in mod.__dict__:
            return False
    for slot in entry.param_slots:
        param = slot.param
        if slot.module._parameters.get(slot.name) is not param:
            return False
        if param.data_ptr() != slot.data_ptr or param.requires_grad != slot.requires_grad:
            return False
        if not slot.requires_grad and param._version != slot.frozen_version:
            return False
        if _has_param_hooks(param):
            return False
    for bslot in entry.buffer_slots:
        if bslot.module._buffers.get(bslot.name) is not bslot.tensor or bslot.tensor.data_ptr() != bslot.data_ptr:
            return False
    return True


def _reset_entry(entry: _GraphEntry) -> None:
    entry.fwd_graph.reset()
    entry.bwd_graph.reset()


def _build_static_pos(input_ids: torch.Tensor, position_ids: torch.Tensor | None, restarts: bool) -> torch.Tensor:
    if position_ids is not None:
        static_pos = position_ids.clone()
    else:
        static_pos = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long).unsqueeze(0)
    # Pre-seed the restart cache so short convolutions never run positions_restart()'s host sync during capture.
    set_positions_restart(static_pos, restarts)
    return static_pos


class _GraphedBackbone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, entry: _GraphEntry, input_ids: torch.Tensor, position_ids: torch.Tensor | None, *trainable):
        # ``*trainable`` is passed solely so autograd marks the output requires_grad and routes backward here.
        entry.static_ids.copy_(input_ids)
        if position_ids is not None:
            entry.static_pos.copy_(position_ids)
        token = _InFlightToken(entry)
        try:
            entry.fwd_graph.replay()
        except BaseException:
            token.release()
            raise
        entry.replays += 1
        ctx.entry = entry
        ctx.token = token
        # Clone because the next forward replay overwrites entry.static_out in place.
        return entry.static_out.clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        entry: _GraphEntry = ctx.entry
        try:
            entry.static_grad_out.copy_(grad_out)
            # Seed static_grads with live p.grad before replay so AccumulateGrad inside bwd_graph
            # accumulates each looped-layer contribution in the exact same order as eager.
            dst_existing: list[torch.Tensor] = []
            src_existing: list[torch.Tensor] = []
            zero_targets: list[torch.Tensor] = []
            none_pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
            for param, static_grad in zip(entry.trainable, entry.static_grads, strict=True):
                if param.grad is None:
                    zero_targets.append(static_grad)
                    none_pairs.append((param, static_grad))
                else:
                    dst_existing.append(static_grad)
                    src_existing.append(param.grad)
            if src_existing:
                torch._foreach_copy_(dst_existing, src_existing)
            if zero_targets:
                torch._foreach_zero_(zero_targets)
            entry.bwd_graph.replay()
            if src_existing:
                torch._foreach_copy_(src_existing, dst_existing)
            for param, static_grad in none_pairs:
                # Clone because the next backward replay overwrites static_grad in place.
                param.grad = static_grad.clone()
        finally:
            ctx.token.release()
        return (None, None, None, *(None for _ in entry.trainable))


def _capture_entry(prepared: _PreparedGraphCall, plan: _BackbonePlan) -> _GraphEntry:
    device = prepared.input_ids.device
    orig_stream = torch.cuda.current_stream(device)
    saved_grads = [param.grad for param in plan.trainable]
    static_ids = prepared.input_ids.clone()
    static_pos = _build_static_pos(prepared.input_ids, prepared.position_ids, prepared.restarts)
    static_grads = tuple(torch.zeros_like(param) for param in plan.trainable)
    side_stream = torch.cuda.Stream(device=device)
    static_grad_out: torch.Tensor | None = None
    try:
        side_stream.wait_stream(orig_stream)
        with torch.cuda.stream(side_stream):
            # Point p.grad at static_grads so captured AccumulateGrad kernels add directly into graph-owned buffers.
            for param, static_grad in zip(plan.trainable, static_grads, strict=True):
                param.grad = static_grad
            for _ in range(2):
                # Clear cached row masks before every forward so build_row_mask runs on GPU inside the graph.
                clear_row_masks(static_pos)
                warm_out = prepared.text(
                    input_ids=static_ids,
                    attention_mask=None,
                    position_ids=static_pos,
                    use_cache=False,
                ).last_hidden_state
                if static_grad_out is None:
                    static_grad_out = torch.zeros_like(warm_out)
                torch._foreach_zero_(static_grads)
                warm_out.backward(static_grad_out)
                del warm_out
        orig_stream.wait_stream(side_stream)
        assert static_grad_out is not None
        clear_row_masks(static_pos)
        pool = torch.cuda.graphs.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        # thread_local keeps DataLoader pin-memory host allocations on background threads from invalidating capture.
        with torch.cuda.graph(fwd_graph, pool=pool, stream=side_stream, capture_error_mode="thread_local"):
            static_out = prepared.text(
                input_ids=static_ids,
                attention_mask=None,
                position_ids=static_pos,
                use_cache=False,
            ).last_hidden_state
        with torch.cuda.graph(bwd_graph, pool=pool, stream=side_stream, capture_error_mode="thread_local"):
            static_out.backward(static_grad_out)
        clear_row_masks(static_pos)
    finally:
        # torch.cuda.graph.__exit__ may leave side_stream current if capture_end raises on an invalid capture.
        torch.cuda.set_stream(orig_stream)
        for param, saved_grad in zip(plan.trainable, saved_grads, strict=True):
            param.grad = saved_grad
    return _GraphEntry(
        composite=prepared.composite,
        trainable=plan.trainable,
        modules=plan.modules,
        param_slots=plan.param_slots,
        buffer_slots=plan.buffer_slots,
        static_ids=static_ids,
        static_pos=static_pos,
        static_out=static_out,
        static_grad_out=static_grad_out,
        static_grads=static_grads,
        fwd_graph=fwd_graph,
        bwd_graph=bwd_graph,
    )


def _evict_oldest_idle(cache: OrderedDict[tuple, _GraphEntry]) -> bool:
    for key, entry in list(cache.items()):
        if not entry.in_flight:
            _reset_entry(cache.pop(key))
            return True
    return False


def run_graphed_backbone(backbone: nn.Module, named: dict, backbone_kwargs: dict):
    """Run ``backbone`` through a cached CUDA graph when eligible, or return ``None`` to fall back to eager."""
    prepared = _prepare_graph_call(backbone, named, backbone_kwargs)
    state: _GraphState | None = getattr(backbone, _GRAPH_STATE_ATTR, None)
    if prepared is None:
        if state is not None:
            state.last_key = None
        return None
    if state is None:
        state = _GraphState()
        setattr(backbone, _GRAPH_STATE_ATTR, state)
    key = prepared.key
    entry = state.cache.get(key)
    if entry is not None:
        if entry.in_flight:
            # Never overwrite saved activations or evict an entry whose backward has not run yet.
            return None
        if _entry_valid(entry):
            state.cache.move_to_end(key)
            state.last_key = key
            hidden = _GraphedBackbone.apply(entry, prepared.input_ids, prepared.position_ids, *entry.trainable)
            return prepared.output_cls(last_hidden_state=hidden)
        _reset_entry(state.cache.pop(key))
    if key in state.failed_keys or state.captures >= MAX_CAPTURES_PER_BACKBONE:
        state.last_key = key
        return None
    if state.last_key != key:
        state.last_key = key
        return None
    if len(state.cache) >= MAX_CACHED_GRAPHS and all(cached.in_flight for cached in state.cache.values()):
        return None
    plan = _find_backbone_plan(prepared.text, prepared.input_ids.device)
    if plan is None:
        state.last_key = None
        return None
    if len(state.cache) >= MAX_CACHED_GRAPHS and not _evict_oldest_idle(state.cache):
        return None
    state.captures += 1
    try:
        entry = _capture_entry(prepared, plan)
    except RuntimeError as exc:
        logger.warning(
            "Inkling 2 CUDA graph capture failed for shape=%s restarts=%s: %s. "
            "Falling back to eager; set %s=0 to disable graph capture.",
            tuple(prepared.input_ids.shape),
            prepared.restarts,
            exc,
            INKLING2_CUDA_GRAPH_ENV,
        )
        state.failed_keys.add(key)
        return None
    state.cache[key] = entry
    logger.info(
        "Captured Inkling 2 CUDA graph for shape=%s restarts=%s (%d trainable tensors)",
        tuple(prepared.input_ids.shape),
        prepared.restarts,
        len(entry.trainable),
    )
    hidden = _GraphedBackbone.apply(entry, prepared.input_ids, prepared.position_ids, *entry.trainable)
    return prepared.output_cls(last_hidden_state=hidden)
