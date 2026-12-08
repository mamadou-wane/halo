"""Short-sequence CUDA graph capture for single-GPU Inkling 2 text backbones."""

from __future__ import annotations

import dataclasses
import logging

import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, clear_row_masks
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.segment_markers import cached_positions_restart
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

INKLING2_CUDA_GRAPH_ENV = "HALO_INKLING2_CUDA_GRAPH"
MAX_GRAPH_TOKENS = 8192
# Always verify live free VRAM before graph capture (guards 80-96 GiB GPUs even at <=4096 tokens).
_BASE_GRAPH_TOKENS = 4096
_BASE_BYTES_PER_GRAPH_TOKEN = 3 << 20
_BYTES_PER_GRAPH_TOKEN = 5 << 20
_GRAPH_VRAM_HEADROOM = 16 << 30
# Each graph pins a private pool sized to its shape; later shapes and recaptures past this stay eager.
MAX_CAPTURES_PER_BACKBONE = 2
_GRAPH_STATE_ATTR = "_halo_inkling2_graph_state"

_TEXT_CLASSES = (inkling2_modeling.Inkling2TextModel, inkling2_loop_modeling.Inkling2LoopTextModel)
_COMPOSITE_OUT = {
    inkling2_modeling.Inkling2Model: inkling2_modeling.Inkling2ModelOutputWithPast,
    inkling2_loop_modeling.Inkling2LoopModel: inkling2_loop_modeling.Inkling2LoopModelOutputWithPast,
}
_FORBIDDEN_INPUTS = ("inputs_embeds", "cache", "pixel_values", "image_grid_thw", "mm_encoder_outputs")
_ALLOWED_NAMED = frozenset({"input_ids", "attention_mask", "position_ids", "use_cache", *_FORBIDDEN_INPUTS})
# The value each flag must take, from its argument or, when that is None, from the config.
_REQUIRED_OUTPUT_FLAGS = {
    "output_attentions": False,
    "output_hidden_states": False,
    "output_router_logits": False,
    "return_dict": True,
    "use_cache": False,
}


@dataclasses.dataclass(frozen=True)
class _PreparedGraphCall:
    text: nn.Module
    output_cls: type
    input_ids: torch.Tensor
    position_ids: torch.Tensor | None
    key: tuple
    restarts: bool


@dataclasses.dataclass
class _GraphEntry:
    modules: tuple[nn.Module, ...]
    fingerprint: tuple
    trainable: tuple[nn.Parameter, ...]
    static_ids: torch.Tensor
    static_pos: torch.Tensor
    static_out: torch.Tensor
    static_grad_out: torch.Tensor
    static_grads: tuple[torch.Tensor, ...]
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    replays: int = 0
    static_grad_flats: tuple[tuple[torch.Tensor, tuple[tuple[nn.Parameter, int, int], ...]], ...] = ()


@dataclasses.dataclass
class _GraphState:
    last_key: tuple | None = None
    cache: dict[tuple, _GraphEntry] = dataclasses.field(default_factory=dict)
    failed_keys: set[tuple] = dataclasses.field(default_factory=set)
    captures: int = 0
    pending: bool = False


class _PendingBackward:
    """Marks a replayed forward whose backward has not run; released by that backward or when autograd frees it."""

    def __init__(self, state: _GraphState) -> None:
        self.state = state
        self.active = True
        state.pending = True

    def release(self) -> None:
        if self.active:
            self.active = False
            self.state.pending = False

    __del__ = release


def uses_inkling2_cuda_graph() -> bool:
    return env_flag(INKLING2_CUDA_GRAPH_ENV, True)


def _is_present(value: object) -> bool:
    return value is not None and (isinstance(value, torch.Tensor) or bool(value))


def _is_plain_cuda_tensor(tensor: torch.Tensor | None, device: torch.device | None = None) -> bool:
    if tensor is None or not tensor.is_cuda or (device is not None and tensor.device != device):
        return False
    raw = tensor.data if type(tensor) is nn.Parameter else tensor
    return type(raw) is torch.Tensor


def _has_module_hooks(module: nn.Module) -> bool:
    # PEFT's make_inputs_require_grads only flips requires_grad on the embedding output, which the graphed output
    # already carries; any other hook may have host side effects the replay would skip.
    forward_hooks = module._forward_hooks
    if forward_hooks and any(
        getattr(h, "__name__", "") != "make_inputs_require_grads" for h in forward_hooks.values()
    ):
        return True
    return bool(module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks)


def _fingerprint(modules: tuple[nn.Module, ...]) -> tuple | None:
    """What a graph bakes in: child identities, every parameter's and buffer's identity and address, and each frozen
    parameter's version; returns ``None`` under any hook."""
    parts: list = []
    for module in modules:
        if _has_module_hooks(module):
            return None
        # Child identities catch added/removed/swapped modules; PEFT tuner layers set merged_adapters per instance,
        # and getattr would raise and catch an AttributeError on every other module.
        merged = module.__dict__.get("merged_adapters")
        parts.append((tuple(module._modules.values()), tuple(merged) if merged else ()))
        for param in module._parameters.values():
            if param is None:
                continue
            # Parameter hooks would run once inside the captured backward and again on the outer AccumulateGrad.
            if param._backward_hooks or param._post_accumulate_grad_hooks:
                return None
            # Optimizer steps bump trainable _version every step; frozen _version tracks host caches like _halo_proj_flipped.
            frozen_version = None if param.requires_grad else param._version
            parts.append((id(param), param.data_ptr(), param.requires_grad, frozen_version))
        # Buffers check identity and address, not _version: in-place buffer updates (e.g. balancing bias) are read live.
        for buf in module._buffers.values():
            if buf is not None:
                parts.append((id(buf), buf.data_ptr()))
    return tuple(parts)


def _find_text_backbone(backbone: nn.Module) -> tuple[nn.Module, type] | None:
    if isinstance(backbone, _TEXT_CLASSES):
        return backbone, MoeModelOutputWithPast
    output_cls = _COMPOSITE_OUT.get(type(backbone))
    text = getattr(backbone, "language_model", None)
    if output_cls is None or _has_module_hooks(backbone) or not isinstance(text, _TEXT_CLASSES):
        return None
    if text.get_input_embeddings() is not backbone.get_input_embeddings():
        return None
    return text, output_cls


def _outputs_match_graph(configs: list, named: dict, kwargs: dict) -> bool:
    if not set(kwargs).issubset(_REQUIRED_OUTPUT_FLAGS):
        return False
    for name, required in _REQUIRED_OUTPUT_FLAGS.items():
        value = kwargs.get(name) if name in kwargs else named.get(name)
        values = [getattr(cfg, name, required) for cfg in configs] if value is None else [value]
        if any(bool(v) != required for v in values):
            return False
    return True


def _prepare_graph_call(backbone: nn.Module, named: dict, backbone_kwargs: dict) -> _PreparedGraphCall | None:
    if not uses_inkling2_cuda_graph():
        return None
    if not backbone.training or not torch.is_grad_enabled() or get_global_world_size() != 1:
        return None
    autocast_enabled = torch.is_autocast_enabled("cuda")
    if autocast_enabled and torch.is_autocast_cache_enabled():
        # Autocast's cast cache is freed on autocast exit, so a graph would read freed casts.
        return None
    if not set(named).issubset(_ALLOWED_NAMED) or any(_is_present(named.get(n)) for n in _FORBIDDEN_INPUTS):
        return None
    found = _find_text_backbone(backbone)
    if found is None:
        return None
    text, output_cls = found
    configs = [cfg for cfg in (getattr(text, "config", None), getattr(backbone, "config", None)) if cfg is not None]
    if not _outputs_match_graph(configs, named, backbone_kwargs):
        return None
    input_ids = named.get("input_ids")
    if not _is_plain_cuda_tensor(input_ids) or input_ids.ndim != 2 or not 0 < input_ids.numel() <= MAX_GRAPH_TOKENS:
        return None
    batch_size, seq_len = input_ids.shape
    attention_mask = named.get("attention_mask")
    if attention_mask is not None:
        if not _is_plain_cuda_tensor(attention_mask, input_ids.device) or attention_mask.shape != input_ids.shape:
            return None
        if not bool((attention_mask == 1).all().item()):
            return None
    position_ids = named.get("position_ids")
    pos_key: tuple = (None, None, False)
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
    return _PreparedGraphCall(text, output_cls, input_ids, position_ids, key, restarts)


def _find_capture_plan(
    text: nn.Module, device: torch.device
) -> tuple[tuple[nn.Module, ...], tuple, tuple[nn.Parameter, ...]] | str:
    attn_impl = getattr(getattr(text, "config", None), "_attn_implementation", None)
    if attn_impl != INKLING2_RELATIVE_FLEX:
        return f"attn_implementation={attn_impl!r}"
    modules = tuple(text.modules())
    for module in modules:
        if isinstance(module, nn.Dropout) and module.p > 0.0:
            return "dropout p > 0"
        if getattr(module, "ep_size", 1) != 1:
            return "ep_size != 1"
        if hasattr(module, "_use_grouped_mm") and not module._use_grouped_mm:
            return "non-grouped-mm experts"
        # Bias-update balancing counts expert loads inside forward, so the warm-up passes would count them again.
        if getattr(module, BALANCING_BIASES_ATTR, None) is not None:
            return "bias-update balancing active"
        # Low-precision expert caches key on trainable weight _version, which replay would bake at step 0.
        if getattr(module, "_lowp", None) is not None:
            return "low-precision expert cache active"
    params = tuple(text.parameters())
    if not all(_is_plain_cuda_tensor(p, device) and p.is_leaf for p in params):
        return "non-plain or non-leaf CUDA parameter"
    if not all(_is_plain_cuda_tensor(b, device) for b in text.buffers()):
        return "non-plain CUDA buffer"
    trainable = tuple(p for p in params if p.requires_grad)
    if not trainable:
        return "no trainable text parameters"
    fingerprint = _fingerprint(modules)
    if fingerprint is None:
        return "module or parameter hooks active"
    return modules, fingerprint, trainable


def _build_static_pos(input_ids: torch.Tensor, position_ids: torch.Tensor | None) -> torch.Tensor:
    if position_ids is not None:
        static_pos = position_ids.clone()
    else:
        static_pos = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long).unsqueeze(0)
    # Warm the restart cache before capture so short convolutions never run positions_restart()'s host sync inside it.
    cached_positions_restart(static_pos)
    return static_pos


class _GraphedBackbone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: _GraphState, entry: _GraphEntry, input_ids, position_ids, *trainable):
        # ``*trainable`` only makes the output require grad so autograd calls backward; gradients reach p.grad there.
        entry.static_ids.copy_(input_ids)
        if position_ids is not None:
            entry.static_pos.copy_(position_ids)
        entry.fwd_graph.replay()
        entry.replays += 1
        ctx.entry = entry
        ctx.pending = _PendingBackward(state)
        # The next replay overwrites static_out in place.
        return entry.static_out.clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.pending.active:
            raise RuntimeError(
                "Inkling 2 CUDA graph backward cannot run more than once per forward (retain_graph=True is "
                f"unsupported); rerun with {INKLING2_CUDA_GRAPH_ENV}=0."
            )
        if torch.is_grad_enabled():
            ctx.pending.release()
            raise RuntimeError(
                "Inkling 2 CUDA graph backward does not support higher-order gradients (create_graph=True); "
                f"rerun with {INKLING2_CUDA_GRAPH_ENV}=0."
            )
        entry: _GraphEntry = ctx.entry
        try:
            entry.static_grad_out.copy_(grad_out)
            # Fast path (zero_grad(set_to_none=True)): zero and clone one flat slab per dtype instead of 240 launches.
            if entry.static_grad_flats and all(param.grad is None for param in entry.trainable):
                for flat, _ in entry.static_grad_flats:
                    flat.zero_()
                entry.bwd_graph.replay()
                for flat, specs in entry.static_grad_flats:
                    cloned = flat.clone()
                    for param, start, end in specs:
                        param.grad = cloned[start:end].view(param.shape)
            else:
                # Seed the static grads with the live p.grad so the captured AccumulateGrad adds each looped-layer
                # contribution in eager's order, then write the sums back.
                pairs = list(zip(entry.trainable, entry.static_grads, strict=True))
                held = [(static, param.grad) for param, static in pairs if param.grad is not None]
                fresh = [(param, static) for param, static in pairs if param.grad is None]
                if held:
                    torch._foreach_copy_([static for static, _ in held], [grad for _, grad in held])
                if fresh:
                    torch._foreach_zero_([static for _, static in fresh])
                entry.bwd_graph.replay()
                if held:
                    torch._foreach_copy_([grad for _, grad in held], [static for static, _ in held])
                for param, static in fresh:
                    param.grad = static.clone()  # the next replay overwrites static
        finally:
            ctx.pending.release()
        return (None,) * (4 + len(entry.trainable))


def _allocate_static_grads(
    trainable: tuple[nn.Parameter, ...], device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[torch.Tensor, tuple[tuple[nn.Parameter, int, int], ...]], ...]]:
    """Pack per-parameter static grad buffers into one 16-byte-aligned slab per dtype so fresh-step zero/clone is one
    kernel launch instead of ``len(trainable)`` launches."""
    by_dtype: dict[torch.dtype, list[tuple[int, nn.Parameter]]] = {}
    for idx, param in enumerate(trainable):
        by_dtype.setdefault(param.dtype, []).append((idx, param))
    grads: list[torch.Tensor | None] = [None] * len(trainable)
    flats: list[tuple[torch.Tensor, tuple[tuple[nn.Parameter, int, int], ...]]] = []
    for dtype, items in by_dtype.items():
        align = max(1, 16 // dtype.itemsize)
        cursor = 0
        offsets: list[tuple[int, nn.Parameter, int, int]] = []
        for idx, param in items:
            n = param.numel()
            start = cursor
            end = start + n
            offsets.append((idx, param, start, end))
            cursor = ((end + align - 1) // align) * align if n else cursor
        flat = torch.zeros(cursor, device=device, dtype=dtype)
        specs: list[tuple[nn.Parameter, int, int]] = []
        for idx, param, start, end in offsets:
            grads[idx] = flat[start:end].view(param.shape)
            specs.append((param, start, end))
        flats.append((flat, tuple(specs)))
    return tuple(g for g in grads if g is not None), tuple(flats)


def _capture_entry(
    prepared: _PreparedGraphCall, modules: tuple, fingerprint: tuple, trainable: tuple[nn.Parameter, ...]
) -> _GraphEntry | None:
    device = prepared.input_ids.device
    tokens = prepared.input_ids.numel()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(device)
        per_token = _BASE_BYTES_PER_GRAPH_TOKEN if tokens <= _BASE_GRAPH_TOKENS else _BYTES_PER_GRAPH_TOKEN
        required = tokens * per_token + _GRAPH_VRAM_HEADROOM
        if free_bytes < required:
            logger.info(
                "Skipping Inkling 2 CUDA graph capture for shape=%s restarts=%s: %.1f GiB free < %.1f GiB required",
                tuple(prepared.input_ids.shape),
                prepared.restarts,
                free_bytes / (1 << 30),
                required / (1 << 30),
            )
            return None
    orig_stream = torch.cuda.current_stream(device)
    saved_grads = [param.grad for param in trainable]
    static_ids = prepared.input_ids.clone()
    static_pos = _build_static_pos(prepared.input_ids, prepared.position_ids)
    static_grads, static_grad_flats = _allocate_static_grads(trainable, device)
    side_stream = torch.cuda.Stream(device=device)

    def forward_text() -> torch.Tensor:
        # A cached row mask would freeze one document layout; clearing it keeps build_row_mask on the GPU in the graph.
        clear_row_masks(static_pos)
        # Pre-built all-None mask dict skips transformers' find_packed_sequence_indices() host sync outside capture
        # while matching what create_*_mask returns for unpadded inkling2_relative_flex.
        masks = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        out = prepared.text(
            input_ids=static_ids,
            attention_mask=masks,
            position_ids=static_pos,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            output_router_logits=False,
            return_dict=True,
        )
        return out.last_hidden_state

    try:
        side_stream.wait_stream(orig_stream)
        try:
            with torch.cuda.stream(side_stream):
                # The captured AccumulateGrad kernels then add into graph-owned buffers.
                for param, static_grad in zip(trainable, static_grads, strict=True):
                    param.grad = static_grad
                warm_out = forward_text()
                static_grad_out = torch.zeros_like(warm_out)
                warm_out.backward(static_grad_out)
                del warm_out
                # Probe the second warm-up under sync errors so any host sync refuses cleanly before capture starts:
                # catching a failure inside torch.cuda.graph in torch 2.11 leaks the pool and wedges the CUDA RNG.
                prev_sync_mode = torch.cuda.get_sync_debug_mode()
                try:
                    torch.cuda.set_sync_debug_mode("error")
                    warm_out = forward_text()
                    warm_out.backward(static_grad_out)
                    del warm_out
                except torch.OutOfMemoryError:
                    raise
                except RuntimeError as exc:
                    logger.warning(
                        "Inkling 2 CUDA graph capture refused for shape=%s restarts=%s: %s. "
                        "Staying eager; set %s=0 to disable graph capture.",
                        tuple(prepared.input_ids.shape),
                        prepared.restarts,
                        exc,
                        INKLING2_CUDA_GRAPH_ENV,
                    )
                    return None
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync_mode)
        except torch.OutOfMemoryError:
            logger.warning(
                "Inkling 2 CUDA graph warm-up hit OOM for shape=%s restarts=%s; skipping graph capture and staying eager.",
                tuple(prepared.input_ids.shape),
                prepared.restarts,
            )
            torch.cuda.empty_cache()
            return None
        finally:
            # Drain side_stream before an early exit can free static buffers while warm-up kernels still run.
            orig_stream.wait_stream(side_stream)
        pool = torch.cuda.graphs.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        # thread_local: the DataLoader pin-memory thread's host allocations must not invalidate the capture.
        try:
            with torch.cuda.graph(fwd_graph, pool=pool, stream=side_stream, capture_error_mode="thread_local"):
                static_out = forward_text()
            with torch.cuda.graph(bwd_graph, pool=pool, stream=side_stream, capture_error_mode="thread_local"):
                static_out.backward(static_grad_out)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Inkling 2 CUDA graph capture failed for shape={tuple(prepared.input_ids.shape)} "
                f"restarts={prepared.restarts}; continuing eager is unsafe after an aborted capture. "
                f"Rerun with {INKLING2_CUDA_GRAPH_ENV}=0 to disable graph capture."
            ) from exc
        clear_row_masks(static_pos)
    finally:
        # graph.__exit__ leaves side_stream current when capture_end raises on an invalidated capture.
        torch.cuda.set_stream(orig_stream)
        for param, saved_grad in zip(trainable, saved_grads, strict=True):
            param.grad = saved_grad
    return _GraphEntry(
        modules=modules,
        fingerprint=fingerprint,
        trainable=trainable,
        static_ids=static_ids,
        static_pos=static_pos,
        static_out=static_out,
        static_grad_out=static_grad_out,
        static_grads=static_grads,
        static_grad_flats=static_grad_flats,
        fwd_graph=fwd_graph,
        bwd_graph=bwd_graph,
    )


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
    if state.pending:
        # A replay or capture would overwrite activations a pending backward still reads.
        return None
    key = prepared.key
    entry = state.cache.get(key)
    if entry is None or _fingerprint(entry.modules) != entry.fingerprint:
        if entry is not None:
            # Wait for any async replay on the caller's stream before dropping a cached entry's private graph pool.
            torch.cuda.current_stream(entry.static_ids.device).synchronize()
        # A stale entry's graphs free with it (CUDAGraph's destructor resets).
        state.cache.pop(key, None)
        repeated = state.last_key == key
        state.last_key = key
        if not repeated or key in state.failed_keys or state.captures >= MAX_CAPTURES_PER_BACKBONE:
            return None
        plan = _find_capture_plan(prepared.text, prepared.input_ids.device)
        if isinstance(plan, str):
            logger.info(
                "Skipping Inkling 2 CUDA graph capture for shape=%s restarts=%s: %s",
                tuple(prepared.input_ids.shape),
                prepared.restarts,
                plan,
            )
            state.failed_keys.add(key)
            return None
        state.captures += 1
        entry = _capture_entry(prepared, *plan)
        if entry is None:
            state.failed_keys.add(key)
            return None
        state.cache[key] = entry
        logger.info(
            "Captured Inkling 2 CUDA graph for shape=%s restarts=%s (%d trainable tensors)",
            tuple(prepared.input_ids.shape),
            prepared.restarts,
            len(entry.trainable),
        )
    state.last_key = key
    hidden = _GraphedBackbone.apply(state, entry, prepared.input_ids, prepared.position_ids, *entry.trainable)
    return prepared.output_cls(last_hidden_state=hidden)
