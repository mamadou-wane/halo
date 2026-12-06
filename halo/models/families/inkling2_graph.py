"""Short-sequence CUDA graph capture for single-GPU Inkling 2 text backbones."""

from __future__ import annotations

import dataclasses
import logging
from collections import OrderedDict

import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as m2
import transformers.models.inkling2_loop.modeling_inkling2_loop as m2l
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag
from halo.log import warn_once
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.segment_markers import positions_restart
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)
INKLING2_CUDA_GRAPH_ENV = "HALO_INKLING2_CUDA_GRAPH"
MAX_GRAPH_TOKENS, MAX_CACHED_GRAPHS = 4096, 2
_GRAPH_STATE_ATTR, _RESTARTS_ATTR, _ROW_MASKS_ATTR = "_halo_inkling2_graph_state", "_inkling2_restarts", "_inkling2_relative_flex_row_masks"  # fmt: skip
_TEXT_CLASSES = (m2.Inkling2TextModel, m2l.Inkling2LoopTextModel)
_COMPOSITE_OUT = {m2.Inkling2Model: m2.Inkling2ModelOutputWithPast, m2l.Inkling2LoopModel: m2l.Inkling2LoopModelOutputWithPast}  # fmt: skip
_FORBIDDEN = ("inputs_embeds", "cache", "use_cache", "pixel_values", "image_grid_thw", "mm_encoder_outputs")
_ALLOWED_NAMED = frozenset({"input_ids", "attention_mask", "position_ids", *_FORBIDDEN})
_NOOP_KW = {"output_attentions": (None, False), "output_hidden_states": (None, False), "output_router_logits": (None, False), "return_dict": (None, True)}  # fmt: skip


def uses_inkling2_cuda_graph() -> bool:
    return env_flag(INKLING2_CUDA_GRAPH_ENV, True)


def _is_plain_cuda(t: torch.Tensor | None, dev: torch.device | None = None) -> bool:
    return t is not None and t.is_cuda and (dev is None or t.device == dev) and (type(t.data) if type(t) is nn.Parameter else type(t)) is torch.Tensor  # fmt: skip


def _has_hooks(m: nn.Module, *, allow_input_req_grad: bool = False) -> bool:
    fwd = m._forward_hooks.values()
    has_fwd = any(getattr(f, "__name__", "") != "make_inputs_require_grads" for f in fwd) if allow_input_req_grad else bool(fwd)  # fmt: skip
    return bool(has_fwd or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks)


def _backbone_eligible(text: nn.Module, dev: torch.device) -> tuple[nn.Parameter, ...] | None:
    if getattr(getattr(text, "config", None), "_attn_implementation", None) != INKLING2_RELATIVE_FLEX:
        return None
    embed = text.get_input_embeddings()
    for m in text.modules():
        if _has_hooks(m, allow_input_req_grad=(m is embed)) or (isinstance(m, nn.Dropout) and m.p > 0.0) or getattr(m, "ep_size", 1) != 1 or (hasattr(m, "_use_grouped_mm") and not m._use_grouped_mm):  # fmt: skip
            return None
    params = tuple(text.parameters())
    return (tuple(p for p in params if p.requires_grad) or None) if all(_is_plain_cuda(p, dev) for p in params) else None  # fmt: skip


def _prepare_graph_call(backbone: nn.Module, named: dict, kw: dict):
    if not (uses_inkling2_cuda_graph() and backbone.training and torch.is_grad_enabled() and get_global_world_size() == 1):  # fmt: skip
        return None
    if not set(named).issubset(_ALLOWED_NAMED) or any((v := named.get(k)) is not None and (isinstance(v, torch.Tensor) or bool(v)) for k in _FORBIDDEN) or any(k not in _NOOP_KW or v not in _NOOP_KW[k] for k, v in kw.items()):  # fmt: skip
        return None
    if isinstance(backbone, _TEXT_CLASSES):
        text, out_cls = backbone, MoeModelOutputWithPast
    else:
        out_cls = _COMPOSITE_OUT.get(type(backbone))
        text = getattr(backbone, "language_model", None) if out_cls and not _has_hooks(backbone) else None
        if not isinstance(text, _TEXT_CLASSES) or text.get_input_embeddings() is not backbone.get_input_embeddings():
            return None
    ids = named.get("input_ids")
    if not _is_plain_cuda(ids) or ids.ndim != 2 or not (0 < ids.numel() <= MAX_GRAPH_TOKENS):
        return None
    b, s = ids.shape
    mask, pos = named.get("attention_mask"), named.get("position_ids")
    if mask is not None and (not _is_plain_cuda(mask, ids.device) or mask.shape != (b, s) or not bool(mask.bool().all().item())):  # fmt: skip
        return None
    pos_key, restarts = (None, None, False), False
    if pos is not None:
        if not _is_plain_cuda(pos, ids.device) or pos.ndim != 2 or pos.shape[1] != s or pos.shape[0] not in (1, b):
            return None
        if (restarts := getattr(pos, _RESTARTS_ATTR, None)) is None:
            restarts = positions_restart(pos)
            setattr(pos, _RESTARTS_ATTR, restarts)
        if restarts and (b != 1 or pos.shape[0] != 1):
            return None
        pos_key = (tuple(pos.shape), pos.dtype, restarts)
    ac = torch.is_autocast_enabled("cuda")
    return text, out_cls, ids, pos, ((b, s), ids.dtype, pos_key, (ac, torch.get_autocast_dtype("cuda") if ac else None)), restarts  # fmt: skip


_GraphEntry = dataclasses.make_dataclass("_GraphEntry", ("trainable", "ptrs", "static_ids", "static_pos", "static_out", "static_grad_out", "static_grads", "fwd_g", "bwd_g"))  # fmt: skip
_GraphState = dataclasses.make_dataclass("_GraphState", [("last_key", object, None), ("cache", OrderedDict, dataclasses.field(default_factory=OrderedDict)), ("failed_keys", set, dataclasses.field(default_factory=set)), ("warned", set, dataclasses.field(default_factory=set))])  # fmt: skip


class _GraphedBackbone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, entry: _GraphEntry, ids: torch.Tensor, pos: torch.Tensor | None, *trainable):
        entry.static_ids.copy_(ids)
        if pos is not None:
            entry.static_pos.copy_(pos)
        entry.fwd_g.replay()
        ctx.entry = entry
        return entry.static_out.clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        entry: _GraphEntry = ctx.entry
        entry.static_grad_out.copy_(grad_out)
        entry.bwd_g.replay()
        return (None, None, None, *(g.clone() for g in entry.static_grads))


def _clear_masks(pos: torch.Tensor) -> None:
    if hasattr(pos, _ROW_MASKS_ATTR):
        delattr(pos, _ROW_MASKS_ATTR)


def _reset_entry(entry: _GraphEntry) -> None:
    entry.fwd_g.reset()
    entry.bwd_g.reset()


def _make_static_pos(ids: torch.Tensor, pos: torch.Tensor | None, restarts: bool) -> torch.Tensor:
    s_pos = pos.clone() if pos is not None else torch.arange(ids.shape[1], device=ids.device, dtype=torch.long).unsqueeze(0)  # fmt: skip
    setattr(s_pos, _RESTARTS_ATTR, restarts if pos is not None else False)
    return s_pos


def _capture_entry(text: nn.Module, trainable: tuple[nn.Parameter, ...], ids: torch.Tensor, pos: torch.Tensor | None, restarts: bool) -> _GraphEntry:  # fmt: skip
    dev, saved_grads = ids.device, [p.grad for p in trainable]
    s_ids, s_pos = ids.clone(), _make_static_pos(ids, pos, restarts)
    s_grads, side = tuple(torch.zeros_like(p) for p in trainable), torch.cuda.Stream(device=dev)
    try:
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for p, g in zip(trainable, s_grads, strict=True):
                p.grad = g
            for _ in range(2):
                _clear_masks(s_pos)
                warm = text(
                    input_ids=s_ids, attention_mask=None, position_ids=s_pos, use_cache=False
                ).last_hidden_state
                s_gout = torch.zeros_like(warm)
                torch._foreach_zero_(s_grads)
                warm.backward(s_gout)
                del warm
        torch.cuda.current_stream(dev).wait_stream(side)
        _clear_masks(s_pos)
        pool, fwd_g, bwd_g = torch.cuda.graphs.graph_pool_handle(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd_g, pool=pool, stream=side):
            s_out = text(input_ids=s_ids, attention_mask=None, position_ids=s_pos, use_cache=False).last_hidden_state
        with torch.cuda.graph(bwd_g, pool=pool, stream=side):
            torch._foreach_zero_(s_grads)
            s_out.backward(s_gout)
        _clear_masks(s_pos)
    finally:
        for p, sg in zip(trainable, saved_grads, strict=True):
            p.grad = sg
    return _GraphEntry(trainable, tuple(p.data_ptr() for p in trainable), s_ids, s_pos, s_out, s_gout, s_grads, fwd_g, bwd_g)  # fmt: skip


def maybe_graphed_backbone(backbone: nn.Module, named: dict, backbone_kwargs: dict):
    """Run ``backbone`` through a cached CUDA graph when eligible, or return ``None`` to fall back to eager."""
    prepared, state = _prepare_graph_call(backbone, named, backbone_kwargs), getattr(backbone, _GRAPH_STATE_ATTR, None)
    if prepared is None:
        if state is not None:
            state.last_key = None
        return None
    text, out_cls, ids, pos, key, restarts = prepared
    if state is None:
        state = _GraphState()
        setattr(backbone, _GRAPH_STATE_ATTR, state)
    trainable = None if key in state.failed_keys else _backbone_eligible(text, ids.device)
    if trainable is None:
        state.last_key = key if key in state.failed_keys else None
        return None
    if (entry := state.cache.get(key)) is not None:
        if entry.trainable == trainable and all(p.data_ptr() == ptr for p, ptr in zip(trainable, entry.ptrs, strict=True)):  # fmt: skip
            state.cache.move_to_end(key)
            state.last_key = key
            return out_cls(last_hidden_state=_GraphedBackbone.apply(entry, ids, pos, *trainable))
        _reset_entry(state.cache.pop(key))
    if state.last_key != key:
        state.last_key = key
        return None
    try:
        entry = _capture_entry(text, trainable, ids, pos, restarts)
    except RuntimeError as exc:
        warn_once(logger, state.warned, f"capture:{key}", "Inkling 2 CUDA graph capture failed for %s: %s", key, exc)
        state.failed_keys.add(key)
        return None
    if len(state.cache) >= MAX_CACHED_GRAPHS:
        _reset_entry(state.cache.popitem(last=False)[1])
    state.cache[key] = entry
    logger.info("Captured Inkling 2 CUDA graph for %s (%d trainable tensors)", key, len(trainable))
    return out_cls(last_hidden_state=_GraphedBackbone.apply(entry, ids, pos, *trainable))
