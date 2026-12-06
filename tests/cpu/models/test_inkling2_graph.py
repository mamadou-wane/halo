#!/usr/bin/env python
"""CPU tests for Inkling 2 short-sequence CUDA graph gating, consecutive-repeat capture, LRU eviction, and fallback."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopModelOutputWithPast,
)

from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_graph as ig
from tests.common.inkling2 import tiny_inkling2_loop_config


class _FakeGraph:
    def __init__(self) -> None:
        self.replays = 0
        self.reset_calls = 0

    def replay(self) -> None:
        self.replays += 1

    def reset(self) -> None:
        self.reset_calls += 1


def _fake_entry(trainable, input_ids, position_ids, restarts=False) -> ig._GraphEntry:
    b, s = input_ids.shape
    return ig._GraphEntry(
        trainable=trainable,
        ptrs=tuple(p.data_ptr() for p in trainable),
        static_ids=input_ids.clone(),
        static_pos=ig._make_static_pos(input_ids, position_ids, restarts),
        static_out=torch.zeros(b, s, 8),
        static_grad_out=torch.zeros(b, s, 8),
        static_grads=tuple(torch.zeros_like(p) for p in trainable),
        fwd_g=_FakeGraph(),
        bwd_g=_FakeGraph(),
    )


def _tiny_composite() -> Inkling2LoopForConditionalGeneration:
    register_inkling2_relative_flex()
    cfg = tiny_inkling2_loop_config()
    cfg.text_config._attn_implementation = INKLING2_RELATIVE_FLEX
    model = Inkling2LoopForConditionalGeneration(cfg).train()
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.language_model.layers[0].self_attn.q_proj.linear.weight.requires_grad_(True)
    return model


def _named(b: int, s: int, **overrides) -> dict:
    base = {
        "input_ids": torch.randint(0, 16, (b, s)),
        "attention_mask": None,
        "position_ids": None,
        "cache": None,
        "inputs_embeds": None,
        "use_cache": False,
        "pixel_values": None,
        "image_grid_thw": None,
        "mm_encoder_outputs": None,
    }
    base.update(overrides)
    return base


def test_env_toggle_and_eligibility_gates(monkeypatch):
    model = _tiny_composite()
    backbone = model.model
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)

    # Kill switch
    monkeypatch.setenv(ig.INKLING2_CUDA_GRAPH_ENV, "0")
    assert ig.uses_inkling2_cuda_graph() is False
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    monkeypatch.delenv(ig.INKLING2_CUDA_GRAPH_ENV)
    assert ig.uses_inkling2_cuda_graph() is True
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is not None

    # Token cap (> 4096 refused), multi-GPU refused, eval / no_grad refused, multimodal refused, padded refused
    assert ig._prepare_graph_call(backbone, _named(1, ig.MAX_GRAPH_TOKENS), {}) is not None
    assert ig._prepare_graph_call(backbone, _named(1, ig.MAX_GRAPH_TOKENS + 1), {}) is None
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 2)
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)
    assert ig._prepare_graph_call(backbone, _named(1, 64, pixel_values=torch.zeros(1, 3, 4, 4)), {}) is None
    pad_mask = torch.ones(1, 64, dtype=torch.long)
    pad_mask[0, -1] = 0
    assert ig._prepare_graph_call(backbone, _named(1, 64, attention_mask=pad_mask), {}) is None
    assert (
        ig._prepare_graph_call(backbone, _named(1, 64, attention_mask=torch.ones(1, 64, dtype=torch.long)), {})
        is not None
    )

    backbone.eval()
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    backbone.train()
    with torch.no_grad():
        assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None

    # Dropout p > 0, hooks, non-grouped-mm, ep_size != 1 all refuse capture
    dev = torch.device("cpu")
    text = backbone.language_model
    assert ig._backbone_eligible(text, dev) is not None
    drop = nn.Dropout(p=0.1)
    text.add_module("_test_drop", drop)
    assert ig._backbone_eligible(text, dev) is None
    del text._modules["_test_drop"]

    text.layers[0]._use_grouped_mm = False
    assert ig._backbone_eligible(text, dev) is None
    del text.layers[0]._use_grouped_mm

    # PEFT/GC's make_inputs_require_grads hook on embed_tokens is allowed; any other hook is refused.
    model.enable_input_require_grads()
    assert ig._backbone_eligible(text, dev) is not None
    h_emb = text.get_input_embeddings().register_forward_hook(lambda m, i, o: o)
    assert ig._backbone_eligible(text, dev) is None
    h_emb.remove()
    assert ig._backbone_eligible(text, dev) is not None

    h = text.layers[0].register_forward_hook(lambda m, i, o: o)
    assert ig._backbone_eligible(text, dev) is None
    h.remove()
    assert ig._backbone_eligible(text, dev) is not None


def test_consecutive_repeat_gating_lru_eviction_and_error_fallback(monkeypatch, caplog):
    model = _tiny_composite()
    backbone = model.model
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)

    captured: list[tuple[int, int]] = []

    def fake_capture(text_backbone, trainable, input_ids, position_ids, restarts):
        captured.append(tuple(input_ids.shape))
        return _fake_entry(trainable, input_ids, position_ids, restarts)

    monkeypatch.setattr(ig, "_capture_entry", fake_capture)
    caplog.set_level(logging.INFO, logger=ig.logger.name)

    # Varying lengths NEVER capture.
    for seq in (32, 48, 64, 32, 80, 48):
        assert ig.maybe_graphed_backbone(backbone, _named(1, seq), {}) is None
    assert captured == []

    # Two consecutive calls of shape (1, 64) with position_ids=None capture on 2nd (arange static_pos, _restarts=False).
    assert ig.maybe_graphed_backbone(backbone, _named(1, 64), {}) is None
    out2 = ig.maybe_graphed_backbone(backbone, _named(1, 64), {})
    assert isinstance(out2, Inkling2LoopModelOutputWithPast)
    assert captured == [(1, 64)]
    entry_64 = next(iter(getattr(backbone, ig._GRAPH_STATE_ATTR).cache.values()))
    assert torch.equal(entry_64.static_pos, torch.arange(64, dtype=torch.long).unsqueeze(0))
    assert getattr(entry_64.static_pos, ig._RESTARTS_ATTR) is False
    assert any("Captured Inkling 2 CUDA graph" in r.message for r in caplog.records)
    out3 = ig.maybe_graphed_backbone(backbone, _named(1, 64), {})
    assert isinstance(out3, Inkling2LoopModelOutputWithPast)
    assert captured == [(1, 64)]

    # Capture a 2nd shape (1, 128), then a 3rd shape (1, 192) -> LRU evicts (1, 64) and resets its graphs.
    state = getattr(backbone, ig._GRAPH_STATE_ATTR)
    first_entry = next(iter(state.cache.values()))
    assert ig.maybe_graphed_backbone(backbone, _named(1, 128), {}) is None
    assert ig.maybe_graphed_backbone(backbone, _named(1, 128), {}) is not None
    assert len(state.cache) == 2
    assert ig.maybe_graphed_backbone(backbone, _named(1, 192), {}) is None
    assert ig.maybe_graphed_backbone(backbone, _named(1, 192), {}) is not None
    assert len(state.cache) == ig.MAX_CACHED_GRAPHS
    assert first_entry.fwd_g.reset_calls == 1 and first_entry.bwd_g.reset_calls == 1

    # Capture RuntimeError warns once, marks shape failed, and falls back cleanly to eager without crashing.
    def boom(*_args, **_kwargs):
        raise RuntimeError("synthetic capture failure")

    monkeypatch.setattr(ig, "_capture_entry", boom)
    caplog.set_level(logging.WARNING, logger=ig.logger.name)
    assert ig.maybe_graphed_backbone(backbone, _named(1, 256), {}) is None
    assert ig.maybe_graphed_backbone(backbone, _named(1, 256), {}) is None
    assert ig.maybe_graphed_backbone(backbone, _named(1, 256), {}) is None
    warnings = [r.message for r in caplog.records if "CUDA graph capture failed" in r.message]
    assert len(warnings) == 1


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
