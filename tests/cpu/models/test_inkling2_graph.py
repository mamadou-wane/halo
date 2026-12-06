#!/usr/bin/env python
"""CPU tests for Inkling 2 short-sequence CUDA graph gating, invalidation, in-flight guard, and fallback."""

from __future__ import annotations

import logging

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopModelOutputWithPast,
)

from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_graph as ig
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.segment_markers import cached_positions_restart
from tests.common.inkling2 import tiny_inkling2_loop_config


class _FakeGraph:
    def __init__(self, on_replay=None) -> None:
        self.replays = 0
        self.reset_calls = 0
        self._on_replay = on_replay

    def replay(self) -> None:
        self.replays += 1
        if self._on_replay is not None:
            self._on_replay()

    def reset(self) -> None:
        self.reset_calls += 1


def _fake_entry(prepared: ig._PreparedGraphCall, plan: ig._BackbonePlan) -> ig._GraphEntry:
    batch_size, seq_len = prepared.input_ids.shape
    static_grads = tuple(torch.zeros_like(param) for param in plan.trainable)

    def _fake_bwd() -> None:
        for static_grad in static_grads:
            static_grad.add_(1.0)

    return ig._GraphEntry(
        composite=prepared.composite,
        trainable=plan.trainable,
        modules=plan.modules,
        param_slots=plan.param_slots,
        buffer_slots=plan.buffer_slots,
        static_ids=prepared.input_ids.clone(),
        static_pos=ig._build_static_pos(prepared.input_ids, prepared.position_ids, prepared.restarts),
        static_out=torch.zeros(batch_size, seq_len, 8),
        static_grad_out=torch.zeros(batch_size, seq_len, 8),
        static_grads=static_grads,
        fwd_graph=_FakeGraph(),
        bwd_graph=_FakeGraph(on_replay=_fake_bwd),
    )


def _tiny_composite() -> Inkling2LoopForConditionalGeneration:
    register_inkling2_relative_flex()
    cfg = tiny_inkling2_loop_config()
    cfg.text_config._attn_implementation = INKLING2_RELATIVE_FLEX
    model = Inkling2LoopForConditionalGeneration(cfg).train()
    for param in model.parameters():
        param.requires_grad_(False)
    model.model.language_model.layers[0].self_attn.q_proj.linear.weight.requires_grad_(True)
    return model


def _named(batch_size: int, seq_len: int, **overrides) -> dict:
    base = {
        "input_ids": torch.randint(0, 16, (batch_size, seq_len)),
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


def test_env_toggle_and_call_gates(monkeypatch):
    model = _tiny_composite()
    backbone = model.model
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)

    # Kill switch.
    monkeypatch.setenv(ig.INKLING2_CUDA_GRAPH_ENV, "0")
    assert ig.uses_inkling2_cuda_graph() is False
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    monkeypatch.delenv(ig.INKLING2_CUDA_GRAPH_ENV)
    assert ig.uses_inkling2_cuda_graph() is True
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is not None

    # Token cap, multi-GPU, eval, no_grad, multimodal, padded mask, restarts with batch > 1.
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
    restarting = torch.cat([torch.arange(32), torch.arange(32)]).unsqueeze(0)
    assert ig._prepare_graph_call(backbone, _named(1, 64, position_ids=restarting), {}) is not None
    assert ig._prepare_graph_call(backbone, _named(2, 64, position_ids=restarting), {}) is None

    backbone.eval()
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    backbone.train()
    with torch.no_grad():
        assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None

    # Autocast with cast caching enabled must be refused; autocast with cache disabled is allowed.
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *_a, **_kw: True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *_a, **_kw: torch.bfloat16)
    monkeypatch.setattr(torch, "is_autocast_cache_enabled", lambda: True)
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    monkeypatch.setattr(torch, "is_autocast_cache_enabled", lambda: False)
    prepared = ig._prepare_graph_call(backbone, _named(1, 64), {})
    assert prepared is not None and prepared.key[-1] == (True, torch.bfloat16)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *_a, **_kw: False)

    # Config-level output flags when kwargs are None or omitted must be refused.
    text_cfg = backbone.language_model.config
    text_cfg.output_hidden_states = True
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    assert ig._prepare_graph_call(backbone, _named(1, 64), {"output_hidden_states": None}) is None
    assert ig._prepare_graph_call(backbone, _named(1, 64), {"output_hidden_states": False}) is not None
    text_cfg.output_hidden_states = False
    text_cfg.output_router_logits = True
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    text_cfg.output_router_logits = False
    text_cfg.return_dict = False
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    text_cfg.return_dict = True

    # Composite-wrapper hooks and mismatched input embeddings are refused.
    hook = backbone.register_forward_hook(lambda _m, _i, out: out)
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    hook.remove()
    monkeypatch.setattr(backbone, "get_input_embeddings", lambda: nn.Embedding(4, 4))
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None


def test_backbone_plan_gates(monkeypatch):
    model = _tiny_composite()
    backbone = model.model
    text = backbone.language_model
    dev = torch.device("cpu")
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)

    assert ig._find_backbone_plan(text, dev) is not None

    # Dropout p > 0, ep_size != 1, non-grouped-mm, and live bias-update balancing are refused.
    text.add_module("_test_drop", nn.Dropout(p=0.1))
    assert ig._find_backbone_plan(text, dev) is None
    del text._modules["_test_drop"]

    text.layers[0].ep_size = 2
    assert ig._find_backbone_plan(text, dev) is None
    del text.layers[0].ep_size

    text.layers[0]._use_grouped_mm = False
    assert ig._find_backbone_plan(text, dev) is None
    del text.layers[0]._use_grouped_mm

    setattr(text.layers[0], BALANCING_BIASES_ATTR, torch.zeros(4))
    assert ig._find_backbone_plan(text, dev) is None
    delattr(text.layers[0], BALANCING_BIASES_ATTR)

    # PEFT/GC's make_inputs_require_grads hook on embed_tokens is allowed; any other module or param hook is refused.
    model.enable_input_require_grads()
    assert ig._find_backbone_plan(text, dev) is not None

    h_emb = text.get_input_embeddings().register_forward_hook(lambda _m, _i, out: out)
    assert ig._find_backbone_plan(text, dev) is None
    h_emb.remove()

    h_layer = text.layers[0].register_forward_hook(lambda _m, _i, out: out)
    assert ig._find_backbone_plan(text, dev) is None
    h_layer.remove()

    trainable = text.layers[0].self_attn.q_proj.linear.weight
    h_param = trainable.register_hook(lambda grad: grad * 0.5)
    assert ig._find_backbone_plan(text, dev) is None
    h_param.remove()

    h_post = trainable.register_post_accumulate_grad_hook(lambda _p: None)
    assert ig._find_backbone_plan(text, dev) is None
    h_post.remove()
    assert ig._find_backbone_plan(text, dev) is not None


def test_in_flight_two_forwards_before_backward_and_grad_accum(monkeypatch):
    model = _tiny_composite()
    backbone = model.model
    trainable = backbone.language_model.layers[0].self_attn.q_proj.linear.weight
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)
    monkeypatch.setattr(ig, "_capture_entry", _fake_entry)

    # Capture shape (1, 64) on 2nd consecutive forward and finish its backward.
    assert ig.run_graphed_backbone(backbone, _named(1, 64), {}) is None
    out1 = ig.run_graphed_backbone(backbone, _named(1, 64), {})
    assert isinstance(out1, Inkling2LoopModelOutputWithPast)
    state = getattr(backbone, ig._GRAPH_STATE_ATTR)
    entry = next(iter(state.cache.values()))
    assert entry.in_flight is True
    assert entry.replays == 1

    # Second forward of the same shape before backward must fall back to eager without replaying or resetting.
    assert ig.run_graphed_backbone(backbone, _named(1, 64), {}) is None
    assert entry.replays == 1
    assert entry.fwd_graph.reset_calls == 0

    # Capturing 2 other shapes while (1, 64) is in flight must never evict or reset (1, 64).
    assert ig.run_graphed_backbone(backbone, _named(1, 128), {}) is None
    out_128 = ig.run_graphed_backbone(backbone, _named(1, 128), {})
    assert out_128 is not None
    assert len(state.cache) == 2
    assert ig.run_graphed_backbone(backbone, _named(1, 192), {}) is None
    # Both cached entries (64 and 128) are in flight, so (1, 192) stays eager and neither is evicted.
    assert ig.run_graphed_backbone(backbone, _named(1, 192), {}) is None
    assert entry.fwd_graph.reset_calls == 0

    # Running backward on out1 populates trainable.grad and clears in_flight.
    trainable.grad = None
    out1.last_hidden_state.sum().backward()
    assert entry.in_flight is False
    assert entry.bwd_graph.replays == 1
    assert trainable.grad is not None and torch.all(trainable.grad == 1.0)
    out_128.last_hidden_state.sum().backward()

    # Gradient accumulation into an existing p.grad adds in-place via static_grads without overwriting prior grad.
    out2 = ig.run_graphed_backbone(backbone, _named(1, 64), {})
    assert out2 is not None and entry.replays == 2
    out2.last_hidden_state.sum().backward()
    assert torch.all(trainable.grad == 3.0)


def test_invalidation_for_param_swaps_frozen_writes_and_param_hooks(monkeypatch):
    model = _tiny_composite()
    backbone = model.model
    text = backbone.language_model
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)

    captures: list[int] = []

    def fake_capture(prepared, plan):
        captures.append(len(plan.trainable))
        return _fake_entry(prepared, plan)

    monkeypatch.setattr(ig, "_capture_entry", fake_capture)
    monkeypatch.setattr(ig, "MAX_CAPTURES_PER_BACKBONE", 10)

    def step():
        out = ig.run_graphed_backbone(backbone, _named(1, 64), {})
        if out is not None:
            out.last_hidden_state.sum().backward()
        return out

    assert step() is None
    assert step() is not None and len(captures) == 1
    assert step() is not None and len(captures) == 1  # cache hit

    # 1) Same-length trainable swap (PEFT set_adapter): must recapture instead of crashing in Tensor.__eq__.
    q_w = text.layers[0].self_attn.q_proj.linear.weight
    k_w = text.layers[0].self_attn.k_proj.linear.weight
    q_w.requires_grad_(False)
    k_w.requires_grad_(True)
    assert step() is not None and len(captures) == 2

    # 2) Rebinding a frozen parameter's storage (p.data = ...) must trigger recapture.
    q_w.data = q_w.data.clone()
    assert step() is not None and len(captures) == 3

    # 3) In-place mutation of a frozen parameter (bumps _version, e.g. load_state_dict) must trigger recapture.
    q_w.add_(0.0)
    assert step() is not None and len(captures) == 4

    # 4) Replacing a Parameter object on a module (load_state_dict(assign=True)) must trigger recapture.
    text.layers[0].self_attn.q_proj.linear._parameters["weight"] = nn.Parameter(
        q_w.detach().clone(), requires_grad=False
    )
    assert step() is not None and len(captures) == 5

    # 5) Adding a parameter hook after capture invalidates the entry and refuses recapture.
    hook = k_w.register_hook(lambda grad: grad * 0.5)
    assert step() is None and len(captures) == 5
    hook.remove()


def test_consecutive_repeat_lru_capture_cap_and_error_fallback(monkeypatch, caplog):
    model = _tiny_composite()
    backbone = model.model
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)

    captured: list[tuple[int, int]] = []
    plan_walks = 0
    real_find_plan = ig._find_backbone_plan

    def counting_plan(text, device):
        nonlocal plan_walks
        plan_walks += 1
        return real_find_plan(text, device)

    def fake_capture(prepared, plan):
        captured.append(tuple(prepared.input_ids.shape))
        return _fake_entry(prepared, plan)

    monkeypatch.setattr(ig, "_find_backbone_plan", counting_plan)
    monkeypatch.setattr(ig, "_capture_entry", fake_capture)
    caplog.set_level(logging.INFO, logger=ig.logger.name)

    # Varying lengths never capture and never pay the module/param eligibility walk.
    for seq in (32, 48, 64, 32, 80, 48):
        assert ig.run_graphed_backbone(backbone, _named(1, seq), {}) is None
    assert captured == []
    assert plan_walks == 0

    def step(seq: int):
        out = ig.run_graphed_backbone(backbone, _named(1, seq), {})
        if out is not None:
            out.last_hidden_state.sum().backward()
        return out

    # Two consecutive (1, 64) calls with position_ids=None capture on 2nd (arange static_pos, restarts=False).
    assert step(64) is None
    out2 = step(64)
    assert isinstance(out2, Inkling2LoopModelOutputWithPast)
    assert captured == [(1, 64)]
    assert plan_walks == 1
    state = getattr(backbone, ig._GRAPH_STATE_ATTR)
    entry_64 = next(iter(state.cache.values()))
    assert torch.equal(entry_64.static_pos, torch.arange(64, dtype=torch.long).unsqueeze(0))
    assert cached_positions_restart(entry_64.static_pos) is False
    assert any("Captured Inkling 2 CUDA graph" in r.message for r in caplog.records)

    # Cache hit does not walk the backbone again.
    assert step(64) is not None
    assert plan_walks == 1
    assert entry_64.replays == 2

    # Capture 2nd shape (1, 128), then 3rd shape (1, 192) -> LRU evicts (1, 64) and resets its graphs.
    assert step(128) is None and step(128) is not None
    assert len(state.cache) == 2
    assert step(192) is None and step(192) is not None
    assert len(state.cache) == ig.MAX_CACHED_GRAPHS
    assert entry_64.fwd_graph.reset_calls == 1 and entry_64.bwd_graph.reset_calls == 1

    # Capture thrash cap: after MAX_CAPTURES_PER_BACKBONE (4), new shapes stay eager.
    assert step(256) is None and step(256) is not None
    assert state.captures == ig.MAX_CAPTURES_PER_BACKBONE
    assert step(320) is None and step(320) is None
    assert len(captured) == ig.MAX_CAPTURES_PER_BACKBONE

    # Capture RuntimeError warns once naming the env-var remedy, marks key failed, and stays eager.
    model2 = _tiny_composite()
    backbone2 = model2.model

    def boom(*_args, **_kwargs):
        raise RuntimeError("synthetic capture failure")

    monkeypatch.setattr(ig, "_capture_entry", boom)
    caplog.clear()
    caplog.set_level(logging.WARNING, logger=ig.logger.name)
    assert ig.run_graphed_backbone(backbone2, _named(1, 256), {}) is None
    assert ig.run_graphed_backbone(backbone2, _named(1, 256), {}) is None
    assert ig.run_graphed_backbone(backbone2, _named(1, 256), {}) is None
    warnings = [r.message for r in caplog.records if "CUDA graph capture failed" in r.message]
    assert len(warnings) == 1
    assert f"{ig.INKLING2_CUDA_GRAPH_ENV}=0" in warnings[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
