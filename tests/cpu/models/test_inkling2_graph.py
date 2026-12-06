#!/usr/bin/env python
"""CPU tests for Inkling 2 short-sequence CUDA graph gating, invalidation, pending guard, autograd raises, and refusal."""

from __future__ import annotations

import contextlib
import copy
import logging

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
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
        self._on_replay = on_replay

    def replay(self) -> None:
        self.replays += 1
        if self._on_replay is not None:
            self._on_replay()


def _fake_entry(
    prepared: ig._PreparedGraphCall, modules: tuple, fingerprint: tuple, trainable: tuple[nn.Parameter, ...]
) -> ig._GraphEntry:
    batch_size, seq_len = prepared.input_ids.shape
    static_grads = tuple(torch.zeros_like(param) for param in trainable)

    def _fake_bwd() -> None:
        # Non-commutative mul_(2).add_(1) proves static_grads are seeded from live p.grad before replay.
        for static_grad in static_grads:
            static_grad.mul_(2.0).add_(1.0)

    return ig._GraphEntry(
        modules=modules,
        fingerprint=fingerprint,
        trainable=trainable,
        static_ids=prepared.input_ids.clone(),
        static_pos=ig._build_static_pos(prepared.input_ids, prepared.position_ids),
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


def _step(backbone: nn.Module, seq: int = 64):
    out = ig.run_graphed_backbone(backbone, _named(1, seq), {})
    if out is not None:
        out.last_hidden_state.sum().backward()
    return out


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
    nonbinary_mask = torch.ones(1, 64, dtype=torch.long)
    nonbinary_mask[0, 32:] = 2
    assert ig._prepare_graph_call(backbone, _named(1, 64, attention_mask=nonbinary_mask), {}) is None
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

    # Config-level output flags (including use_cache) when kwargs are None or omitted must be refused.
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

    text_cfg.use_cache = True
    backbone.config.use_cache = False
    assert ig._prepare_graph_call(backbone, _named(1, 64, use_cache=True), {}) is None
    assert ig._prepare_graph_call(backbone, _named(1, 64, use_cache=None), {}) is None
    assert ig._prepare_graph_call(backbone, _named(1, 64, use_cache=False), {}) is not None
    text_cfg.use_cache = False
    assert ig._prepare_graph_call(backbone, _named(1, 64, use_cache=None), {}) is not None

    # Composite-wrapper hooks and mismatched input embeddings are refused.
    hook = backbone.register_forward_hook(lambda _m, _i, out: out)
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None
    hook.remove()
    monkeypatch.setattr(backbone, "get_input_embeddings", lambda: nn.Embedding(4, 4))
    assert ig._prepare_graph_call(backbone, _named(1, 64), {}) is None


def test_capture_plan_gates(monkeypatch):
    model = _tiny_composite()
    text = model.model.language_model
    dev = torch.device("cpu")
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)

    assert isinstance(ig._find_capture_plan(text, dev), tuple)

    # Dropout p > 0, ep_size != 1, non-grouped-mm, live balancing, and low-precision expert compute are refused.
    text.add_module("_test_drop", nn.Dropout(p=0.1))
    assert ig._find_capture_plan(text, dev) == "dropout p > 0"
    del text._modules["_test_drop"]

    text.layers[0].ep_size = 2
    assert ig._find_capture_plan(text, dev) == "ep_size != 1"
    del text.layers[0].ep_size

    text.layers[0]._use_grouped_mm = False
    assert ig._find_capture_plan(text, dev) == "non-grouped-mm experts"
    del text.layers[0]._use_grouped_mm

    setattr(text.layers[0], BALANCING_BIASES_ATTR, torch.zeros(4))
    assert ig._find_capture_plan(text, dev) == "bias-update balancing active"
    delattr(text.layers[0], BALANCING_BIASES_ATTR)

    text.layers[0]._lowp = object()
    assert ig._find_capture_plan(text, dev) == "low-precision expert cache active"
    del text.layers[0]._lowp

    # PEFT/GC's make_inputs_require_grads hook is allowed; any other module or param hook is refused.
    model.enable_input_require_grads()
    assert isinstance(ig._find_capture_plan(text, dev), tuple)

    h_emb = text.get_input_embeddings().register_forward_hook(lambda _m, _i, out: out)
    assert ig._find_capture_plan(text, dev) == "module or parameter hooks active"
    h_emb.remove()

    h_layer = text.layers[0].register_forward_hook(lambda _m, _i, out: out)
    assert ig._find_capture_plan(text, dev) == "module or parameter hooks active"
    h_layer.remove()

    trainable = text.layers[0].self_attn.q_proj.linear.weight
    h_param = trainable.register_hook(lambda grad: grad * 0.5)
    assert ig._find_capture_plan(text, dev) == "module or parameter hooks active"
    h_param.remove()

    h_post = trainable.register_post_accumulate_grad_hook(lambda _p: None)
    assert ig._find_capture_plan(text, dev) == "module or parameter hooks active"
    h_post.remove()
    assert isinstance(ig._find_capture_plan(text, dev), tuple)


def test_pending_guard_gc_release_grad_accum_and_autograd_raises(monkeypatch):
    model = _tiny_composite()
    backbone = model.model
    trainable = backbone.language_model.layers[0].self_attn.q_proj.linear.weight
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)
    captures: list[tuple[int, int]] = []

    def fake_capture(prepared, *plan):
        captures.append(tuple(prepared.input_ids.shape))
        return _fake_entry(prepared, *plan)

    monkeypatch.setattr(ig, "_capture_entry", fake_capture)

    assert ig.run_graphed_backbone(backbone, _named(1, 64), {}) is None
    out1 = ig.run_graphed_backbone(backbone, _named(1, 64), {})
    assert isinstance(out1, Inkling2LoopModelOutputWithPast)
    state = getattr(backbone, ig._GRAPH_STATE_ATTR)
    entry = next(iter(state.cache.values()))
    assert state.pending is True and entry.replays == 1

    # Any forward (same or other shape) while backward is pending stays eager and neither replays nor captures.
    assert ig.run_graphed_backbone(backbone, _named(1, 64), {}) is None
    assert ig.run_graphed_backbone(backbone, _named(1, 128), {}) is None
    assert ig.run_graphed_backbone(backbone, _named(1, 128), {}) is None
    assert entry.replays == 1 and captures == [(1, 64)]

    # First backward populates trainable.grad (= 0*2+1 = 1); next step seeds live grad (= 1*2+1 = 3).
    trainable.grad = None
    out1.last_hidden_state.sum().backward()
    assert state.pending is False and entry.bwd_graph.replays == 1
    assert trainable.grad is not None and torch.all(trainable.grad == 1.0)
    assert _step(backbone) is not None
    assert torch.all(trainable.grad == 3.0) and entry.replays == 2 and entry.bwd_graph.replays == 2

    # Dropping a graphed output without running backward releases pending on GC.
    dropped = ig.run_graphed_backbone(backbone, _named(1, 64), {})
    assert dropped is not None and state.pending is True
    del dropped
    assert state.pending is False

    # retain_graph=True: second backward through one forward raises naming HALO_INKLING2_CUDA_GRAPH=0 without replay.
    retained = ig.run_graphed_backbone(backbone, _named(1, 64), {})
    assert retained is not None
    loss_retained = retained.last_hidden_state.sum()
    loss_retained.backward(retain_graph=True)
    bwd_before = entry.bwd_graph.replays
    with pytest.raises(RuntimeError, match=f"{ig.INKLING2_CUDA_GRAPH_ENV}=0"):
        loss_retained.backward()
    assert entry.bwd_graph.replays == bwd_before and state.pending is False

    # create_graph=True raises naming HALO_INKLING2_CUDA_GRAPH=0 without replay and releases pending.
    higher_order = ig.run_graphed_backbone(backbone, _named(1, 64), {})
    assert higher_order is not None and state.pending is True
    with pytest.raises(RuntimeError, match=f"{ig.INKLING2_CUDA_GRAPH_ENV}=0"):
        higher_order.last_hidden_state.sum().backward(create_graph=True)
    assert entry.bwd_graph.replays == bwd_before and state.pending is False


def test_invalidation_for_mutations_child_swap_and_hooks(monkeypatch):
    model = _tiny_composite()
    backbone = model.model
    text = backbone.language_model
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)
    monkeypatch.setattr(ig, "MAX_CAPTURES_PER_BACKBONE", 12)
    captures: list[int] = []
    walks = 0
    real_plan = ig._find_capture_plan

    def counting_plan(mod, dev):
        nonlocal walks
        walks += 1
        return real_plan(mod, dev)

    def fake_capture(prepared, *plan):
        captures.append(len(plan[2]))
        return _fake_entry(prepared, *plan)

    monkeypatch.setattr(ig, "_find_capture_plan", counting_plan)
    monkeypatch.setattr(ig, "_capture_entry", fake_capture)

    sync_events: list[tuple[str, int]] = []

    class _SyncStream:
        def synchronize(self) -> None:
            state = getattr(backbone, ig._GRAPH_STATE_ATTR)
            sync_events.append(("sync", len(state.cache)))

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _SyncStream())

    assert _step(backbone) is None
    assert _step(backbone) is not None and len(captures) == 1
    assert _step(backbone) is not None and len(captures) == 1
    assert sync_events == []

    # 1) Same-length trainable swap (PEFT set_adapter): syncs caller stream before popping stale entry, then recaptures.
    q_w = text.layers[0].self_attn.q_proj.linear.weight
    k_w = text.layers[0].self_attn.k_proj.linear.weight
    q_w.requires_grad_(False)
    k_w.requires_grad_(True)
    assert _step(backbone) is not None and len(captures) == 2
    assert sync_events == [("sync", 1)]

    # 2) Storage rebind (p.data = ...), frozen in-place write, Parameter replacement, and PEFT merge_adapter().
    q_w.data = q_w.data.clone()
    assert _step(backbone) is not None and len(captures) == 3
    q_w.add_(0.0)
    assert _step(backbone) is not None and len(captures) == 4
    text.layers[0].self_attn.q_proj.linear._parameters["weight"] = nn.Parameter(
        q_w.detach().clone(), requires_grad=False
    )
    assert _step(backbone) is not None and len(captures) == 5
    text.layers[0].self_attn.q_proj.merged_adapters = ["default"]
    assert _step(backbone) is not None and len(captures) == 6
    text.layers[0].self_attn.q_proj.merged_adapters = []
    assert _step(backbone) is not None and len(captures) == 7

    # 3) Added/removed child module AND replacing a child module with one of the same count.
    text.layers[0].add_module("_extra", nn.Linear(2, 2).requires_grad_(False))
    assert _step(backbone) is not None and len(captures) == 8
    del text.layers[0]._modules["_extra"]
    assert _step(backbone) is not None and len(captures) == 9
    text.layers[1] = copy.deepcopy(text.layers[1])
    assert _step(backbone) is not None and len(captures) == 10

    # 4) Allowed PEFT/GC hook keeps hitting the cache without syncing.
    syncs_before_allowed = len(sync_events)
    model.enable_input_require_grads()
    assert _step(backbone) is not None and len(captures) == 10 and len(sync_events) == syncs_before_allowed

    # 5) Post-capture param hook invalidates (syncing before pop) and marks key failed so later calls stop walking.
    walks_before_hook = walks
    hook = k_w.register_hook(lambda grad: grad * 0.5)
    assert _step(backbone) is None and len(captures) == 10 and walks == walks_before_hook + 1
    assert len(sync_events) == syncs_before_allowed + 1
    assert _step(backbone) is None and walks == walks_before_hook + 1
    hook.remove()


def test_miss_path_cap_refusal_and_fatal_capture_error(monkeypatch, caplog):
    model = _tiny_composite()
    backbone = model.model
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(ig, "get_global_world_size", lambda: 1)

    captured: list[tuple[int, int]] = []
    walks = 0
    real_plan = ig._find_capture_plan

    def counting_plan(mod, dev):
        nonlocal walks
        walks += 1
        return real_plan(mod, dev)

    def fake_capture(prepared, *plan):
        captured.append(tuple(prepared.input_ids.shape))
        return _fake_entry(prepared, *plan)

    monkeypatch.setattr(ig, "_find_capture_plan", counting_plan)
    monkeypatch.setattr(ig, "_capture_entry", fake_capture)
    caplog.set_level(logging.INFO, logger=ig.logger.name)

    # Varying shapes never capture and never walk the module tree.
    for seq in (32, 48, 64, 32, 80):
        assert _step(backbone, seq) is None
    assert captured == [] and walks == 0

    # Two consecutive (1, 64) calls capture with arange static_pos (restarts=False); cap of 2 keeps 64 & 128 resident.
    assert _step(backbone, 64) is None and _step(backbone, 64) is not None
    state = getattr(backbone, ig._GRAPH_STATE_ATTR)
    entry_64 = next(iter(state.cache.values()))
    assert torch.equal(entry_64.static_pos, torch.arange(64, dtype=torch.long).unsqueeze(0))
    assert cached_positions_restart(entry_64.static_pos) is False
    assert any("Captured Inkling 2 CUDA graph" in r.message for r in caplog.records)
    assert _step(backbone, 128) is None and _step(backbone, 128) is not None
    assert _step(backbone, 192) is None and _step(backbone, 192) is None
    assert _step(backbone, 64) is not None and _step(backbone, 128) is not None
    assert captured == [(1, 64), (1, 128)] and walks == 2 and len(state.cache) == ig.MAX_CAPTURES_PER_BACKBONE

    # Static plan refusal logs the reason once per shape and records failed_keys so later calls stop walking.
    model_ineligible = _tiny_composite()
    model_ineligible.model.language_model.add_module("_drop", nn.Dropout(0.1))
    caplog.clear()
    walks_before = walks
    for _ in range(5):
        assert _step(model_ineligible.model, 64) is None
    assert walks == walks_before + 1
    skip_logs = [r.message for r in caplog.records if "Skipping Inkling 2 CUDA graph capture" in r.message]
    assert len(skip_logs) == 1 and "dropout p > 0" in skip_logs[0]

    # Capture refusal (_capture_entry returns None) records failed_keys and stays eager without retrying.
    model_refused = _tiny_composite()
    refusal_calls = 0

    def refuse_capture(*_a):
        nonlocal refusal_calls
        refusal_calls += 1
        return None

    monkeypatch.setattr(ig, "_capture_entry", refuse_capture)
    for _ in range(4):
        assert _step(model_refused.model, 256) is None
    assert refusal_calls == 1

    # Fatal capture error inside _capture_entry propagates out of run_graphed_backbone rather than falling back.
    model_fatal = _tiny_composite()

    def fatal_capture(*_a):
        raise RuntimeError(f"aborted capture; {ig.INKLING2_CUDA_GRAPH_ENV}=0")

    monkeypatch.setattr(ig, "_capture_entry", fatal_capture)
    assert _step(model_fatal.model, 256) is None
    with pytest.raises(RuntimeError, match=f"{ig.INKLING2_CUDA_GRAPH_ENV}=0"):
        _step(model_fatal.model, 256)


def test_capture_entry_sync_debug_refusal_and_fatal_graph_error(monkeypatch, caplog):
    """Exercise _capture_entry's Warmup-2 sync-debug refusal and fatal torch.cuda.graph error on CPU with mocks."""

    class _FakeStream:
        def __init__(self, device=None) -> None:
            self.waited: list[_FakeStream] = []

        def wait_stream(self, other) -> None:
            self.waited.append(other)

    class _DummyText(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4))
            self.calls = 0

        def forward(
            self,
            input_ids,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            output_attentions=None,
            output_hidden_states=None,
            output_router_logits=None,
            return_dict=None,
        ):
            self.calls += 1
            assert use_cache is False
            assert output_attentions is False
            assert output_hidden_states is False
            assert output_router_logits is False
            assert return_dict is True
            if sync_state["mode"] == "error" and fail_mode["on_sync"]:
                raise RuntimeError("called a synchronizing CUDA operation")
            hidden = input_ids.float().unsqueeze(-1).expand(-1, -1, 4) @ self.w
            return type("Out", (), {"last_hidden_state": hidden})()

    orig_stream = _FakeStream()
    set_streams: list[_FakeStream] = []
    sync_state = {"mode": 0, "history": []}
    fail_mode = {"on_sync": True, "graph_entered": False}

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: orig_stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _FakeStream(device))
    monkeypatch.setattr(torch.cuda, "set_stream", lambda s: set_streams.append(s))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: sync_state["mode"])

    def _set_sync(mode):
        sync_state["mode"] = mode
        sync_state["history"].append(mode)

    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", _set_sync)

    @contextlib.contextmanager
    def _fake_graph_ctx(*_a, **_kw):
        fail_mode["graph_entered"] = True
        raise RuntimeError("cudaErrorStreamCaptureInvalidated")
        yield

    monkeypatch.setattr(torch.cuda, "graph", _fake_graph_ctx)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda.graphs, "graph_pool_handle", lambda: (0, 1))

    # 1) Warmup 2 sync raises under sync_debug_mode("error") -> refuses cleanly before torch.cuda.graph, drains stream.
    text = _DummyText()
    saved_grad = torch.full_like(text.w, 7.0)
    text.w.grad = saved_grad
    ids = torch.zeros(1, 8, dtype=torch.long)
    prepared = ig._PreparedGraphCall(text, Inkling2LoopModelOutputWithPast, ids, None, ("k",), False)
    caplog.set_level(logging.WARNING, logger=ig.logger.name)
    entry = ig._capture_entry(prepared, (text,), ("fp",), (text.w,))
    assert entry is None
    assert fail_mode["graph_entered"] is False
    assert sync_state["mode"] == 0 and sync_state["history"] == ["error", 0]
    assert len(orig_stream.waited) == 1 and set_streams == [orig_stream]
    assert text.w.grad is saved_grad
    assert any(f"{ig.INKLING2_CUDA_GRAPH_ENV}=0" in r.message for r in caplog.records)

    # 2) Sync-clean warmups enter torch.cuda.graph; error there is fatal and restores stream + grad.
    fail_mode["on_sync"] = False
    set_streams.clear()
    with pytest.raises(RuntimeError, match=f"{ig.INKLING2_CUDA_GRAPH_ENV}=0"):
        ig._capture_entry(prepared, (text,), ("fp",), (text.w,))
    assert fail_mode["graph_entered"] is True
    assert set_streams == [orig_stream] and text.w.grad is saved_grad

    # 3) Real Inkling2LoopTextModel with config.return_dict=False + output flags True still succeeds in forward_text
    # when caller kwargs override them to the graph-required values (regression test for tuple crash on warmup 1).
    real_model = _tiny_composite()
    real_text = real_model.model.language_model
    real_text.config.return_dict = False
    real_text.config.output_hidden_states = True
    real_text.config.output_router_logits = True
    overrides = {
        "return_dict": True,
        "output_attentions": False,
        "output_hidden_states": False,
        "output_router_logits": False,
    }
    with monkeypatch.context() as prep_mp:
        prep_mp.setattr(torch.Tensor, "is_cuda", True)
        prep_mp.setattr(ig, "get_global_world_size", lambda: 1)
        real_prepared = ig._prepare_graph_call(real_model.model, _named(1, 16), overrides)
    assert real_prepared is not None
    real_trainable = tuple(p for p in real_text.parameters() if p.requires_grad)

    @contextlib.contextmanager
    def _ok_graph_ctx(*_a, **_kw):
        yield

    monkeypatch.setattr(torch.cuda, "graph", _ok_graph_ctx)
    entry_real = ig._capture_entry(real_prepared, tuple(real_text.modules()), ("fp",), real_trainable)
    assert entry_real is not None and entry_real.static_out.shape[:2] == (1, 16)


def test_fingerprint_tracks_real_peft_lora_merge_unmerge():
    class _TinyProj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)

    peft_model = get_peft_model(_TinyProj(), LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]))
    mods = tuple(peft_model.modules())
    lora_mods = [m for m in mods if "merged_adapters" in m.__dict__]
    assert len(lora_mods) == 1 and lora_mods[0].__dict__["merged_adapters"] == []

    fp_before = ig._fingerprint(mods)
    assert fp_before is not None

    peft_model.merge_adapter()
    fp_merged = ig._fingerprint(mods)
    assert fp_merged is not None and fp_merged != fp_before

    peft_model.unmerge_adapter()
    fp_unmerged = ig._fingerprint(mods)
    assert fp_unmerged == fp_before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
