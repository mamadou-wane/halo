#!/usr/bin/env python
"""CPU tests for Inkling 2 memory-budgeted per-pass selective gradient checkpointing and compact-bias recompute."""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.kernels.relative_attention import (
    build_row_mask,
    relative_sink_attention,
    relative_sink_attention_from_rel_states,
)
from halo.models.families import inkling2_checkpointing as ic
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
DEPTH = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
EXPECTED_PASSES = tuple(PASSES if START <= index < END else 1 for index in range(DEPTH))
BATCH, SEQ = 1, 24


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _tiny_loop_model(seed: int = 0):
    torch.manual_seed(seed)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    return model.train()


def _tiny_text_model(seed: int = 0):
    torch.manual_seed(seed)
    return tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]).train()


def _input_ids(seed: int = 1, batch: int = BATCH, seq: int = SEQ) -> torch.Tensor:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    return torch.randint(0, vocab, (batch, seq), generator=torch.Generator().manual_seed(seed))


def _count_mlp_calls(model) -> dict[int, int]:
    calls = dict.fromkeys(range(len(model.model.layers)), 0)
    for index, layer in enumerate(model.model.layers):
        layer.mlp.register_forward_hook(lambda *_, index=index: calls.__setitem__(index, calls[index] + 1))
    return calls


def _mini_like_config() -> SimpleNamespace:
    return SimpleNamespace(
        num_hidden_layers=24,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        hidden_size=2304,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        sliding_window=1024,
        rel_extent=1024,
        relative_position_bias_dim=16,
        num_experts_per_tok=8,
        moe_intermediate_size=1152,
        num_routed_experts=128,
    )


def _mini_like_specs() -> tuple[ic._PassSpec, ...]:
    cfg = _mini_like_config()
    layers = [
        SimpleNamespace(attention_type="full_attention" if idx in (5, 11, 17, 23) else "sliding_attention")
        for idx in range(cfg.num_hidden_layers)
    ]
    fake_model = SimpleNamespace(config=cfg, layers=layers)
    return ic.enumerate_pass_specs(fake_model)


def test_enumerate_pass_specs_loop_and_non_loop():
    loop_model = _tiny_loop_model()
    specs = ic.enumerate_pass_specs(loop_model.model)
    assert len(specs) == sum(EXPECTED_PASSES)
    # Pre-loop + loop pass 0 have has_messages=False; loop passes 1..PASSES-1 have has_messages=True; post-loop False.
    n_pre = START
    n_loop = END - START
    for idx in range(n_pre + n_loop):
        assert specs[idx].has_messages is False
    for idx in range(n_pre + n_loop, n_pre + PASSES * n_loop):
        assert specs[idx].has_messages is True
    for idx in range(n_pre + PASSES * n_loop, len(specs)):
        assert specs[idx].has_messages is False

    non_loop = _tiny_text_model()
    non_loop_specs = ic.enumerate_pass_specs(non_loop.model)
    assert len(non_loop_specs) == len(non_loop.model.layers)
    assert all(not s.has_messages for s in non_loop_specs)

    mini_specs = _mini_like_specs()
    assert len(mini_specs) == 48
    assert sum(1 for s in mini_specs if s.is_full) == 8


def test_selector_prioritizes_full_attention_on_long_sequences_and_recompute_bias_saves_memory():
    cfg = _mini_like_config()
    specs = _mini_like_specs()

    # Compact bias recompute cuts per-pass memory by > 45 KiB/tok (1.4+ GiB/pass at 32k).
    bytes_with_recompute = ic.estimate_pass_bytes(
        32768, cfg, specs[5], dtype_bytes=2, fp8_active=True, recompute_bias=True, rel_dim=16
    )
    bytes_without_recompute = ic.estimate_pass_bytes(
        32768, cfg, specs[5], dtype_bytes=2, fp8_active=True, recompute_bias=False, rel_dim=16
    )
    saved_per_tok = (bytes_without_recompute - bytes_with_recompute) / 32768
    assert saved_per_tok >= 45_000, f"expected >=45 KiB/tok saved by bias recompute, got {saved_per_tok:.1f}"

    # At 32768x1 with budget fitting 4 passes (~28 GiB extra), only full-attention passes are picked first.
    total = int(275.3 * (1 << 30))
    step0_used = int(151.0 * (1 << 30))
    keep, summary = ic.select_uncheckpointed_passes(
        specs,
        batch_size=1,
        seq_len=32768,
        config=cfg,
        free_bytes=total - step0_used,
        total_bytes=total,
        model_param_bytes=51 << 30,
        dtype_bytes=2,
        fp8_active=True,
        recompute_bias=True,
        rel_dim=16,
    )
    assert summary["uncheckpointed"] == 4
    selected_specs = [s for s, flag in zip(specs, keep, strict=True) if flag]
    assert all(s.is_full for s in selected_specs), f"expected only full-attn passes first, got {selected_specs}"


def test_selector_enforces_large_point_base_ceiling_and_gpu_headroom():
    cfg = _mini_like_config()
    specs = _mini_like_specs()
    b300_total = int(275.3 * (1 << 30))
    param_bytes = 51 << 30

    # Measured base db5cca3f peaks: 32k -> 189.0 GiB alloc / 202.6 GiB res; 49k -> 258.9 GiB alloc / 261.3 GiB res.
    # Each tuple: batch, seq, step0_used_gib, max_allowed_peak_gib, expect_min_passes.
    cases = [
        (1, 1024, 79.0, 220.5, 48),
        (1, 8192, 97.0, 220.5, 40),
        (1, 16384, 115.0, 220.5, 20),
        (1, 32768, 128.0, 185.0, 5),  # strictly below base's 189.0 GiB alloc / 202.6 GiB res
        (32, 1024, 125.0, 185.0, 6),  # strictly below base's 189.0 GiB alloc / 202.8 GiB res
        (12, 4096, 152.0, 220.5, 5),  # strictly below base's 258.9 GiB alloc / 261.3 GiB res
        (3, 16384, 152.0, 220.5, 5),  # strictly below base's 258.9 GiB alloc / 261.3 GiB res
        (1, 65536, 180.0, 220.5, 2),  # hidden 64k stays under 80% ceiling
        (1, 98304, 228.0, 228.0, 0),  # hidden huge point -> automatic 0/48 fallback
    ]
    for batch, seq, used_gib, max_peak_gib, min_passes in cases:
        step0_used = int(used_gib * (1 << 30))
        keep, summary = ic.select_uncheckpointed_passes(
            specs,
            batch_size=batch,
            seq_len=seq,
            config=cfg,
            free_bytes=b300_total - step0_used,
            total_bytes=b300_total,
            model_param_bytes=param_bytes,
            dtype_bytes=2,
            fp8_active=True,
            recompute_bias=True,
            rel_dim=16,
        )
        assert summary["uncheckpointed"] >= min_passes, f"{seq}x{batch}: {summary}"
        predicted_peak = used_gib + summary["est_extra_gib"]
        assert predicted_peak <= max_peak_gib + 0.05, (
            f"{seq}x{batch}: predicted peak {predicted_peak:.2f} GiB exceeded cap {max_peak_gib:.2f} GiB ({summary})"
        )
        if min_passes == 0:
            assert not any(keep)

    # On a 96 GiB GPU with 76 GiB already used (> 78% ceiling), automatically falls back to 0/48.
    rtx_total = 96 << 30
    keep_96, summary_96 = ic.select_uncheckpointed_passes(
        specs,
        batch_size=1,
        seq_len=8192,
        config=cfg,
        free_bytes=20 << 30,
        total_bytes=rtx_total,
        model_param_bytes=param_bytes,
        dtype_bytes=2,
        fp8_active=False,
        recompute_bias=True,
        rel_dim=16,
    )
    assert not any(keep_96)
    assert summary_96["uncheckpointed"] == 0


def test_per_pass_toggling_on_looped_layer_and_flag_restoration():
    """Verify individual passes of a looped layer can be uncheckpointed while sibling passes stay checkpointed,
    and every layer's ``gradient_checkpointing`` flag is always restored to True."""
    model = _tiny_loop_model(seed=3)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    specs = ic.enumerate_pass_specs(model.model)
    cfg = model.model.config
    tokens = BATCH * SEQ

    # Craft a synthetic GPU memory probe whose extra budget fits the 8 non-message passes (including pass 0 of every
    # looped layer) while leaving message-gated loop passes 1..2 of those SAME physical looped layers checkpointed!
    non_msg_costs = [
        ic.estimate_pass_bytes(
            tokens, cfg, s, dtype_bytes=4, fp8_active=False, recompute_bias=True, rel_dim=ic._rel_bias_dim(model.model)
        )
        for s in specs
        if not s.has_messages
    ]
    partial_budget = sum(non_msg_costs)
    total = 32 << 30
    ceiling = min(int(total * ic._SMALL_GPU_FRACTION), total - ic._SMALL_GPU_MIN_RESERVE_BYTES)
    graph_reserve = tokens * ic._GRAPH_RESERVE_BYTES_PER_TOKEN
    step0_used = ceiling - graph_reserve - partial_budget
    setattr(model.model, ic._MEMORY_PROBE_ATTR, lambda _dev: (total - step0_used, total, step0_used))

    calls = _count_mlp_calls(model)
    ids = _input_ids()

    # Step 0 calibrates under full checkpointing: every pass runs twice (1 fwd + 1 recompute).
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)
    assert all(layer.gradient_checkpointing is True for layer in model.model.layers)

    # Step 1 uncheckpoints pass 0 of looped layers (1 call) while keeping loop passes 1..2 checkpointed (2 calls each)!
    for k in calls:
        calls[k] = 0
    model.zero_grad(set_to_none=True)
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    state = getattr(model.model, ic._STATE_ATTR)
    plan = next(iter(state.plans.values()))
    assert 0 < sum(plan) < len(specs), f"expected partial plan, got {sum(plan)}/{len(specs)}"
    # Verify at least one looped physical layer had BOTH an uncheckpointed pass AND a checkpointed pass in the same step.
    looped_layer_flags: dict[int, set[bool]] = {}
    for spec, unckpt in zip(specs, plan, strict=True):
        if START <= spec.layer_idx < END:
            looped_layer_flags.setdefault(spec.layer_idx, set()).add(unckpt)
    assert any(flags == {True, False} for flags in looped_layer_flags.values()), (
        f"expected mixed pass checkpointing on a looped layer, got {looped_layer_flags}"
    )
    expected_step1 = [2 * count for count in EXPECTED_PASSES]
    for spec, unckpt in zip(specs, plan, strict=True):
        if unckpt:
            expected_step1[spec.layer_idx] -= 1
    assert tuple(calls.values()) == tuple(expected_step1)
    assert all(layer.gradient_checkpointing is True for layer in model.model.layers)


def test_exact_forward_and_gradient_parity_vs_full_checkpointing():
    base_model = _tiny_loop_model(seed=11)
    base_model.config.use_cache = False
    sel_model = copy.deepcopy(base_model)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    sel_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    # Ample VRAM so sel_model uncheckpoints all passes on Step 1+.
    total = 256 << 30
    setattr(sel_model.model, ic._MEMORY_PROBE_ATTR, lambda _dev: (200 << 30, total, 40 << 30))

    ids0 = _input_ids(seed=10)
    ids1 = _input_ids(seed=11)

    with patch.dict(os.environ, {ic.INKLING2_PER_PASS_GC_ENV: "0"}):
        base_model.zero_grad(set_to_none=True)
        base_model(input_ids=ids0, labels=ids0, use_cache=False).loss.backward()
        base_model.zero_grad(set_to_none=True)
        loss_base = base_model(input_ids=ids1, labels=ids1, use_cache=False).loss
        loss_base.backward()

    with patch.dict(os.environ, {ic.INKLING2_PER_PASS_GC_ENV: "1"}):
        sel_model.zero_grad(set_to_none=True)
        sel_model(input_ids=ids0, labels=ids0, use_cache=False).loss.backward()
        sel_model.zero_grad(set_to_none=True)
        loss_sel = sel_model(input_ids=ids1, labels=ids1, use_cache=False).loss
        loss_sel.backward()

    state = getattr(sel_model.model, ic._STATE_ATTR)
    assert all(next(iter(state.plans.values()))), "expected all passes uncheckpointed with 200 GiB free"
    torch.testing.assert_close(loss_sel, loss_base, rtol=1e-5, atol=1e-6)
    for (name, p_base), (_, p_sel) in zip(base_model.named_parameters(), sel_model.named_parameters(), strict=True):
        assert p_base.grad is not None and p_sel.grad is not None, f"missing grad on {name}"
        torch.testing.assert_close(p_sel.grad, p_base.grad, rtol=1e-4, atol=1e-5, msg=f"grad mismatch on {name}")


def test_low_vram_automatic_fallback_to_full_checkpointing():
    model = _tiny_loop_model(seed=5)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    # Tight VRAM: only 4 GiB free on a 96 GiB device -> step0_used = 92 GiB > ceiling -> 0 passes uncheckpointed.
    setattr(model.model, ic._MEMORY_PROBE_ATTR, lambda _dev: (4 << 30, 96 << 30, 88 << 30))

    calls = _count_mlp_calls(model)
    ids = _input_ids()
    # Step 0 calibrates; Step 1 sees no headroom and falls back to full checkpointing.
    for _ in range(2):
        for k in calls:
            calls[k] = 0
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)

    state = getattr(model.model, ic._STATE_ATTR)
    plan = next(iter(state.plans.values()))
    assert not any(plan), f"expected 0 uncheckpointed passes under low VRAM, got {plan}"


def test_oom_triggers_automatic_permanent_fallback_to_full_checkpointing():
    model = _tiny_loop_model(seed=7)
    model.config.use_cache = False
    ref_model = copy.deepcopy(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    ref_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    setattr(model.model, ic._MEMORY_PROBE_ATTR, lambda _dev: (200 << 30, 256 << 30, 40 << 30))

    calls = _count_mlp_calls(model)
    ids = _input_ids(seed=17)

    # Step 0 calibrates cleanly under full checkpointing.
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)

    # Inject an OOM whenever looped layer 2 runs uncheckpointed on Step 1.
    target_layer = model.model.layers[START]
    orig_fwd = target_layer.forward
    oom_injections = {"count": 0}

    def oom_when_uncheckpointed(*args, **kwargs):
        if ic.is_current_pass_uncheckpointed():
            oom_injections["count"] += 1
            raise torch.OutOfMemoryError("simulated OOM on uncheckpointed pass")
        return orig_fwd(*args, **kwargs)

    # Step 1 hits simulated OOM, permanently falls back to full checkpointing, and succeeds with exact gradients.
    model.zero_grad(set_to_none=True)
    with patch.object(target_layer, "forward", side_effect=oom_when_uncheckpointed):
        loss_recovered = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss_recovered.backward()

    state = getattr(model.model, ic._STATE_ATTR)
    assert oom_injections["count"] == 1
    assert state.oom_fallbacks == 1
    assert not any(next(iter(state.plans.values()))), "shape plan must be permanently reverted to full checkpointing"
    assert all(layer.gradient_checkpointing is True for layer in model.model.layers)

    with patch.dict(os.environ, {ic.INKLING2_PER_PASS_GC_ENV: "0"}):
        ref_model.zero_grad(set_to_none=True)
        loss_ref = ref_model(input_ids=ids, labels=ids, use_cache=False).loss
        loss_ref.backward()
    torch.testing.assert_close(loss_recovered, loss_ref, rtol=1e-5, atol=1e-6)

    # Step 2 runs directly in full checkpointing without triggering OOM again.
    for k in calls:
        calls[k] = 0
    model.zero_grad(set_to_none=True)
    with patch.object(target_layer, "forward", side_effect=oom_when_uncheckpointed):
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert oom_injections["count"] == 1, "permanent fallback must not retry uncheckpointed passes"
    assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)


def test_eligibility_guards_respect_env_every_n_layers_cache_eval_and_world_size():
    ids = _input_ids()

    # 1. Opt-out env flag HALO_INKLING2_PER_PASS_GC=0 disables cleanly.
    m_env = _tiny_loop_model(seed=20)
    m_env.config.use_cache = False
    m_env.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    setattr(m_env.model, ic._MEMORY_PROBE_ATTR, lambda _dev: (200 << 30, 256 << 30, 40 << 30))
    calls = _count_mlp_calls(m_env)
    with patch.dict(os.environ, {ic.INKLING2_PER_PASS_GC_ENV: "0"}):
        for _ in range(2):
            for k in calls:
                calls[k] = 0
            m_env.zero_grad(set_to_none=True)
            m_env(input_ids=ids, labels=ids, use_cache=False).loss.backward()
            assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)

    # 2. Explicit every_n_layers=2 policy is never overridden.
    m_every2 = _tiny_loop_model(seed=21)
    m_every2.config.use_cache = False
    m_every2.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True}, every_n_layers=2)
    setattr(m_every2.model, ic._MEMORY_PROBE_ATTR, lambda _dev: (200 << 30, 256 << 30, 40 << 30))
    flags_before = [layer.gradient_checkpointing for layer in m_every2.model.layers]
    assert any(not f for f in flags_before) and any(flags_before)
    for _ in range(2):
        m_every2.zero_grad(set_to_none=True)
        m_every2(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert [layer.gradient_checkpointing for layer in m_every2.model.layers] == flags_before
    assert getattr(m_every2.model, ic._STATE_ATTR, None) is None

    # 3. Multi-GPU (world_size > 1) stays untouched to avoid cross-rank divergence.
    m_dist = _tiny_loop_model(seed=22)
    m_dist.config.use_cache = False
    m_dist.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    setattr(m_dist.model, ic._MEMORY_PROBE_ATTR, lambda _dev: (200 << 30, 256 << 30, 40 << 30))
    with patch.object(ic, "get_global_world_size", return_value=2):
        for _ in range(2):
            m_dist.zero_grad(set_to_none=True)
            m_dist(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert getattr(m_dist.model, ic._STATE_ATTR, None) is None

    # 4. Eval / use_cache / config.use_cache=True / offload stay untouched.
    m_guard = _tiny_loop_model(seed=23)
    m_guard.config.use_cache = False
    m_guard.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    setattr(m_guard.model, ic._MEMORY_PROBE_ATTR, lambda _dev: (200 << 30, 256 << 30, 40 << 30))
    assert ic._check_eligibility(m_guard.model, ids, None, cache=object(), use_cache=False) is None
    assert ic._check_eligibility(m_guard.model, ids, None, cache=None, use_cache=True) is None
    m_guard.config.use_cache = True
    assert ic._check_eligibility(m_guard.model, ids, None, cache=None, use_cache=None) is None
    m_guard.config.use_cache = False
    m_guard.eval()
    assert ic._check_eligibility(m_guard.model, ids, None, cache=None, use_cache=False) is None
    m_guard.train()

    def _fake_offload_checkpoint(fn, *a, **kw):
        return fn(*a, **kw)

    m_guard.model.layers[0]._gradient_checkpointing_func = _fake_offload_checkpoint
    assert ic._check_eligibility(m_guard.model, ids, None, cache=None, use_cache=False) is None


@pytest.mark.parametrize("train_proj", [False, True])
def test_relative_sink_attention_from_rel_states_cpu_parity(train_proj: bool):
    torch.manual_seed(42)
    b, s, h, kv_h, d, d_rel, extent = 2, 19, 4, 2, 16, 6, 8
    q = torch.randn(b, s, h, d, dtype=torch.float32, requires_grad=True)
    k = torch.randn(b, s, kv_h, d, dtype=torch.float32, requires_grad=True)
    v = torch.randn(b, s, kv_h, d, dtype=torch.float32, requires_grad=True)
    rel_states = torch.randn(b, s, h, d_rel, dtype=torch.float32, requires_grad=True)
    rel_proj = torch.randn(d_rel, extent, dtype=torch.float32, requires_grad=train_proj)
    sinks = torch.randn(b, s, h, dtype=torch.float32, requires_grad=True)
    pos = torch.cat([torch.arange(9), torch.arange(s - 9)]).unsqueeze(0).expand(b, -1).contiguous()
    mask = build_row_mask(pos, extent, None, b)
    scale = d**-0.5
    grad_out = torch.randn(b, s, h, d, dtype=torch.float32)

    # Reference via explicit materialized bias.
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    rs_ref = rel_states.detach().clone().requires_grad_(True)
    rp_ref = rel_proj.detach().clone().requires_grad_(train_proj)
    sk_ref = sinks.detach().clone().requires_grad_(True)
    out_ref = relative_sink_attention(q_ref, k_ref, v_ref, torch.matmul(rs_ref, rp_ref), sk_ref, mask, scale)
    out_ref.backward(grad_out)

    # Compact rel_states + rel_proj path.
    out_new = relative_sink_attention_from_rel_states(q, k, v, rel_states, rel_proj, sinks, mask, scale)
    out_new.backward(grad_out)

    torch.testing.assert_close(out_new, out_ref, rtol=1e-6, atol=1e-6)
    for got, ref in (
        (q.grad, q_ref.grad),
        (k.grad, k_ref.grad),
        (v.grad, v_ref.grad),
        (rel_states.grad, rs_ref.grad),
        (sinks.grad, sk_ref.grad),
    ):
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    if train_proj:
        torch.testing.assert_close(rel_proj.grad, rp_ref.grad, rtol=1e-5, atol=1e-6)


def test_composite_peft_lora_with_scoped_gc_parity_and_oom_fallback():
    """Verify the production composite PeftModel(Inkling2LoopForConditionalGeneration) + scoped GC hierarchy."""
    torch.manual_seed(123)
    base = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    excite_messages(base)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()

    ref = copy.deepcopy(model)
    text_backbone = model.base_model.model.model.language_model
    setattr(text_backbone, ic._MEMORY_PROBE_ATTR, lambda _dev: (200 << 30, 256 << 30, 40 << 30))

    ids0 = _input_ids(seed=31)
    ids1 = _input_ids(seed=32)

    # Step 0 calibrates, Step 1 runs all passes uncheckpointed; verify exact LoRA grad parity vs full checkpointing.
    with patch.dict(os.environ, {ic.INKLING2_PER_PASS_GC_ENV: "0"}):
        ref.zero_grad(set_to_none=True)
        ref(input_ids=ids0, labels=ids0, use_cache=False).loss.backward()
        ref.zero_grad(set_to_none=True)
        loss_ref = ref(input_ids=ids1, labels=ids1, use_cache=False).loss
        loss_ref.backward()

    with patch.dict(os.environ, {ic.INKLING2_PER_PASS_GC_ENV: "1"}):
        model.zero_grad(set_to_none=True)
        model(input_ids=ids0, labels=ids0, use_cache=False).loss.backward()
        model.zero_grad(set_to_none=True)
        loss_sel = model(input_ids=ids1, labels=ids1, use_cache=False).loss
        loss_sel.backward()

    state = getattr(text_backbone, ic._STATE_ATTR)
    assert all(next(iter(state.plans.values()))), "expected all passes uncheckpointed on composite PEFT model"
    torch.testing.assert_close(loss_sel, loss_ref, rtol=1e-5, atol=1e-6)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    ref_trainable = {n: p for n, p in ref.named_parameters() if p.requires_grad}
    assert trainable
    for name, param in trainable:
        assert param.grad is not None and ref_trainable[name].grad is not None
        torch.testing.assert_close(param.grad, ref_trainable[name].grad, rtol=1e-4, atol=1e-5, msg=name)
