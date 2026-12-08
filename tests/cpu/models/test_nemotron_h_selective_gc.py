"""CPU tests for tiered selective gradient checkpointing on Nemotron-H."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.entrypoints.script import _SELECTIVE_GC_MAX_CONFIG_TOKENS, allows_nemotron_selective_gc
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import (
    _SELECTIVE_GC_ALL_LAYERS_MAX_TOKENS,
    _SELECTIVE_GC_MAX_HIDDEN_SIZE,
    _SELECTIVE_GC_MAX_LAYERS,
    _SELECTIVE_GC_MAX_REAL_TOKENS,
    _SELECTIVE_GC_PARTIAL_MOE_MAX_TOKENS,
    _select_layers_to_skip_gc,
    apply_nemotron_h_patches,
    is_selective_gc_enabled,
    set_selective_gc_enabled,
    set_selective_gc_max_tokens_reducer,
    uses_nemotron_selective_gc,
)
from halo.trainers.grpo.offline.trainer import _MAX_SINGLE_PACKED_OFFLINE_TOKENS

REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeOfflineGRPOTrainer:
    pass


_FakeOfflineGRPOTrainer.__name__ = "OfflineGRPOTrainer"


class _FakeSFTTrainer:
    pass


_FakeSFTTrainer.__name__ = "HaloSFTTrainer"


def _make_tiny_nemotron(use_reentrant: bool = True) -> NemotronHForCausalLM:
    apply_nemotron_h_patches()
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=64,
        moe_latent_size=None,
        num_hidden_layers=6,
        layers_block_type=["linear_attention", "moe", "full_attention", "moe", "linear_attention", "moe"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=8,
        n_groups=2,
        ssm_state_size=8,
        chunk_size=8,
        conv_kernel=4,
        expand=2,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        use_cache=False,
        attn_implementation="eager",
    )
    torch.manual_seed(17)
    model = NemotronHForCausalLM(cfg).float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    model.train()
    return model


def _count_layer_calls(model: NemotronHForCausalLM) -> tuple[dict[str, list[int]], list]:
    counts: dict[str, list[int]] = {"linear_attention": [], "full_attention": [], "moe": []}
    handles = []
    for layer in model.model.layers:
        btype = layer.block_type
        idx = len(counts[btype])
        counts[btype].append(0)

        def _hook(_mod, _args, *, _b=btype, _i=idx):
            counts[_b][_i] += 1

        handles.append(layer.mixer.register_forward_pre_hook(_hook))
    return counts, handles


def _offline_cfg(
    *,
    batch: int = 8,
    max_prompt: int | None = 512,
    max_completion: int | None = 6144,
    chunked: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        use_chunked_grpo_logprobs=chunked,
        per_device_train_batch_size=batch,
        max_prompt_length=max_prompt,
        max_completion_length=max_completion,
    )


def _parallel_cfg(*, cp: bool = False, pp: bool = False) -> SimpleNamespace:
    return SimpleNamespace(is_cp_mode=cp, is_pp_mode=pp)


def _model_cfg(*, attn: str | None = None, use_peft: bool = False) -> SimpleNamespace:
    return SimpleNamespace(attn_implementation=attn, use_peft=use_peft)


@pytest.fixture(autouse=True)
def _reset_selective_gc_state():
    set_selective_gc_enabled(False)
    set_selective_gc_max_tokens_reducer(None)
    try:
        yield
    finally:
        set_selective_gc_enabled(False)
        set_selective_gc_max_tokens_reducer(None)


@pytest.mark.cpu
def test_config_gate_agrees_with_single_packed_bin_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK", raising=False)
    assert _SELECTIVE_GC_MAX_CONFIG_TOKENS == _MAX_SINGLE_PACKED_OFFLINE_TOKENS == 56320

    # Main offline GRPO row (6144x8 -> 8 * (512 + 6144) = 53,248 <= 56,320) and exact single-bin cap -> ON.
    assert allows_nemotron_selective_gc(_FakeOfflineGRPOTrainer, _offline_cfg(), _model_cfg(), _parallel_cfg())
    assert allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer,
        _offline_cfg(batch=8, max_prompt=512, max_completion=6528),  # 8 * 7040 = 56,320
        _model_cfg(attn="flash_attention_3"),
        _parallel_cfg(),
    )
    assert allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer,
        _offline_cfg(batch=2, max_completion=4096),
        _model_cfg(attn="flash_attention_4"),
        _parallel_cfg(),
    )
    # Multi-bin configs (> 56,320) stay OFF so multiple live bin graphs never accumulate uncheckpointed MoEs.
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer,
        _offline_cfg(batch=8, max_prompt=512, max_completion=6529),  # 8 * 7041 = 56,328 > 56,320
        _model_cfg(),
        _parallel_cfg(),
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer,
        _offline_cfg(batch=8, max_prompt=512, max_completion=7168),  # 61,440 (2 bins)
        _model_cfg(),
        _parallel_cfg(),
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(batch=16, max_completion=6144), _model_cfg(), _parallel_cfg()
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(batch=8, max_completion=16384), _model_cfg(), _parallel_cfg()
    )
    # Non-offline-GRPO trainers, PEFT/LoRA, non-chunked, batch=1, CP, PP, eager/SDPA, unbounded -> OFF.
    assert not allows_nemotron_selective_gc(_FakeSFTTrainer, _offline_cfg(), _model_cfg(), _parallel_cfg())
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(), _model_cfg(use_peft=True), _parallel_cfg()
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(chunked=False), _model_cfg(), _parallel_cfg()
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(batch=1), _model_cfg(), _parallel_cfg()
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(), _model_cfg(), _parallel_cfg(cp=True)
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(), _model_cfg(), _parallel_cfg(pp=True)
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(), _model_cfg(attn="sdpa"), _parallel_cfg()
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(), _model_cfg(attn="eager"), _parallel_cfg()
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(max_completion=None), _model_cfg(), _parallel_cfg()
    )
    assert not allows_nemotron_selective_gc(
        _FakeOfflineGRPOTrainer, _offline_cfg(max_prompt=None), _model_cfg(), _parallel_cfg()
    )
    monkeypatch.setenv("HALO_OFFLINE_GRPO_PACK", "0")
    assert not allows_nemotron_selective_gc(_FakeOfflineGRPOTrainer, _offline_cfg(), _model_cfg(), _parallel_cfg())


@pytest.mark.cpu
def test_config_gate_matches_reference_yaml_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK", raising=False)
    grpo_yaml = yaml.safe_load(
        (REPO_ROOT / "scripts/benchmarks/reference/configs/nemotron-3.5-lightning-offline-grpo-ep8.yaml").read_text()
    )
    grpo_cfg = SimpleNamespace(
        use_chunked_grpo_logprobs=grpo_yaml["use_chunked_grpo_logprobs"],
        per_device_train_batch_size=8,
        max_prompt_length=grpo_yaml["max_prompt_length"],
        max_completion_length=6144,
    )
    assert allows_nemotron_selective_gc(_FakeOfflineGRPOTrainer, grpo_cfg, _model_cfg(), _parallel_cfg())

    for sft_name in ("nemotron-3.5-lightning-sft-ep8.yaml", "nemotron-3.5-lightning-sft-lora-ep8.yaml"):
        sft_yaml = yaml.safe_load((REPO_ROOT / "scripts/benchmarks/reference/configs" / sft_name).read_text())
        sft_cfg = SimpleNamespace(
            use_chunked_grpo_logprobs=sft_yaml.get("use_chunked_grpo_logprobs", False),
            per_device_train_batch_size=8,
            max_prompt_length=512,
            max_completion_length=6144,
        )
        assert not allows_nemotron_selective_gc(_FakeSFTTrainer, sft_cfg, _model_cfg(), _parallel_cfg())


@pytest.mark.cpu
@pytest.mark.parametrize("use_reentrant", [True, False])
def test_selective_gc_skips_all_tiers_bit_exact(monkeypatch: pytest.MonkeyPatch, use_reentrant: bool) -> None:
    monkeypatch.delenv("HALO_NEMOTRON_SELECTIVE_GC", raising=False)

    base_model = _make_tiny_nemotron(use_reentrant=use_reentrant)
    input_ids = torch.randint(0, 64, (1, 24))
    seq_idx = torch.tensor([[0] * 12 + [1] * 12], dtype=torch.int32)

    # Selective GC off (default fail-safe): all layers run 2x (forward + recompute).
    base_counts, base_handles = _count_layer_calls(base_model)
    set_selective_gc_enabled(False)
    base_loss = base_model(input_ids=input_ids, seq_idx=seq_idx).logits.square().mean()
    base_loss.backward()
    for h in base_handles:
        h.remove()
    assert base_counts == {"linear_attention": [2, 2], "full_attention": [2], "moe": [2, 2, 2]}

    # Verify every active tier against full checkpointing for call counts, flag restoration, and bit-exact gradients.
    monkeypatch.setattr(nemotron_h, "get_global_world_size", lambda: 8)
    tier_cases = [
        (
            _SELECTIVE_GC_ALL_LAYERS_MAX_TOKENS,
            {"linear_attention": [1, 1], "full_attention": [1], "moe": [1, 1, 1]},
        ),
        (
            _SELECTIVE_GC_PARTIAL_MOE_MAX_TOKENS,
            {"linear_attention": [1, 1], "full_attention": [1], "moe": [2, 1, 1]},
        ),
        (
            _SELECTIVE_GC_MAX_REAL_TOKENS,
            {"linear_attention": [1, 1], "full_attention": [1], "moe": [2, 2, 2]},
        ),
    ]
    for peer_tokens, expected_counts in tier_cases:
        opt_model = copy.deepcopy(base_model)
        opt_model.zero_grad(set_to_none=True)
        opt_counts, opt_handles = _count_layer_calls(opt_model)
        set_selective_gc_enabled(True)
        set_selective_gc_max_tokens_reducer(lambda n, _dev, pt=peer_tokens: max(n, pt))
        assert is_selective_gc_enabled()
        opt_loss = opt_model(input_ids=input_ids, seq_idx=seq_idx).logits.square().mean()
        opt_loss.backward()
        for h in opt_handles:
            h.remove()

        assert opt_counts == expected_counts
        assert all(layer.gradient_checkpointing for layer in opt_model.model.layers)
        assert torch.equal(opt_loss, base_loss)
        for (name, bp), (_, op) in zip(base_model.named_parameters(), opt_model.named_parameters(), strict=True):
            assert (bp.grad is None) == (op.grad is None), name
            if bp.grad is not None:
                assert torch.equal(op.grad, bp.grad), f"grad mismatch on {name} at peer_tokens={peer_tokens}"


@pytest.mark.cpu
def test_lightning_52l_tier_counts() -> None:
    layers = (
        [SimpleNamespace(block_type="full_attention", gradient_checkpointing=True, idx=i) for i in range(6)]
        + [SimpleNamespace(block_type="linear_attention", gradient_checkpointing=True, idx=i) for i in range(23)]
        + [SimpleNamespace(block_type="moe", gradient_checkpointing=True, idx=i) for i in range(23)]
    )
    tier, cap, skipped, counts = _select_layers_to_skip_gc(layers, _SELECTIVE_GC_ALL_LAYERS_MAX_TOKENS)
    assert (tier, cap, len(skipped), counts) == ("tier_all", 5632, 52, (6, 23, 23))

    tier, cap, skipped, counts = _select_layers_to_skip_gc(layers, _SELECTIVE_GC_ALL_LAYERS_MAX_TOKENS + 1)
    assert (tier, cap, len(skipped), counts) == ("tier_partial_moe", 6656, 45, (6, 23, 16))
    # Keeps the first 7 MoE layers checkpointed and skips the tail 16.
    moe_layers = [layer for layer in layers if layer.block_type == "moe"]
    assert all(layer not in skipped for layer in moe_layers[:7])
    assert all(layer in skipped for layer in moe_layers[7:])

    tier, cap, skipped, counts = _select_layers_to_skip_gc(layers, _SELECTIVE_GC_PARTIAL_MOE_MAX_TOKENS + 1)
    assert (tier, cap, len(skipped), counts) == ("tier_non_moe", 8192, 29, (6, 23, 0))

    tier, cap, skipped, counts = _select_layers_to_skip_gc(layers, _SELECTIVE_GC_MAX_REAL_TOKENS + 1)
    assert (tier, cap, len(skipped), counts) == ("cap_fallback", 8192, 0, (0, 0, 0))


@pytest.mark.cpu
def test_selective_gc_env_zero_restores_stock_checkpointed_path(monkeypatch: pytest.MonkeyPatch) -> None:
    base_model = _make_tiny_nemotron(use_reentrant=True)
    off_model = copy.deepcopy(base_model)
    input_ids = torch.randint(0, 64, (1, 24))
    seq_idx = torch.tensor([[0] * 12 + [1] * 12], dtype=torch.int32)

    # Reference stock checkpointed run.
    set_selective_gc_enabled(False)
    ref_counts, ref_handles = _count_layer_calls(base_model)
    ref_loss = base_model(input_ids=input_ids, seq_idx=seq_idx).logits.square().mean()
    ref_loss.backward()
    for h in ref_handles:
        h.remove()
    assert ref_counts["moe"] == [2, 2, 2]

    # Armed config + HALO_NEMOTRON_SELECTIVE_GC=0 must restore full checkpointing with zero reducer calls.
    reducer_calls: list[int] = []
    set_selective_gc_enabled(True)
    set_selective_gc_max_tokens_reducer(lambda n, _dev: (reducer_calls.append(n) or n))
    monkeypatch.setenv("HALO_NEMOTRON_SELECTIVE_GC", "0")
    assert not uses_nemotron_selective_gc()
    assert not is_selective_gc_enabled()

    off_counts, off_handles = _count_layer_calls(off_model)
    off_loss = off_model(input_ids=input_ids, seq_idx=seq_idx).logits.square().mean()
    off_loss.backward()
    for h in off_handles:
        h.remove()
    assert off_counts == ref_counts
    assert reducer_calls == []
    assert torch.equal(off_loss, ref_loss)
    for (name, bp), (_, op) in zip(base_model.named_parameters(), off_model.named_parameters(), strict=True):
        if bp.grad is not None:
            assert torch.equal(op.grad, bp.grad), f"grad mismatch on {name}"


@pytest.mark.cpu
def test_selective_gc_rank_uniform_real_token_cap_and_fail_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_NEMOTRON_SELECTIVE_GC", raising=False)
    model = _make_tiny_nemotron(use_reentrant=True)
    input_ids = torch.randint(0, 64, (1, 24))
    seq_idx = torch.tensor([[0] * 12 + [1] * 12], dtype=torch.int32)
    set_selective_gc_enabled(True)

    # Non-packed input (no seq_idx / cu_seq_lens_q) stays on full checkpointing even when armed.
    counts, handles = _count_layer_calls(model)
    model(input_ids=input_ids).logits.sum().backward()
    for h in handles:
        h.remove()
    assert counts == {"linear_attention": [2, 2], "full_attention": [2], "moe": [2, 2, 2]}
    model.zero_grad(set_to_none=True)

    # Multi-rank without a registered reducer fails safe to full checkpointing.
    monkeypatch.setattr(nemotron_h, "get_global_world_size", lambda: 8)
    counts, handles = _count_layer_calls(model)
    model(input_ids=input_ids, seq_idx=seq_idx).logits.sum().backward()
    for h in handles:
        h.remove()
    assert counts == {"linear_attention": [2, 2], "full_attention": [2], "moe": [2, 2, 2]}
    model.zero_grad(set_to_none=True)

    # Multi-rank with peer MAX == top tier cap (8,192) skips attn + mamba while keeping MoE checkpointed.
    seen: list[int] = []
    set_selective_gc_max_tokens_reducer(lambda n, _dev: (seen.append(n) or max(n, _SELECTIVE_GC_MAX_REAL_TOKENS)))
    counts, handles = _count_layer_calls(model)
    model(input_ids=input_ids, seq_idx=seq_idx).logits.sum().backward()
    for h in handles:
        h.remove()
    assert seen == [24]
    assert counts == {"linear_attention": [1, 1], "full_attention": [1], "moe": [2, 2, 2]}
    model.zero_grad(set_to_none=True)

    # Multi-rank with any peer above cap (e.g., dense 53,248-token step) uniformly falls back to full checkpointing.
    seen.clear()
    set_selective_gc_max_tokens_reducer(lambda n, _dev: (seen.append(n) or max(n, 53248)))
    counts, handles = _count_layer_calls(model)
    model(input_ids=input_ids, seq_idx=seq_idx).logits.sum().backward()
    for h in handles:
        h.remove()
    assert seen == [24]
    assert counts == {"linear_attention": [2, 2], "full_attention": [2], "moe": [2, 2, 2]}
    model.zero_grad(set_to_none=True)

    # Non-packed rank still enters the reducer in lockstep with a sentinel above the cap.
    seen.clear()
    set_selective_gc_max_tokens_reducer(lambda n, _dev: (seen.append(n) or n))
    counts, handles = _count_layer_calls(model)
    model(input_ids=input_ids).logits.sum().backward()
    for h in handles:
        h.remove()
    assert seen == [_SELECTIVE_GC_MAX_REAL_TOKENS + 1]
    assert counts == {"linear_attention": [2, 2], "full_attention": [2], "moe": [2, 2, 2]}
    model.zero_grad(set_to_none=True)

    # Larger geometry (e.g., Super-120B hidden_size > 2,688) or smaller GPU VRAM (< 75 GiB) sends lockstep sentinel.
    seen.clear()
    monkeypatch.setattr(model.model.config, "hidden_size", _SELECTIVE_GC_MAX_HIDDEN_SIZE + 1)
    counts, handles = _count_layer_calls(model)
    model(input_ids=input_ids, seq_idx=seq_idx).logits.sum().backward()
    for h in handles:
        h.remove()
    assert seen == [_SELECTIVE_GC_MAX_REAL_TOKENS + 1]
    assert counts == {"linear_attention": [2, 2], "full_attention": [2], "moe": [2, 2, 2]}
    model.zero_grad(set_to_none=True)

    seen.clear()
    monkeypatch.setattr(model.model.config, "hidden_size", 32)
    monkeypatch.setattr(nemotron_h, "_device_vram_ok_for_selective_gc", lambda _dev: False)
    counts, handles = _count_layer_calls(model)
    model(input_ids=input_ids, seq_idx=seq_idx).logits.sum().backward()
    for h in handles:
        h.remove()
    assert seen == [_SELECTIVE_GC_MAX_REAL_TOKENS + 1]
    assert counts == {"linear_attention": [2, 2], "full_attention": [2], "moe": [2, 2, 2]}
    assert _SELECTIVE_GC_MAX_LAYERS == 52


@pytest.mark.cpu
def test_selective_gc_eval_nograd_and_exception_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALO_NEMOTRON_SELECTIVE_GC", "1")
    model = _make_tiny_nemotron(use_reentrant=True)
    input_ids = torch.randint(0, 64, (1, 16))
    seq_idx = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.int32)
    set_selective_gc_enabled(True)

    # eval() and no_grad() do not touch flags or invoke the reducer.
    reducer_calls: list[int] = []
    monkeypatch.setattr(nemotron_h, "get_global_world_size", lambda: 8)
    set_selective_gc_max_tokens_reducer(lambda n, _dev: (reducer_calls.append(n) or n))
    model.eval()
    with torch.no_grad():
        _ = model(input_ids=input_ids, seq_idx=seq_idx)
    assert reducer_calls == []
    assert all(layer.gradient_checkpointing for layer in model.model.layers)

    # Exception mid-forward still restores layer.gradient_checkpointing == True.
    model.train()
    moe_layer = next(layer for layer in model.model.layers if layer.block_type == "moe")

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected forward failure")

    handle = moe_layer.register_forward_pre_hook(_boom)
    try:
        with pytest.raises(RuntimeError, match="injected forward failure"):
            model(input_ids=input_ids, seq_idx=seq_idx)
    finally:
        handle.remove()
    assert all(layer.gradient_checkpointing for layer in model.model.layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
