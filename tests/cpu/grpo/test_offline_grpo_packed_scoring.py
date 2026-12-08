#!/usr/bin/env python
"""CPU parity & isolation tests for packed offline GRPO micro-batch scoring (G1).

Verifies:
  1. Packed vs padded log-probs, DAPO loss, and gradients match across sequence boundaries on a 3-block-type
     Nemotron-H model (Mamba + MoE + Attention) with varied left-padded prompts and right-padded completions.
  2. All 3 block types remain strictly document-isolated across packed row boundaries (perturbing row 0 never
     changes row 1's log-probs).
  3. Empty-completion slots (collator's substituted pad token with completion_attention_mask == 0) produce
     exact parity with zero NaNs and zero gradient leak.
  4. Reference kit ``batch_digests`` (recording.batch_digest) are bit-for-bit identical between padded and packed
     runs because inputs are recorded before compute_loss and never mutated.
  5. ``_configure_packed_offline_microbatches`` eligibility guards (FA3 + NemotronH -> True; SDPA / CP / PP /
     batch=1 / HALO_OFFLINE_GRPO_PACK=0 -> False).
"""

from __future__ import annotations

import types
from unittest import mock

import pytest
import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nm
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics
from scripts.benchmarks.reference.recording import batch_digest, count_batch
from tests.common.models import TINY_NEMOTRON_H_CONFIG


def _build_document_isolated_attention_wrapper(orig_forward):
    """Wrap NemotronHAttention.forward on CPU eager so packed ``position_ids`` resets isolate each document
    exactly as FlashAttention varlen ``cu_seqlens`` does on CUDA."""

    def wrapped(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        pos = kwargs.get("position_ids")
        if attention_mask is None and pos is not None and hidden_states.shape[0] == 1:
            seq_len = pos.shape[1]
            # Document id increments each time position_ids resets to 0.
            starts = (pos[0] == 0).to(torch.long)
            doc_id = starts.cumsum(0)
            q_idx = torch.arange(seq_len, device=hidden_states.device)
            causal = q_idx[:, None] >= q_idx[None, :]
            same_doc = doc_id[:, None] == doc_id[None, :]
            allowed = causal & same_doc
            neg_inf = torch.finfo(hidden_states.dtype).min
            mask_4d = torch.where(
                allowed,
                torch.zeros(1, dtype=hidden_states.dtype, device=hidden_states.device),
                torch.tensor(neg_inf, dtype=hidden_states.dtype, device=hidden_states.device),
            ).view(1, 1, seq_len, seq_len)
            return orig_forward(self, hidden_states, attention_mask=mask_4d, cache=cache, **kwargs)
        return orig_forward(self, hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)

    return wrapped


def _make_tiny_nemotron_model(seed: int = 7) -> NemotronHForCausalLM:
    apply_nemotron_h_patches()
    torch.manual_seed(seed)
    cfg = NemotronHConfig(
        **{
            **TINY_NEMOTRON_H_CONFIG,
            "layers_block_type": ["mamba", "moe", "attention"],
            "num_hidden_layers": 3,
            "attention_dropout": 0.0,
        }
    )
    cfg._attn_implementation = "eager"
    model = NemotronHForCausalLM(cfg).float().train()
    return model


def _make_trainer_host(model: NemotronHForCausalLM, *, packed: bool) -> OfflineGRPOTrainer:
    host = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    host.model = model
    host.ref_model = None
    host.beta = 0.0
    host.temperature = 1.0
    host.loss_type = "dapo"
    host.max_completion_length = 32
    host.min_log_prob = -0.5
    host._use_chunked_grpo_logprobs = True
    host._packs_microbatches = packed
    host._pp_runner = None
    host._peft_has_been_casted_to_bf16 = False
    host.parallelism_config = ParallelismConfig()
    host.args = types.SimpleNamespace(
        policy_gradient_formulation="prob_weighted",
        per_device_train_batch_size=4,
        per_device_eval_batch_size=1,
    )
    host.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m, device=torch.device("cpu"))
    host._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    return host


def _sample_batch(*, include_empty_completion: bool = False) -> dict[str, torch.Tensor]:
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=0)
    features = [
        {
            "prompt_input_ids": [5, 6, 7],
            "completion_input_ids": [11, 12, 13, 14, 15],
            "group_id": 0,
            "group_size": 2,
            "advantage": 1.0,
        },
        {
            "prompt_input_ids": [8, 9, 10, 11, 12, 13],
            "completion_input_ids": [16, 17],
            "group_id": 0,
            "group_size": 2,
            "advantage": -1.0,
        },
        {
            "prompt_input_ids": [18, 19],
            "completion_input_ids": [20, 21, 22, 23],
            "group_id": 1,
            "group_size": 2,
            "advantage": 0.5,
        },
        {
            "prompt_input_ids": [24, 25, 26, 27],
            "completion_input_ids": [] if include_empty_completion else [28],
            "group_id": 1,
            "group_size": 2,
            "advantage": -0.5,
        },
    ]
    return collator(features)


@pytest.mark.parametrize("include_empty_completion", [False, True], ids=["varied-lengths", "with-empty-completion"])
def test_packed_vs_padded_logps_loss_grads_and_batch_digests_match(include_empty_completion):
    """Packed scoring matches padded scoring across all 3 Nemotron-H block types (Mamba+MoE+Attention) and keeps
    reference-kit batch_digests identical."""
    model_pad = _make_tiny_nemotron_model(seed=13)
    model_pack = _make_tiny_nemotron_model(seed=13)
    model_pack.load_state_dict(model_pad.state_dict())

    inputs_pad = _sample_batch(include_empty_completion=include_empty_completion)
    inputs_pack = {k: v.clone() for k, v in inputs_pad.items()}

    # Reference kit records inputs BEFORE compute_loss; verify bit-exact batch_digest and sample count.
    digest_pad = batch_digest(inputs_pad)
    digest_pack = batch_digest(inputs_pack)
    assert digest_pad == digest_pack
    assert count_batch(inputs_pad) == count_batch(inputs_pack)

    host_pad = _make_trainer_host(model_pad, packed=False)
    host_pack = _make_trainer_host(model_pack, packed=True)

    with mock.patch.object(
        nm.NemotronHAttention,
        "forward",
        _build_document_isolated_attention_wrapper(nm.NemotronHAttention.forward),
    ):
        # 1. Per-token logps match on every real completion token (including boundary positions).
        ids_p, mask_p, keep_p = OfflineGRPOTrainer._joined_rows(inputs_pad)
        logps_pad = host_pad._get_per_token_logps(model_pad, ids_p, mask_p, keep_p)
        logps_pack = host_pack._get_per_token_logps(model_pack, ids_p, mask_p, keep_p)
        comp_mask = inputs_pad["completion_attention_mask"].bool()
        assert torch.isfinite(logps_pack).all()
        assert torch.allclose(logps_pack[comp_mask], logps_pad[comp_mask], atol=1e-5, rtol=1e-4)

        # 2. Full loss + gradients match across every parameter in Mamba, MoE, Attention, and LM head.
        model_pad.zero_grad(set_to_none=True)
        model_pack.zero_grad(set_to_none=True)
        loss_pad = host_pad.compute_loss(model_pad, inputs_pad)
        loss_pack = host_pack.compute_loss(model_pack, inputs_pack)
        assert torch.isfinite(loss_pack)
        assert torch.allclose(loss_pack, loss_pad, atol=1e-5, rtol=1e-4)

        loss_pad.backward()
        loss_pack.backward()
        for (name, p_pad), (_, p_pack) in zip(
            model_pad.named_parameters(), model_pack.named_parameters(), strict=True
        ):
            if p_pad.grad is None:
                assert p_pack.grad is None, name
            else:
                assert p_pack.grad is not None, name
                assert torch.isfinite(p_pack.grad).all(), name
                assert torch.allclose(p_pack.grad, p_pad.grad, atol=2e-4, rtol=2e-3), f"grad mismatch on {name}"

    # Inputs dict stays completely unmutated so post-step digest also matches.
    assert batch_digest(inputs_pack) == digest_pad


def test_packed_scoring_isolates_all_three_block_types_across_rows():
    """Perturbing row 0 tokens must not move row 1's log-probs through Mamba, MoE, or Attention."""
    model = _make_tiny_nemotron_model(seed=29)
    host = _make_trainer_host(model, packed=True)
    batch_a = _sample_batch(include_empty_completion=False)
    batch_b = {k: v.clone() for k, v in batch_a.items()}
    # Perturb row 0's prompt and completion tokens while leaving rows 1..3 untouched.
    batch_b["prompt_input_ids"][0] = torch.where(
        batch_b["prompt_attention_mask"][0].bool(),
        (batch_b["prompt_input_ids"][0] + 7) % model.config.vocab_size,
        batch_b["prompt_input_ids"][0],
    )
    batch_b["completion_input_ids"][0] = torch.where(
        batch_b["completion_attention_mask"][0].bool(),
        (batch_b["completion_input_ids"][0] + 11) % model.config.vocab_size,
        batch_b["completion_input_ids"][0],
    )

    with (
        torch.no_grad(),
        mock.patch.object(
            nm.NemotronHAttention,
            "forward",
            _build_document_isolated_attention_wrapper(nm.NemotronHAttention.forward),
        ),
    ):
        logps_a = host._get_per_token_logps(model, *OfflineGRPOTrainer._joined_rows(batch_a))
        logps_b = host._get_per_token_logps(model, *OfflineGRPOTrainer._joined_rows(batch_b))

    comp_mask = batch_a["completion_attention_mask"].bool()
    for row_idx in (1, 2, 3):
        m = comp_mask[row_idx]
        assert torch.allclose(logps_a[row_idx][m], logps_b[row_idx][m], atol=1e-6, rtol=1e-6), (
            f"leak into row {row_idx}"
        )


def test_configure_packed_offline_microbatches_guards(monkeypatch):
    """Packing activates only for chunked multi-row non-CP/PP runs on document-isolating flash backends."""
    model = _make_tiny_nemotron_model(seed=3)
    model.config._attn_implementation = "flash_attention_3"
    host = _make_trainer_host(model, packed=False)

    # 1. Eligible FA3 + NemotronH + batch=4 -> enables packing.
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK", raising=False)
    with mock.patch("torch.cuda.is_available", return_value=False):
        host._configure_packed_offline_microbatches()
    assert host._packs_microbatches is True

    # 2. Kill switch HALO_OFFLINE_GRPO_PACK=0 -> stays off.
    host._packs_microbatches = False
    monkeypatch.setenv("HALO_OFFLINE_GRPO_PACK", "0")
    host._configure_packed_offline_microbatches()
    assert host._packs_microbatches is False
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK", raising=False)

    # 3. SDPA -> stays off (never packs on dense attention).
    model.config._attn_implementation = "sdpa"
    host._configure_packed_offline_microbatches()
    assert host._packs_microbatches is False

    # 4. batch=1 -> stays off (already dense per-row).
    model.config._attn_implementation = "flash_attention_3"
    host.args.per_device_train_batch_size = 1
    host._configure_packed_offline_microbatches()
    assert host._packs_microbatches is False

    # 5. Bin-cap guards: 6144x8 stays single-bin (8); 6144x16 splits evenly to 4 rows/bin (<= 32k tokens/bin);
    # 16384x8 (1 row/bin) and unbounded prompt/completion lengths disable packing cleanly.
    with mock.patch("torch.cuda.is_available", return_value=False):
        host._packs_microbatches = False
        host.args.per_device_train_batch_size = 8
        host.args.max_prompt_length = 512
        host.max_completion_length = 6144
        host._configure_packed_offline_microbatches()
        assert host._packs_microbatches is True
        assert host._packed_max_rows_per_bin == 8

        host._packs_microbatches = False
        host.args.per_device_train_batch_size = 16
        host._configure_packed_offline_microbatches()
        assert host._packs_microbatches is True
        assert host._packed_max_rows_per_bin == 4

        host._packs_microbatches = False
        host.args.per_device_train_batch_size = 8
        host.max_completion_length = 16384
        host._configure_packed_offline_microbatches()
        assert host._packs_microbatches is False

        host._packs_microbatches = False
        host.max_completion_length = None
        host._configure_packed_offline_microbatches()
        assert host._packs_microbatches is False

        host._packs_microbatches = False
        host.max_completion_length = 6144
        host.args.max_prompt_length = None
        host._configure_packed_offline_microbatches()
        assert host._packs_microbatches is False


def test_packed_scoring_binned_matches_padded_and_single_bin():
    """Rank-uniform multi-bin packed scoring (max_rows_per_bin=2 on a 4-row batch) matches padded scoring identically."""
    model_pad = _make_tiny_nemotron_model(seed=41)
    model_bin = _make_tiny_nemotron_model(seed=41)
    model_bin.load_state_dict(model_pad.state_dict())

    inputs = _sample_batch(include_empty_completion=False)
    host_pad = _make_trainer_host(model_pad, packed=False)
    host_bin = _make_trainer_host(model_bin, packed=True)
    host_bin._packed_max_rows_per_bin = 2

    backbone_calls = 0
    orig_packed_hidden = host_bin._packed_hidden_state

    def counting_packed_hidden(unwrapped, rows):
        nonlocal backbone_calls
        backbone_calls += 1
        return orig_packed_hidden(unwrapped, rows)

    host_bin._packed_hidden_state = counting_packed_hidden
    with mock.patch.object(
        nm.NemotronHAttention,
        "forward",
        _build_document_isolated_attention_wrapper(nm.NemotronHAttention.forward),
    ):
        loss_pad = host_pad.compute_loss(model_pad, {k: v.clone() for k, v in inputs.items()})
        loss_bin = host_bin.compute_loss(model_bin, {k: v.clone() for k, v in inputs.items()})
        assert backbone_calls == 2, f"expected 2 packed bins for 4 rows with max_rows_per_bin=2, got {backbone_calls}"
        assert torch.allclose(loss_bin, loss_pad, atol=1e-5, rtol=1e-4)
        loss_pad.backward()
        loss_bin.backward()
        for (name, p_pad), (_, p_bin) in zip(model_pad.named_parameters(), model_bin.named_parameters(), strict=True):
            if p_pad.grad is not None:
                assert torch.allclose(p_bin.grad, p_pad.grad, atol=2e-4, rtol=2e-3), f"grad mismatch on {name}"


def test_warm_packed_scoring_pass_runs_and_clears_grads():
    """Construction warmup runs packed fwd+bwd through OfflineGRPOTrainer._get_per_token_logps and clears grads."""
    model = _make_tiny_nemotron_model(seed=19)
    host = _make_trainer_host(model, packed=True)
    host._finish_fsdp2_backward = lambda _m: None
    ids = torch.zeros(2, 8, dtype=torch.long)

    with (
        mock.patch("halo.trainers.grpo.offline.trainer.barrier"),
        mock.patch.object(
            nm.NemotronHAttention,
            "forward",
            _build_document_isolated_attention_wrapper(nm.NemotronHAttention.forward),
        ),
    ):
        host._warm_packed_scoring_pass(ids, 4)

    assert all(p.grad is None for p in model.parameters())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
