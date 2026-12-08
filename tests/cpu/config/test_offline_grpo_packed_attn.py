#!/usr/bin/env python
"""Hopper FA3 dispatch for packed offline GRPO in ``default_padded_attn_implementation`` without altering SFT/LoRA/other rows."""

import types
from unittest import mock

import pytest
import torch
import yaml
from transformers import Mistral3Config, Mistral4Config, NemotronHConfig, PretrainedConfig, Qwen3Config

from halo.data.collators.factory import select_data_collator
from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.entrypoints import model_setup
from halo.entrypoints.model_setup import (
    default_padded_attn_implementation,
    default_training_rows_attn_implementation,
    plan_row_attention,
)
from halo.model_loading.parallel.loader import resolve_policy_attn_implementation
from halo.models.attention import selection
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from tests.common.repo import REPO_ROOT


class _RemoteCodeConfig(PretrainedConfig):
    model_type = "halo_test_remote_code_offline_grpo"


def _hopper(checkpoint_config):
    return (
        mock.patch.object(selection, "is_blackwell_gpu", lambda: False),
        mock.patch.object(selection, "is_hopper_gpu", lambda: True),
        mock.patch.object(model_setup, "fetch_checkpoint_config", return_value=checkpoint_config),
    )


def test_hopper_packed_rows_lets_loader_select_fa3_for_flash_capable_configs():
    model_config = types.SimpleNamespace(attn_implementation=None)
    for cfg in (NemotronHConfig(), Qwen3Config()):
        p1, p2, p3 = _hopper(cfg)
        with p1, p2, p3 as fetch:
            assert default_padded_attn_implementation(model_config, sinks_reset=True, packed_rows=True) is None
            fetch.assert_called_once()


def test_hopper_unpacked_rows_keep_sdpa_default():
    model_config = types.SimpleNamespace(attn_implementation=None)
    p1, p2, p3 = _hopper(NemotronHConfig())
    with p1, p2, p3 as fetch:
        assert default_padded_attn_implementation(model_config, sinks_reset=True, packed_rows=False) == "sdpa"
        assert default_padded_attn_implementation(model_config, sinks_reset=True) == "sdpa"
        fetch.assert_not_called()


def test_hopper_packed_rows_fall_back_to_sdpa_for_remote_code():
    model_config = types.SimpleNamespace(attn_implementation=None)
    p1, p2, p3 = _hopper(_RemoteCodeConfig())
    with p1, p2, p3:
        assert default_padded_attn_implementation(model_config, sinks_reset=True, packed_rows=True) == "sdpa"


def test_hopper_packed_rows_keep_sdpa_for_unpackable_families():
    """Families that reject packing at trainer setup (e.g. Mistral Small 4 MLA with llama_4_scaling_beta > 0 in
    rope_parameters) stay on Hopper's stock sdpa default instead of switching to unpacked FA3."""
    model_config = types.SimpleNamespace(attn_implementation=None)
    row_pos_cfg = Qwen3Config()
    row_pos_cfg.rope_parameters = {"llama_4_scaling_beta": 0.1}
    mistral4_cfg = Mistral4Config(rope_parameters={"llama_4_scaling_beta": 0.1})
    mistral3_cfg = Mistral3Config(text_config=mistral4_cfg)
    for cfg in (row_pos_cfg, mistral4_cfg, mistral3_cfg):
        p1, p2, p3 = _hopper(cfg)
        with p1, p2, p3:
            assert default_padded_attn_implementation(model_config, sinks_reset=True, packed_rows=True) == "sdpa"


def test_hopper_packed_rows_respect_explicit_pin():
    model_config = types.SimpleNamespace(attn_implementation="sdpa")
    p1, p2, p3 = _hopper(NemotronHConfig())
    with p1, p2, p3 as fetch:
        assert default_padded_attn_implementation(model_config, sinks_reset=True, packed_rows=True) == "sdpa"
        fetch.assert_not_called()


def test_sft_and_lora_training_rows_attention_dispatch_is_untouched():
    """SFT full/LoRA rows route through default_training_rows_attn_implementation, never default_padded_attn_implementation."""
    model_config = types.SimpleNamespace(attn_implementation=None)
    cfg = NemotronHConfig()
    p1, p2, p3 = _hopper(cfg)
    with p1, p2, p3:
        for packing in (False, True):
            resolved = default_training_rows_attn_implementation(
                model_config,
                packing=packing,
                padding_free=False,
                per_device_train_batch_size=1,
                dtype=torch.bfloat16,
                checkpoint_config=cfg,
            )
            assert resolved is None


class _MinimalChatTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    eos_token = "<|im_end|>"
    pad_token = "<unk>"
    all_special_ids = [0, 2]
    added_tokens_decoder: dict = {}

    def encode(self, text, add_special_tokens=True):
        return [10, 11]

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [10, 11]}


@pytest.mark.parametrize(
    ("config_rel", "expected_peft"),
    [
        ("scripts/benchmarks/reference/configs/nemotron-3.5-lightning-sft-ep8.yaml", False),
        ("scripts/benchmarks/reference/configs/nemotron-3.5-lightning-sft-lora-ep8.yaml", True),
    ],
    ids=["sft-full", "sft-lora"],
)
def test_sft_full_and_lora_rows_attention_and_collation_unchanged(config_rel, expected_peft, monkeypatch):
    """Both SFT full and SFT LoRA reference rows resolve the exact same attention plan and collator regardless of
    HALO_OFFLINE_GRPO_PACK, and never invoke default_padded_attn_implementation."""
    raw = yaml.safe_load((REPO_ROOT / config_rel).read_text(encoding="utf-8"))
    assert bool(raw["use_peft"]) is expected_peft
    cfg = NemotronHConfig()
    cfg._attn_implementation = "flash_attention_3"
    model_config = types.SimpleNamespace(attn_implementation=None)
    sft_args = types.SimpleNamespace(
        full_determinism=False,
        bf16=True,
        fp16=False,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        eval_strategy="no",
    )
    tokenizer = _MinimalChatTokenizer()
    results = []
    for env_val in ("0", "1"):
        monkeypatch.setenv("HALO_OFFLINE_GRPO_PACK", env_val)
        p1, p2, p3 = _hopper(cfg)
        with (
            p1,
            p2,
            p3,
            mock.patch.object(
                model_setup,
                "default_padded_attn_implementation",
                side_effect=AssertionError("SFT rows must never call default_padded_attn_implementation"),
            ),
        ):
            plan = plan_row_attention(
                model_config,
                sft_args,
                sinks_policy=SinksPolicy.from_flags(reset_sinks=True, train_sinks=False),
                packing=False,
                padding_free=False,
                checkpoint_config=cfg,
            )
            collator = select_data_collator(
                tokenizer=tokenizer,
                train_on_completions_only=raw["train_on_completions_only"],
                assistant_message_template=raw["assistant_message_template"],
                packing=False,
                padding_free=False,
                model_config=cfg,
                per_device_train_batch_size=1,
                emit_varlen_one_document=True,
            )
            results.append((plan, type(collator), collator.emit_varlen_one_document))
    assert results[0] == results[1]
    assert results[0][0].attn_default is None
    assert results[0][1] is DataCollatorForCompletionOnlyLM


def test_loading_only_and_non_grpo_padded_paths_untouched(monkeypatch):
    """Weight-loading attention resolution and non-packed padded rows (DPO/SMPO/etc.) stay identical under
    HALO_OFFLINE_GRPO_PACK=1 vs 0."""
    cfg = NemotronHConfig()
    model_config = types.SimpleNamespace(attn_implementation=None)
    resolved_pair = []
    for env_val in ("0", "1"):
        monkeypatch.setenv("HALO_OFFLINE_GRPO_PACK", env_val)
        p1, p2, p3 = _hopper(cfg)
        with p1, p2, p3, mock.patch.object(selection, "_detect_attention_impl", lambda: "flash_attention_3"):
            # Loading-only path resolves directly via resolve_policy_attn_implementation.
            loading_attn = resolve_policy_attn_implementation(
                cfg,
                None,
                torch.bfloat16,
                sinks_policy=SinksPolicy.from_flags(reset_sinks=True, train_sinks=False),
                sinks_drawn=False,
            )
            # Non-GRPO padded rows (DPO, SMPO, classification, reward, distillation) omit packed_rows.
            padded_attn = default_padded_attn_implementation(model_config, sinks_reset=True)
            resolved_pair.append((loading_attn, padded_attn))
    assert resolved_pair[0] == resolved_pair[1] == ("flash_attention_3", "sdpa")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
