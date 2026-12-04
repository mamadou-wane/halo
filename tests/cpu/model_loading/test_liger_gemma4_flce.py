#!/usr/bin/env python
"""CPU tests for Gemma 4's bounded FLCE chunk-budget wrapper and ``flce_chunk_mem_const`` sizing."""

from __future__ import annotations

import pytest
import torch
import triton
from liger_kernel.transformers import functional as liger_functional
from liger_kernel.transformers.model import gemma4 as liger_gemma4
from liger_kernel.transformers.model import loss_utils as liger_loss_utils

from halo.model_loading.liger.cross_entropy import (
    _UPSTREAM_GEMMA4_CAUSAL_LM_LOSS,
    DEFAULT_GEMMA4_FLCE_CHUNK_TOKENS,
    flce_chunk_mem_const,
    patch_gemma4_flce_chunk_budget,
)
from tests.common.repo import probe_findings


def _liger_chunk_geometry(num_tokens: int, hidden_size: int, vocab_size: int, chunk_mem_const: int) -> tuple[int, int]:
    """Exact chunk formula from ``liger_kernel.ops.fused_linear_cross_entropy.fused_linear_cross_entropy_forward``."""
    inc_factor = triton.cdiv(vocab_size, chunk_mem_const * hidden_size)
    chunk_size = min(triton.next_power_of_2(triton.cdiv(num_tokens, inc_factor)), num_tokens)
    num_chunks = triton.cdiv(num_tokens, chunk_size)
    return chunk_size, num_chunks


def test_flce_chunk_mem_const_matches_liger_formula_and_caps_transient_memory(subtests):
    """Every Gemma 4 geometry hits ``min(BT, 2048)`` tokens/chunk with <= 1.00 GiB transient bf16 logits."""
    vocab_size = 262_144
    target = DEFAULT_GEMMA4_FLCE_CHUNK_TOKENS
    assert target == 2048

    # Gemma-4-26B-A4B exact chunk counts at canonical sequence lengths (all 64 chunks under default C=1).
    expected_26b = {
        2048: (2048, 1),
        4096: (2048, 2),
        8192: (2048, 4),
        16384: (2048, 8),
        32768: (2048, 16),
    }
    for num_tokens, (want_chunk, want_chunks) in expected_26b.items():
        with subtests.test(f"26b_a4b_{num_tokens}"):
            c = flce_chunk_mem_const(num_tokens, 2816, vocab_size, target)
            chunk_size, num_chunks = _liger_chunk_geometry(num_tokens, 2816, vocab_size, c)
            assert (chunk_size, num_chunks) == (want_chunk, want_chunks)
            assert chunk_size * vocab_size * 2 <= 1024**3

    for hidden_size in (1536, 2560, 2816, 5376):
        for num_tokens in (512, 1024, 2047, 2048, 2049, 3000, 4096, 8192, 16383, 16384, 32768, 65536):
            with subtests.test(f"H{hidden_size}_BT{num_tokens}"):
                c = flce_chunk_mem_const(num_tokens, hidden_size, vocab_size, target)
                chunk_size, _ = _liger_chunk_geometry(num_tokens, hidden_size, vocab_size, c)
                assert chunk_size == min(num_tokens, target)
                assert chunk_size * vocab_size * 2 <= 1024**3

    # Non-power-of-two target must never overshoot the requested chunk budget.
    for num_tokens in (2048, 3000, 3001, 4096, 5000, 16384):
        c = flce_chunk_mem_const(num_tokens, 2816, vocab_size, 3000)
        chunk_size, _ = _liger_chunk_geometry(num_tokens, 2816, vocab_size, c)
        assert chunk_size <= 3000

    # Degenerate or huge-BT cases safely return C >= 1 without raising.
    assert flce_chunk_mem_const(0, 2816, vocab_size, target) == 1
    assert flce_chunk_mem_const(2048, 0, vocab_size, target) == 1
    assert flce_chunk_mem_const(2048, 2816, 0, target) == 1
    assert flce_chunk_mem_const(2048, 2816, vocab_size, 0) == 1
    assert flce_chunk_mem_const(262_144, 2816, vocab_size, target) == 1


def test_gemma4_flce_patch_is_scoped_idempotent_and_honors_env_and_explicit_override(monkeypatch):
    """The wrapper touches only ``liger_kernel.transformers.model.gemma4`` and honors env toggles and explicit kwargs."""
    captured: list[int] = []

    def _fake_flce(input, weight, target, *args, chunk_mem_const: int = 1, **kwargs):
        captured.append(chunk_mem_const)
        return torch.tensor(0.0)

    monkeypatch.setattr(liger_functional, "liger_fused_linear_cross_entropy", _fake_flce)
    monkeypatch.setattr(liger_gemma4, "LigerForCausalLMLoss", _UPSTREAM_GEMMA4_CAUSAL_LM_LOSS)

    patch_gemma4_flce_chunk_budget()
    wrapped = liger_gemma4.LigerForCausalLMLoss
    patch_gemma4_flce_chunk_budget()
    assert liger_gemma4.LigerForCausalLMLoss is wrapped, "patch must be idempotent"
    assert liger_loss_utils.LigerForCausalLMLoss is _UPSTREAM_GEMMA4_CAUSAL_LM_LOSS, (
        "patch must stay scoped to liger_kernel.transformers.model.gemma4"
    )

    # Use tiny tensors whose shapes mirror V/H ratio via hidden_size=16, vocab=1504 (V/H == 94, like Gemma 4 26B-A4B).
    hidden_size, vocab_size = 16, 1504
    weight = torch.empty((vocab_size, hidden_size))

    # Anti-vacuity: loss_utils.LigerForCausalLMLoss (other families) stays on upstream default C=1.
    h_2k = torch.empty((1, 2048, hidden_size))
    labels_2k = torch.zeros((1, 2048), dtype=torch.long)
    liger_loss_utils.LigerForCausalLMLoss(
        hidden_states=h_2k, lm_head_weight=weight, labels=labels_2k, hidden_size=hidden_size
    )
    assert captured == [1]

    # Gemma 4 default (HALO_GEMMA4_FLCE_CHUNK_TOKENS=2048): 2k -> C=94 (1 chunk), 16k -> C=13 (8 chunks).
    monkeypatch.delenv("HALO_GEMMA4_FLCE_CHUNK_TOKENS", raising=False)
    captured.clear()
    liger_gemma4.LigerForCausalLMLoss(
        hidden_states=h_2k, lm_head_weight=weight, labels=labels_2k, hidden_size=hidden_size
    )
    h_16k = torch.empty((1, 16384, hidden_size))
    labels_16k = torch.zeros((1, 16384), dtype=torch.long)
    liger_gemma4.LigerForCausalLMLoss(
        hidden_states=h_16k, lm_head_weight=weight, labels=labels_16k, hidden_size=hidden_size
    )
    assert captured == [
        flce_chunk_mem_const(2048, hidden_size, vocab_size, 2048),
        flce_chunk_mem_const(16384, hidden_size, vocab_size, 2048),
    ]
    assert _liger_chunk_geometry(2048, hidden_size, vocab_size, captured[0]) == (2048, 1)
    assert _liger_chunk_geometry(16384, hidden_size, vocab_size, captured[1]) == (2048, 8)

    # HALO_GEMMA4_FLCE_CHUNK_TOKENS=0 disables the override and restores upstream default C=1.
    monkeypatch.setenv("HALO_GEMMA4_FLCE_CHUNK_TOKENS", "0")
    captured.clear()
    liger_gemma4.LigerForCausalLMLoss(
        hidden_states=h_2k, lm_head_weight=weight, labels=labels_2k, hidden_size=hidden_size
    )
    assert captured == [1]

    # Custom positive budget (4096) and explicit caller override both take effect.
    monkeypatch.setenv("HALO_GEMMA4_FLCE_CHUNK_TOKENS", "4096")
    captured.clear()
    liger_gemma4.LigerForCausalLMLoss(
        hidden_states=h_16k, lm_head_weight=weight, labels=labels_16k, hidden_size=hidden_size
    )
    liger_gemma4.LigerForCausalLMLoss(
        hidden_states=h_16k, lm_head_weight=weight, labels=labels_16k, hidden_size=hidden_size, chunk_mem_const=7
    )
    assert captured == [flce_chunk_mem_const(16384, hidden_size, vocab_size, 4096), 7]
    assert _liger_chunk_geometry(16384, hidden_size, vocab_size, captured[0]) == (4096, 4)


def test_gemma4_multimodal_and_causal_forwards_pass_chunk_budget_and_survive_trl_reapplication():
    """Subprocess: ``apply_liger_kernel`` wires the budget through ``multimodal_forward`` and ``causal_forward``,
    survives TRL's instance-level ``apply_liger_kernel_to_gemma4(model=model, ...)`` reapplication, and leaves
    ``liger_gemma4`` unpatched when FLCE is explicitly disabled."""
    script = """
import types
import torch
from liger_kernel.transformers import functional as liger_functional
from liger_kernel.transformers.auto_model import MODEL_TYPE_TO_APPLY_LIGER_FN
from liger_kernel.transformers.model import gemma4 as liger_gemma4
from liger_kernel.transformers.model import loss_utils as liger_loss_utils
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig

from halo.model_loading.liger import dispatch
from halo.model_loading.liger.cross_entropy import (
    _UPSTREAM_GEMMA4_CAUSAL_LM_LOSS,
    flce_chunk_mem_const,
)

failures = []

# 1. With FLCE off, liger_gemma4.LigerForCausalLMLoss is left untouched.
text_cfg_off = types.SimpleNamespace(model_type="gemma4_text")
cfg_off = types.SimpleNamespace(model_type="gemma4", text_config=text_cfg_off, get_text_config=lambda: text_cfg_off)
dispatch.apply_liger_kernel(cfg_off, {"fused_linear_cross_entropy": False, "cross_entropy": True})
if liger_gemma4.LigerForCausalLMLoss is not _UPSTREAM_GEMMA4_CAUSAL_LM_LOSS:
    failures.append("FLCE-off apply patched liger_gemma4.LigerForCausalLMLoss")

# 2. Apply default gemma4 Liger (FLCE on), then run a stubbed Gemma4ForConditionalGeneration.
captured = []

def _fake_flce(input, weight, target, *args, chunk_mem_const: int = 1, **kwargs):
    captured.append(chunk_mem_const)
    return torch.tensor(0.0)

liger_functional.liger_fused_linear_cross_entropy = _fake_flce

text_cfg = Gemma4TextConfig(
    vocab_size=1504,
    hidden_size=16,
    hidden_size_per_layer_input=0,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
    global_head_dim=8,
    layer_types=["full_attention"],
)
cfg = Gemma4Config(text_config=text_cfg)
applied = dispatch.apply_liger_kernel(cfg, None)
if not applied.get("fused_linear_cross_entropy"):
    failures.append(f"gemma4 default did not enable FLCE: {applied}")
if modeling_gemma4.Gemma4ForConditionalGeneration.forward is not liger_gemma4.multimodal_forward:
    failures.append("multimodal_forward was replaced instead of scoped loss wrapper")
if liger_loss_utils.LigerForCausalLMLoss is not _UPSTREAM_GEMMA4_CAUSAL_LM_LOSS:
    failures.append("loss_utils.LigerForCausalLMLoss was mutated globally")

class _StubBackbone(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        lang = object.__new__(modeling_gemma4.Gemma4TextModel)
        torch.nn.Module.__init__(lang)
        lang.layers = torch.nn.ModuleList()
        self.language_model = lang

    def forward(self, input_ids=None, **kwargs):
        bsz, seqlen = input_ids.shape
        return types.SimpleNamespace(
            last_hidden_state=torch.zeros((bsz, seqlen, self.hidden_size)),
            past_key_values=None,
            hidden_states=None,
            attentions=None,
            __getitem__=lambda self_ns, idx: self_ns.last_hidden_state if idx == 0 else None,
        )

    def __call__(self, *args, **kwargs):
        out = self.forward(*args, **kwargs)
        class _Out(tuple):
            pass
        res = _Out((out.last_hidden_state,))
        res.last_hidden_state = out.last_hidden_state
        res.past_key_values = None
        res.hidden_states = None
        res.attentions = None
        return res

model = object.__new__(modeling_gemma4.Gemma4ForConditionalGeneration)
torch.nn.Module.__init__(model)
model.config = cfg
model.model = _StubBackbone(text_cfg.hidden_size)
model.lm_head = torch.nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)
model.train()

input_ids = torch.zeros((1, 2048), dtype=torch.long)
labels = torch.zeros((1, 2048), dtype=torch.long)
model(input_ids=input_ids, labels=labels)

# 3. Simulate TRL re-applying upstream Liger on the model instance at train().
reapply = dispatch.trl_reapplication_config(cfg, applied)
MODEL_TYPE_TO_APPLY_LIGER_FN["gemma4"](model=model, **reapply)
model(input_ids=input_ids, labels=labels)

want_c = flce_chunk_mem_const(2048, text_cfg.hidden_size, text_cfg.vocab_size, 2048)
if captured != [want_c, want_c]:
    failures.append(f"multimodal_forward chunk_mem_const mismatch before/after TRL reapply: {captured} != {[want_c, want_c]}")

# 4. Also verify gemma4_text causal_forward when FLCE is explicitly requested.
captured.clear()
dispatch.apply_liger_kernel(text_cfg, {"fused_linear_cross_entropy": True, "cross_entropy": False})
causal = object.__new__(modeling_gemma4.Gemma4ForCausalLM)
torch.nn.Module.__init__(causal)
causal.config = text_cfg
causal.model = _StubBackbone(text_cfg.hidden_size)
causal.lm_head = torch.nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)
causal.train()
causal(input_ids=input_ids, labels=labels)
if captured != [want_c]:
    failures.append(f"causal_forward chunk_mem_const mismatch: {captured} != {[want_c]}")

print("FAILURES:" + "|".join(failures))
"""
    failures = probe_findings(script, "FAILURES:")
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
