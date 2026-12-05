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
    assert target == 2048  # 2048 tokens x 262,144 bf16 logits = 1 GiB, so the chunk bound below caps the memory.

    for hidden_size in (1536, 2560, 2816, 5376):
        for num_tokens in (512, 1024, 2047, 2048, 2049, 3000, 4096, 8192, 16383, 16384, 32768, 65536):
            with subtests.test(f"H{hidden_size}_BT{num_tokens}"):
                c = flce_chunk_mem_const(num_tokens, hidden_size, vocab_size, target)
                chunk_size, _ = _liger_chunk_geometry(num_tokens, hidden_size, vocab_size, c)
                assert chunk_size == min(num_tokens, target)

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

    # hidden_size=16 and vocab=1504 keep Gemma 4 26B-A4B's V/H ratio of 94 on tiny tensors.
    hidden_size, vocab_size = 16, 1504
    weight = torch.empty((vocab_size, hidden_size))

    def _chunk_consts(loss, num_tokens: int, **kwargs) -> list[int]:
        captured.clear()
        labels = torch.zeros((1, num_tokens), dtype=torch.long)
        hidden = torch.empty((1, num_tokens, hidden_size))
        loss(hidden_states=hidden, lm_head_weight=weight, labels=labels, hidden_size=hidden_size, **kwargs)
        return list(captured)

    # Anti-vacuity: loss_utils.LigerForCausalLMLoss (other families) stays on upstream default C=1.
    assert _chunk_consts(liger_loss_utils.LigerForCausalLMLoss, 2048) == [1]

    # Gemma 4 default (HALO_GEMMA4_FLCE_CHUNK_TOKENS=2048): 2k -> C=94 (1 chunk), 16k -> C=13 (8 chunks).
    monkeypatch.delenv("HALO_GEMMA4_FLCE_CHUNK_TOKENS", raising=False)
    for num_tokens, geometry in ((2048, (2048, 1)), (16384, (2048, 8))):
        (c,) = _chunk_consts(liger_gemma4.LigerForCausalLMLoss, num_tokens)
        assert c == flce_chunk_mem_const(num_tokens, hidden_size, vocab_size, 2048)
        assert _liger_chunk_geometry(num_tokens, hidden_size, vocab_size, c) == geometry

    # HALO_GEMMA4_FLCE_CHUNK_TOKENS=0 disables the override and restores upstream default C=1.
    monkeypatch.setenv("HALO_GEMMA4_FLCE_CHUNK_TOKENS", "0")
    assert _chunk_consts(liger_gemma4.LigerForCausalLMLoss, 2048) == [1]

    # Custom positive budget (4096) and explicit caller override both take effect.
    monkeypatch.setenv("HALO_GEMMA4_FLCE_CHUNK_TOKENS", "4096")
    (c,) = _chunk_consts(liger_gemma4.LigerForCausalLMLoss, 16384)
    assert c == flce_chunk_mem_const(16384, hidden_size, vocab_size, 4096)
    assert _liger_chunk_geometry(16384, hidden_size, vocab_size, c) == (4096, 4)
    assert _chunk_consts(liger_gemma4.LigerForCausalLMLoss, 16384, chunk_mem_const=7) == [7]


def test_gemma4_flce_compacts_supervised_tokens_and_handles_all_ignored(monkeypatch):
    """Wrapper stays off by default, compacts >=12.5% ignored labels when opted in, and preserves grads/normalization."""
    seen: list[tuple[int, int, str]] = []

    def _fake_flce(input, weight, target, *args, chunk_mem_const: int = 1, reduction: str = "mean", **kwargs):
        seen.append((input.shape[0], chunk_mem_const, reduction))
        return (input.float().sum() + weight[:1, :1].float().sum()) * 0.0

    monkeypatch.setattr(liger_functional, "liger_fused_linear_cross_entropy", _fake_flce)
    monkeypatch.setattr(liger_gemma4, "LigerForCausalLMLoss", _UPSTREAM_GEMMA4_CAUSAL_LM_LOSS)
    monkeypatch.delenv("HALO_GEMMA4_FLCE_CHUNK_TOKENS", raising=False)
    monkeypatch.delenv("HALO_GEMMA4_FLCE_COMPACT", raising=False)
    patch_gemma4_flce_chunk_budget()

    hidden_size, vocab_size = 16, 1504
    weight = torch.randn((vocab_size, hidden_size), requires_grad=True)
    hidden = torch.randn((1, 4096, hidden_size), requires_grad=True)

    # 1. Default off: passes all 4096 rows unchanged.
    labels = torch.zeros((1, 4096), dtype=torch.long)
    labels[:, :2048] = -100
    seen.clear()
    liger_gemma4.LigerForCausalLMLoss(hidden, weight, labels, hidden_size)
    assert seen == [(4096, flce_chunk_mem_const(4096, hidden_size, vocab_size, 2048), "mean")]

    # 2. Opt-in HALO_GEMMA4_FLCE_COMPACT=1: 50% ignored -> compacted to 2048 supervised shifted tokens.
    monkeypatch.setenv("HALO_GEMMA4_FLCE_COMPACT", "1")
    seen.clear()
    liger_gemma4.LigerForCausalLMLoss(hidden, weight, labels, hidden_size)
    assert seen == [(2048, flce_chunk_mem_const(2048, hidden_size, vocab_size, 2048), "mean")]

    # 3. num_items_in_batch (average_tokens_across_devices=True) keeps sum/num_items_in_batch normalization.
    seen.clear()
    liger_gemma4.LigerForCausalLMLoss(hidden, weight, labels, hidden_size, num_items_in_batch=4096)
    assert seen == [(2048, flce_chunk_mem_const(2048, hidden_size, vocab_size, 2048), "sum")]

    # 4. return_predicted_tokens=True skips compaction so output shapes stay full-sequence.
    seen.clear()
    liger_gemma4.LigerForCausalLMLoss(hidden, weight, labels, hidden_size, return_predicted_tokens=True)
    assert seen == [(4096, flce_chunk_mem_const(4096, hidden_size, vocab_size, 2048), "mean")]

    # 5. All-ignored labels return graph-connected zero loss without invoking FLCE.
    all_ign = torch.full((1, 64), -100, dtype=torch.long)
    h_small = torch.randn((1, 64, hidden_size), requires_grad=True)
    w_small = torch.randn((vocab_size, hidden_size), requires_grad=True)
    seen.clear()
    zero_loss = liger_gemma4.LigerForCausalLMLoss(h_small, w_small, all_ign, hidden_size)
    assert seen == [] and zero_loss.item() == 0.0
    zero_loss.backward()
    assert h_small.grad is not None and w_small.grad is not None
    assert torch.equal(h_small.grad, torch.zeros_like(h_small))
    assert torch.equal(w_small.grad, torch.zeros_like(w_small))

    # 6. All-ignored with return_token_accuracy=True returns CrossEntropyOutput.
    out_acc = liger_gemma4.LigerForCausalLMLoss(h_small, w_small, all_ign, hidden_size, return_token_accuracy=True)
    assert out_acc.loss.item() == 0.0 and out_acc.token_accuracy.item() == 0.0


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

class _Out(tuple):
    past_key_values = hidden_states = attentions = None

# Zero hidden states, and an empty language_model for Liger's instance-level re-patch to walk.
class _StubBackbone(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        lang = object.__new__(modeling_gemma4.Gemma4TextModel)
        torch.nn.Module.__init__(lang)
        lang.layers = torch.nn.ModuleList()
        self.language_model = lang

    def forward(self, input_ids=None, **kwargs):
        return _Out((torch.zeros((*input_ids.shape, self.hidden_size)),))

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
