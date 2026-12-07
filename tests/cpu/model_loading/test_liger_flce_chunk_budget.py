#!/usr/bin/env python
"""CPU tests for adaptive Liger FLCE chunk sizing (``flce_chunk_mem_const`` and ``HALO_FLCE_CHUNK_MB``)."""

from __future__ import annotations

import types

import pytest
import torch
import triton

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import (
    DEFAULT_FLCE_CHUNK_MB,
    _fused_causal_lm_loss,
    flce_chunk_mem_const,
    flce_chunk_mem_const_for_bytes,
    fused_head_ce_sum,
)
from halo.models.head_transform import HeadTransform


def _liger_chunk_geometry(num_tokens: int, hidden_size: int, vocab_size: int, chunk_mem_const: int) -> tuple[int, int]:
    """Exact chunk formula from ``liger_kernel.ops.fused_linear_cross_entropy.fused_linear_cross_entropy_forward``."""
    inc_factor = triton.cdiv(vocab_size, chunk_mem_const * hidden_size)
    chunk_size = min(triton.next_power_of_2(triton.cdiv(num_tokens, inc_factor)), num_tokens)
    num_chunks = triton.cdiv(num_tokens, chunk_size)
    return chunk_size, num_chunks


def test_flce_chunk_mem_const_bounds_nemotron_and_other_vocabs(subtests):
    """Every Nemotron-H grid point (shifted and unshifted) stays within the transient logits cap."""
    assert DEFAULT_FLCE_CHUNK_MB == 1024
    vocab_size, hidden_size = 131_072, 2688
    target = (DEFAULT_FLCE_CHUNK_MB * 1024 * 1024) // (vocab_size * 2)
    assert target == 4096

    for batch, seq in (
        (1, 1024),
        (1, 2048),
        (1, 4096),
        (1, 8192),
        (1, 16384),
        (1, 32768),
        (32, 1024),
        (20, 2048),
        (11, 4096),
        (6, 8192),
        (3, 16384),
    ):
        for shifted in (False, True):
            bt = batch * (seq - 1) if shifted else batch * seq
            with subtests.test(f"{seq}x{batch}_shifted={shifted}"):
                c = flce_chunk_mem_const_for_bytes(batch * seq, hidden_size, vocab_size, 2, chunk_mb=1024)
                assert c is not None
                chunk_size, _ = _liger_chunk_geometry(bt, hidden_size, vocab_size, c)
                assert chunk_size == min(bt, target)
                assert chunk_size * vocab_size * 2 <= 1024 * 1024 * 1024

    # Non-power-of-two target and varied vocabs never overshoot.
    for v, h, target_tok in ((131_072, 2688, 3000), (262_144, 2816, 2048), (151_936, 4096, 2048)):
        for bt in (1, 17, 129, 300, 2047, 2048, 2049, 4095, 4097, 16384):
            c = flce_chunk_mem_const(bt, h, v, target_tok)
            chunk_size, _ = _liger_chunk_geometry(bt, h, v, c)
            assert chunk_size <= min(bt, target_tok)

    # Degenerate inputs safely fall back.
    assert flce_chunk_mem_const(0, hidden_size, vocab_size, target) == 1
    assert flce_chunk_mem_const(1024, 0, vocab_size, target) == 1
    assert flce_chunk_mem_const(1024, hidden_size, 0, target) == 1
    assert flce_chunk_mem_const(1024, hidden_size, vocab_size, 0) == 1
    assert flce_chunk_mem_const_for_bytes(1024, hidden_size, vocab_size, 2, chunk_mb=0) is None


class _FakeCudaTensor(torch.nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def test_fused_causal_lm_loss_passes_chunk_const_on_cuda_and_honors_env(monkeypatch):
    captured: list[dict] = []

    def _fake_lce(**kwargs):
        captured.append(kwargs)
        return (torch.tensor(0.0), None, torch.tensor(1.0), None)

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _fake_lce)
    vocab_size, hidden_size = 131_072, 2688
    model = types.SimpleNamespace(
        lm_head=types.SimpleNamespace(weight=torch.empty((vocab_size, hidden_size), dtype=torch.bfloat16), bias=None)
    )
    transform = HeadTransform()
    labels = torch.zeros((1, 4), dtype=torch.long)

    # CPU tensors must not receive chunk_mem_const (keeps CPU mock tests clean).
    cpu_hidden = torch.empty((1, 4, hidden_size), dtype=torch.bfloat16)
    _fused_causal_lm_loss(model, transform, cpu_hidden, labels, None, {})
    assert "chunk_mem_const" not in captured[-1]

    # CUDA tensors get bounded chunk_mem_const matching HALO_FLCE_CHUNK_MB.
    cuda_hidden = _FakeCudaTensor(torch.empty((1, 16, hidden_size), dtype=torch.bfloat16))
    monkeypatch.delenv("HALO_FLCE_CHUNK_MB", raising=False)
    _fused_causal_lm_loss(model, transform, cuda_hidden, labels, None, {})
    assert captured[-1]["chunk_mem_const"] == flce_chunk_mem_const_for_bytes(16, hidden_size, vocab_size, 2, 1024)

    # HALO_FLCE_CHUNK_MB=0 disables the override.
    monkeypatch.setenv("HALO_FLCE_CHUNK_MB", "0")
    _fused_causal_lm_loss(model, transform, cuda_hidden, labels, None, {})
    assert "chunk_mem_const" not in captured[-1]

    # Explicit caller chunk_mem_const wins over env default.
    monkeypatch.setenv("HALO_FLCE_CHUNK_MB", "512")
    _fused_causal_lm_loss(model, transform, cuda_hidden, labels, None, {"chunk_mem_const": 7})
    assert captured[-1]["chunk_mem_const"] == 7


def test_fused_head_ce_sum_passes_chunk_const_on_cuda(monkeypatch):
    captured: list[dict] = []

    def _fake_flce(*args, **kwargs):
        captured.append(kwargs)
        return types.SimpleNamespace(loss=torch.tensor(0.0), predicted_tokens=torch.zeros(4, dtype=torch.long))

    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", _fake_flce)
    head = torch.nn.Linear(64, 1024, bias=False, dtype=torch.bfloat16)
    targets = torch.zeros(4, dtype=torch.long)

    monkeypatch.delenv("HALO_FLCE_CHUNK_MB", raising=False)
    fused_head_ce_sum(head, HeadTransform(), _FakeCudaTensor(torch.empty((4, 64), dtype=torch.bfloat16)), targets)
    assert "chunk_mem_const" in captured[-1]

    monkeypatch.setenv("HALO_FLCE_CHUNK_MB", "0")
    fused_head_ce_sum(head, HeadTransform(), _FakeCudaTensor(torch.empty((4, 64), dtype=torch.bfloat16)), targets)
    assert "chunk_mem_const" not in captured[-1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
