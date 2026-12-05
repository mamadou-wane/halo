#!/usr/bin/env python
"""CPU tests for Nemotron-H's fused router linear and group-limited sigmoid router guards, tie-breaking, and fallback."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.nemotron_router import (
    nemotron_router_linear_fp32,
    supports_nemotron_group_limited_router,
    supports_nemotron_router_linear,
    uses_nemotron_fused_router,
)
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "NEMOTRON_ROUTER_FINDINGS:"


def test_uses_nemotron_fused_router_honors_env(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_ROUTER", raising=False)
    assert uses_nemotron_fused_router() is True
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_ROUTER", "0")
    assert uses_nemotron_fused_router() is False
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_ROUTER", "1")
    assert uses_nemotron_fused_router() is True


def test_supports_nemotron_router_linear_guards(monkeypatch):
    x = torch.zeros((4, 64), dtype=torch.bfloat16)
    w = torch.zeros((16, 64), dtype=torch.bfloat16)
    assert supports_nemotron_router_linear(x, w) is False  # off CUDA

    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    assert supports_nemotron_router_linear(x, w) is True
    assert supports_nemotron_router_linear(x.float(), w.float()) is False  # fp32 stays eager
    assert supports_nemotron_router_linear(x.half(), w.half()) is False  # fp16 stays eager
    assert supports_nemotron_router_linear(x, torch.zeros((14, 64), dtype=torch.bfloat16)) is False  # unaligned E
    assert supports_nemotron_router_linear(torch.zeros((0, 64), dtype=torch.bfloat16), w) is False  # empty
    assert supports_nemotron_router_linear(x.as_subclass(CudaLike), w) is False  # tensor subclass


def test_supports_nemotron_group_limited_router_guards(monkeypatch):
    logits = torch.zeros((4, 128), dtype=torch.float32)
    bias = torch.zeros((128,), dtype=torch.float32)
    assert supports_nemotron_group_limited_router(logits, bias, 8, 4, 6) is False  # off CUDA

    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    assert supports_nemotron_group_limited_router(logits, bias, 8, 4, 6) is True
    assert supports_nemotron_group_limited_router(logits, None, 1, 1, 6) is True
    assert supports_nemotron_group_limited_router(torch.zeros((4, 96)), None, 8, 4, 6) is False  # non-pow2 E
    assert supports_nemotron_group_limited_router(torch.zeros((4, 16)), None, 16, 4, 2) is False  # e_per_g < 2
    assert supports_nemotron_group_limited_router(logits, torch.zeros((64,)), 8, 4, 6) is False  # bad bias shape
    assert supports_nemotron_group_limited_router(logits.as_subclass(CudaLike), bias, 8, 4, 6) is False


def test_router_linear_falls_back_cleanly_on_cpu():
    torch.manual_seed(0)
    x = torch.randn((8, 64), dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((16, 64), dtype=torch.bfloat16, requires_grad=True)
    out = nemotron_router_linear_fp32(x, w)
    ref = torch.nn.functional.linear(x.float(), w.float())
    assert out.dtype == torch.float32 and torch.equal(out, ref)


def test_triton_interpreter_parity_and_tie_breaking():
    """Verify group-limited sigmoid router forward/backward and equal-score tie-breaking under TRITON_INTERPRET=1."""
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.nemotron_router import fused_group_limited_sigmoid_router

def eager_ref(logits, bias, n_group, topk_group, top_k, norm_topk, scaling, eps=1e-20):
    scores = logits.sigmoid()
    sel = scores + bias if bias is not None else scores
    if n_group > 1:
        epg = logits.shape[-1] // n_group
        gs = sel.view(-1, n_group, epg).topk(2, dim=-1)[0].sum(dim=-1)
        gidx = torch.topk(gs, k=topk_group, dim=-1, sorted=False)[1]
        gmask = torch.zeros_like(gs).scatter_(1, gidx, 1)
        smask = gmask.unsqueeze(-1).expand(-1, n_group, epg).reshape(-1, logits.shape[-1])
        sel = sel.masked_fill(~smask.bool(), float("-inf"))
    tk_i = torch.topk(sel, k=top_k, dim=-1, sorted=False)[1]
    tk_w = scores.gather(1, tk_i)
    if norm_topk:
        tk_w = tk_w / (tk_w.sum(dim=-1, keepdim=True) + eps)
    return tk_i, tk_w * scaling

findings = []
torch.manual_seed(7)
for tag, E, ng, tg, tk, norm, has_bias in (
    ("group8_norm_bias", 32, 4, 2, 4, True, True),
    ("group1_nonorm_nobias", 16, 1, 1, 3, False, False),
):
    l0 = torch.randn(6, E, dtype=torch.float32) * 0.7
    b0 = (torch.randn(E, dtype=torch.float32) * 0.2) if has_bias else None
    dw = torch.randn(6, tk, dtype=torch.float32)
    le = l0.clone().requires_grad_(True)
    ie, we = eager_ref(le, b0, ng, tg, tk, norm, 2.5)
    lf = l0.clone().requires_grad_(True)
    if_, wf = fused_group_limited_sigmoid_router(
        lf, b0, n_group=ng, topk_group=tg, top_k=tk, norm_topk_prob=norm, routed_scaling_factor=2.5
    )
    ie_s, pe = ie.sort(dim=-1)
    if_s, pf = if_.sort(dim=-1)
    if not torch.equal(ie_s, if_s):
        findings.append(f"{tag}: index set mismatch")
    else:
        wdiff = (we.gather(1, pe) - wf.gather(1, pf)).abs().max().item()
        if wdiff > 1e-6:
            findings.append(f"{tag}: weight diff {wdiff:.2e}")
        # Align upstream grad to identical expert ordering for exact backward check
        dw_f = torch.empty_like(dw)
        dw_f.scatter_(1, pf, dw.gather(1, pe))
        we.backward(dw)
        wf.backward(dw_f)
        gdiff = (le.grad - lf.grad).abs().max().item()
        if gdiff > 1e-5:
            findings.append(f"{tag}: d_logits diff {gdiff:.2e}")

# Tie-breaking: all-equal logits + partial ties must pick strictly distinct lowest-index experts
for tag, l_tie, b_tie, want_idx in (
    ("all_zero_ties", torch.zeros(3, 16), None, [0, 1, 2, 3]),
    ("group_tie_with_bias", torch.zeros(2, 16), torch.tensor([0.0]*8 + [1.0]*8), [8, 9, 10, 11]),
):
    lt = l_tie.clone().requires_grad_(True)
    it, wt = fused_group_limited_sigmoid_router(
        lt, b_tie, n_group=4, topk_group=2, top_k=4, norm_topk_prob=True, routed_scaling_factor=2.5
    )
    for r in range(lt.shape[0]):
        row_idx = it[r].tolist()
        if len(set(row_idx)) != 4 or row_idx != want_idx:
            findings.append(f"{tag} row {r}: got {row_idx}, want {want_idx}")
    wt.sum().backward()
    if not torch.isfinite(lt.grad).all():
        findings.append(f"{tag}: non-finite grad")

print("NEMOTRON_ROUTER_FINDINGS:" + "|".join(findings))
"""
    findings = probe_findings(script, _MARKER)
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
