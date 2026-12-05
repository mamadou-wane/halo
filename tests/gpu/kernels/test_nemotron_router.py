#!/usr/bin/env python
"""GPU tests for ``nemotron_router``: exact fp32 router linear + fused group-limited sigmoid parity, ties, EP, warmup."""

from __future__ import annotations

import os
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

from halo.kernels import nemotron_router as nr
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log


def _eager_router(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    ng: int,
    tg: int,
    tk: int,
    norm: bool,
    scale: float,
):
    logits = F.linear(flat.float(), weight.float())
    scores = logits.sigmoid()
    sel = scores + bias if bias is not None else scores
    if ng > 1:
        epg = logits.shape[-1] // ng
        gs = sel.view(-1, ng, epg).topk(2, dim=-1)[0].sum(dim=-1)
        gidx = torch.topk(gs, k=tg, dim=-1, sorted=False)[1]
        gmask = torch.zeros_like(gs).scatter_(1, gidx, 1)
        smask = gmask.unsqueeze(-1).expand(-1, ng, epg).reshape(-1, logits.shape[-1])
        sel = sel.masked_fill(~smask.bool(), float("-inf"))
    tk_i = torch.topk(sel, k=tk, dim=-1, sorted=False)[1]
    tk_w = scores.gather(1, tk_i)
    if norm:
        tk_w = tk_w / (tk_w.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, tk_i, tk_w * scale


def test_lightning_and_super_vl_parity_and_gradients():
    dev = torch.device("cuda")
    torch.manual_seed(42)
    for tag, N, H, E, ng, tg, tk, scale in (
        ("lightning_4k", 4096, 2688, 128, 8, 4, 6, 2.5),
        ("lightning_16k", 16384, 2688, 128, 8, 4, 6, 2.5),
        ("super_vl_2k", 2048, 4096, 512, 8, 4, 22, 5.0),
    ):
        x0 = torch.randn(N, H, device=dev, dtype=torch.bfloat16) * 0.1
        w0 = torch.randn(E, H, device=dev, dtype=torch.bfloat16) * 0.02
        bias = torch.randn(E, device=dev, dtype=torch.float32) * 0.05
        dw = torch.randn(N, tk, device=dev, dtype=torch.float32)

        xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        le, ie, wte = _eager_router(xe, we, bias, ng, tg, tk, True, scale)

        xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        lf = nr.nemotron_router_linear_fp32(xf, wf)
        iff, wtf = nr.fused_group_limited_sigmoid_router(
            lf, bias, n_group=ng, topk_group=tg, top_k=tk, norm_topk_prob=True, routed_scaling_factor=scale
        )
        logit_rel = fro_rel_err(lf, le)
        assert logit_rel <= 1e-5, f"{tag}: logits rel err {logit_rel:.2e}"

        ie_s, pe = ie.sort(dim=-1)
        if_s, pf = iff.sort(dim=-1)
        match_rate = (ie_s == if_s).all(dim=-1).float().mean().item()
        assert match_rate == 1.0, f"{tag}: set match {match_rate:.6f} != 1.0"
        w_max = (wte.gather(1, pe) - wtf.gather(1, pf)).abs().max().item()
        assert w_max <= 1e-5, f"{tag}: weight max diff {w_max:.2e}"

        # Align upstream grad order so backward compares exact per-expert gradients
        dw_f = torch.empty_like(dw)
        dw_f.scatter_(1, pf, dw.gather(1, pe))
        wte.backward(dw)
        wtf.backward(dw_f)
        dx_rel = fro_rel_err(xf.grad, xe.grad)
        dw_rel = fro_rel_err(wf.grad, we.grad)
        log(
            f"  {tag:14s}: logits_rel={logit_rel:.2e} set_match=100% w_max={w_max:.2e} dx_rel={dx_rel:.2e} dw_rel={dw_rel:.2e}"
        )
        assert dx_rel <= 5e-4 and dw_rel <= 5e-4, f"{tag}: dx_rel={dx_rel:.2e} dw_rel={dw_rel:.2e}"


def test_equal_score_tie_breaking_and_edge_cases():
    dev = torch.device("cuda")
    # 1. All-equal zeros: strictly distinct lowest-index experts [0..5]
    l_zero = torch.zeros(16, 128, device=dev, dtype=torch.float32, requires_grad=True)
    idx, w = nr.fused_group_limited_sigmoid_router(
        l_zero, None, n_group=8, topk_group=4, top_k=6, norm_topk_prob=True, routed_scaling_factor=2.5
    )
    want = torch.arange(6, device=dev, dtype=torch.int64).unsqueeze(0).expand(16, -1)
    assert torch.equal(idx, want), f"zero tie mismatch: {idx[0].tolist()}"
    assert torch.allclose(w, torch.full_like(w, 2.5 / 6.0), atol=1e-6)
    w.sum().backward()
    assert torch.isfinite(l_zero.grad).all()

    # 2. Partial group ties biased toward groups 4..7
    bias = torch.cat([torch.zeros(64, device=dev), torch.ones(64, device=dev)])
    l_part = torch.zeros(8, 128, device=dev, dtype=torch.float32, requires_grad=True)
    idx2, w2 = nr.fused_group_limited_sigmoid_router(
        l_part, bias, n_group=8, topk_group=4, top_k=6, norm_topk_prob=True, routed_scaling_factor=2.5
    )
    want2 = torch.arange(64, 70, device=dev, dtype=torch.int64).unsqueeze(0).expand(8, -1)
    assert torch.equal(idx2, want2), f"partial tie mismatch: {idx2[0].tolist()}"
    w2.sum().backward()
    assert torch.isfinite(l_part.grad).all()

    # 3. Extreme negative logits (-100): sigmoid underflows to 0, eps prevents NaN
    l_neg = torch.full((4, 128), -100.0, device=dev, dtype=torch.float32, requires_grad=True)
    idx3, w3 = nr.fused_group_limited_sigmoid_router(
        l_neg, None, n_group=8, topk_group=4, top_k=6, norm_topk_prob=True, routed_scaling_factor=2.5
    )
    assert torch.isfinite(w3).all() and (w3 == 0).all()
    w3.sum().backward()
    assert torch.isfinite(l_neg.grad).all()


def test_topk_router_patch_toggle_and_warmup_zero_spills():
    apply_nemotron_h_patches()
    dev = torch.device("cuda")
    cfg = NemotronHConfig(
        hidden_size=256,
        n_routed_experts=128,
        num_experts_per_tok=6,
        n_group=8,
        topk_group=4,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    router = nemotron_modeling.NemotronHTopkRouter(cfg).to(device=dev, dtype=torch.bfloat16)
    torch.manual_seed(11)
    router.weight.data = torch.randn_like(router.weight) * 0.02
    router.e_score_correction_bias.data = torch.randn_like(router.e_score_correction_bias) * 0.05

    for bdt in (router.e_score_correction_bias.dtype, torch.float32):
        nr.warm_nemotron_router_kernels(
            dev,
            num_experts=128,
            n_group=8,
            topk_group=4,
            top_k=6,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
            has_bias=True,
            bias_dtype=bdt,
        )
    dev_idx = torch.cuda.current_device()
    kernels = (nr._group_limited_sigmoid_router_fwd_kernel, nr._group_limited_sigmoid_router_bwd_kernel)
    warmed = [len(k.device_caches[dev_idx][0]) for k in kernels]
    assert all(warmed), f"warmup missed binaries: {warmed}"
    for k in kernels:
        for compiled in k.device_caches[dev_idx][0].values():
            n_spills = getattr(compiled, "n_spills", 0)
            assert n_spills == 0, f"{k.__name__} spilled: {n_spills}"

    for n_tok in (1, 37, 1024, 4096):
        x = torch.randn(1, n_tok, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        dw = torch.randn(n_tok, 6, device=dev, dtype=torch.float32)
        with patch.dict(os.environ, {"HALO_NEMOTRON_FUSED_ROUTER": "1"}):
            l_f, w_f, i_f = router(x)
        x2 = x.detach().clone().requires_grad_(True)
        with patch.dict(os.environ, {"HALO_NEMOTRON_FUSED_ROUTER": "0"}):
            l_e, w_e, i_e = router(x2)
        assert fro_rel_err(l_f, l_e) <= 1e-5
        ie_s, pe = i_e.sort(dim=-1)
        if_s, pf = i_f.sort(dim=-1)
        assert torch.equal(if_s, ie_s)
        dw_f = torch.empty_like(dw)
        dw_f.scatter_(1, pf, dw.gather(1, pe))
        w_f.backward(dw_f)
        w_e.backward(dw)
        assert fro_rel_err(x.grad, x2.grad) <= 5e-4

    after = [len(k.device_caches[dev_idx][0]) for k in kernels]
    assert after == warmed, f"mid-run compile occurred: {warmed} -> {after}"


@gpu_test_main(exact_world_size=1, prefix="nemotron_router")
def run(ctx):
    checks: dict[str, bool] = {}
    record_check(
        checks, "lightning_and_super_vl_parity_and_gradients", test_lightning_and_super_vl_parity_and_gradients
    )
    record_check(checks, "equal_score_tie_breaking_and_edge_cases", test_equal_score_tie_breaking_and_edge_cases)
    record_check(
        checks, "topk_router_patch_toggle_and_warmup_zero_spills", test_topk_router_patch_toggle_and_warmup_zero_spills
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
