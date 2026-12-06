#!/usr/bin/env python
"""CPU verification for Muse Glimmer fused norms, QK-norm+RoPE, logit softcap, and scoped fused LoRA (multi-proj
and gated-activation): Triton-interpreter fp64 parity, SM90/SM103 compilation (incl. TP2 Hkv=1), warm-up RNG
preservation, gradient checkpointing preservation, and fallback guards."""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import triton
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.models.muse_glimmer import modeling_muse_glimmer
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import fused_lora, muse_glimmer
from halo.models import kernel_warmups
from halo.models.families import muse_glimmer as muse_glimmer_family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, extract_fused_lora_args
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_MARKER = "MUSE_LORA_FINDINGS:"
_INTERP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.runtime import interpreter as _ti
_orig_patch = _ti._patch_lang_tensor
def _patch_t(t, s):
    _orig_patch(t, s)
    s.set_attr(t, "__index__", lambda self: int(self.handle.data.item()))
_ti._patch_lang_tensor = _patch_t
from halo.kernels.muse_glimmer import (
    fused_muse_centered_rmsnorm,
    fused_muse_logit_softcap,
    fused_muse_qk_norm_rope,
    fused_muse_sandwich,
)
from halo.kernels.fused_lora import (
    _BLOCK,
    _U32_SCALE,
    _p4x_thresh,
    _philox4x_u32,
    fused_gated_lora_linear,
    fused_lora_multi_linear,
)

findings = []

def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-12))

@triton.jit
def _mask_ref_k(out_ptr, n_elems, p_thresh_f32, inv_keep, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK)
    t = _p4x_thresh(p_thresh_f32)
    o0, o1, o2, o3 = base + lane, base + BLOCK + lane, base + 2 * BLOCK + lane, base + 3 * BLOCK + lane
    tl.store(out_ptr + o0, tl.where(r0.to(tl.uint32) >= t, inv_keep, 0.0), mask=o0 < n_elems)
    tl.store(out_ptr + o1, tl.where(r1.to(tl.uint32) >= t, inv_keep, 0.0), mask=o1 < n_elems)
    tl.store(out_ptr + o2, tl.where(r2.to(tl.uint32) >= t, inv_keep, 0.0), mask=o2 < n_elems)
    tl.store(out_ptr + o3, tl.where(r3.to(tl.uint32) >= t, inv_keep, 0.0), mask=o3 < n_elems)

def _ref_mask(M, K, p, seed):
    n = M * K
    m = torch.empty(n, dtype=torch.float32)
    _mask_ref_k[(triton.cdiv(n, 4 * _BLOCK),)](m, n, float(p * _U32_SCALE), float(1.0 / (1.0 - p)), seed, BLOCK=_BLOCK)
    return m.view(M, K).double()

torch.manual_seed(0)

# 1. Centered RMSNorm + residual + sandwich (trained & frozen weights, empty batch)
for train_w in (False, True):
    x = torch.randn(6, 48, dtype=torch.float32, requires_grad=True)
    r = torch.randn(6, 48, dtype=torch.float32, requires_grad=True)
    wp = torch.randn(48, dtype=torch.float32, requires_grad=train_w)
    wpre = torch.randn(48, dtype=torch.float32, requires_grad=train_w)
    g1, g2 = torch.randn_like(x), torch.randn_like(x)
    xr, rr, wpr = x.detach().double().requires_grad_(True), r.detach().double().requires_grad_(True), wp.detach().double().requires_grad_(train_w)
    ref_n = xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + wpr) + rr
    ref_n.backward(g1.double())
    out_n = fused_muse_centered_rmsnorm(x, wp, 1e-5, residual=r)
    out_n.backward(g1)
    if _rel(out_n, ref_n) > 1e-5 or _rel(x.grad, xr.grad) > 1e-5 or _rel(r.grad, rr.grad) > 1e-5:
        findings.append(f"centered_rmsnorm_res(train_w={{train_w}})")
    if train_w and _rel(wp.grad, wpr.grad) > 1e-5:
        findings.append("centered_rmsnorm_dw")
    x.grad = r.grad = wp.grad = wpre.grad = None
    xr, rr = x.detach().double().requires_grad_(True), r.detach().double().requires_grad_(True)
    wpr, wprer = wp.detach().double().requires_grad_(train_w), wpre.detach().double().requires_grad_(train_w)
    r2_ref = rr + xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + 1e-8) * (1.0 + wpr)
    h_ref = r2_ref * torch.rsqrt(r2_ref.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + wprer)
    (r2_ref * g1.double() + h_ref * g2.double()).sum().backward()
    r2_out, h_out = fused_muse_sandwich(r, x, wp, wpre, 1e-8, 1e-5)
    (r2_out * g1 + h_out * g2).sum().backward()
    if max(_rel(r2_out, r2_ref), _rel(h_out, h_ref), _rel(x.grad, xr.grad), _rel(r.grad, rr.grad)) > 1e-5:
        findings.append(f"sandwich(train_w={{train_w}})")
    if train_w and max(_rel(wp.grad, wpr.grad), _rel(wpre.grad, wprer.grad)) > 1e-5:
        findings.append("sandwich_dw")

xe = torch.randn(0, 48, dtype=torch.float32, requires_grad=True)
we = torch.zeros(48, dtype=torch.float32, requires_grad=True)
fused_muse_centered_rmsnorm(xe, we, 1e-5).sum().backward()
if xe.grad.shape != (0, 48) or not torch.equal(we.grad, torch.zeros_like(we)):
    findings.append("empty_norm")

# 2. QK-norm + RoPE and NoPE (incl. TP2 Hkv=1)
for has_rope, cos_b, Hkv in ((True, 2, 2), (True, 1, 1), (False, 1, 2)):
    B, S, Hq, D = 2, 5, 6, 32
    q = torch.randn(B, S, Hq * D, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, S, Hkv * D, dtype=torch.float32, requires_grad=True)
    cos = torch.randn(cos_b, S, D, dtype=torch.float32) if has_rope else None
    sin = torch.randn(cos_b, S, D, dtype=torch.float32) if has_rope else None
    dq_g, dk_g = torch.randn(B, Hq, S, D), torch.randn(B, Hkv, S, D)
    qr, kr = q.detach().double().requires_grad_(True), k.detach().double().requires_grad_(True)
    qv, kv = qr.view(B, S, Hq, D).transpose(1, 2), kr.view(B, S, Hkv, D).transpose(1, 2)
    qv = qv * torch.rsqrt(qv.pow(2).mean(-1, keepdim=True) + 1e-5) * 3.87
    kv = kv * torch.rsqrt(kv.pow(2).mean(-1, keepdim=True) + 1e-5)
    if has_rope:
        c, s = cos.double().unsqueeze(1), sin.double().unsqueeze(1)
        def _rot(t): return torch.cat((-t[..., D//2:], t[..., :D//2]), dim=-1)
        qv, kv = qv * c + _rot(qv) * s, kv * c + _rot(kv) * s
    (qv * dq_g.double()).sum().add((kv * dk_g.double()).sum()).backward()
    qo, ko = fused_muse_qk_norm_rope(q, k, cos, sin, D, 1e-5, 3.87)
    (qo * dq_g).sum().add((ko * dk_g).sum()).backward()
    if max(_rel(qo, qv), _rel(ko, kv), _rel(q.grad, qr.grad), _rel(k.grad, kr.grad)) > 1e-5:
        findings.append(f"qk_norm_rope(rope={{has_rope}},cos_b={{cos_b}},Hkv={{Hkv}})")

# 3. Fused logit softcap (out-of-place + in-place non-leaf + odd tail)
for inplace in (False, True):
    base_x = torch.randn(7, 37, dtype=torch.float32, requires_grad=True)
    x_in = base_x * 1.0 if inplace else base_x
    g = torch.randn_like(base_x)
    xr_sc = base_x.detach().double().requires_grad_(True)
    yr = torch.tanh(xr_sc * 0.196 / 20.0) * 20.0
    yr.backward(g.double())
    y = fused_muse_logit_softcap(x_in, 0.196, 20.0, inplace=inplace)
    y.backward(g)
    if max(_rel(y, yr), _rel(base_x.grad, xr_sc.grad)) > 1e-5:
        findings.append(f"softcap(inplace={{inplace}})")

# 4. Multi-projection shared-input fused LoRA (2-way and 3-way + extra + downstream in-place op)
for n_way, has_extra, p in ((2, False, 0.25), (3, True, 0.25), (3, True, 0.0)):
    M, K, R = 13, 21, 8
    Ns = (16, 12, 10)[:n_way]
    x = torch.randn(M, K, dtype=torch.bfloat16, requires_grad=True)
    bws = [torch.randn(n, K, dtype=torch.bfloat16) for n in Ns]
    las = [torch.randn(R, K, dtype=torch.bfloat16, requires_grad=True) for _ in Ns]
    lbs = [torch.randn(n, R, dtype=torch.bfloat16, requires_grad=True) for n in Ns]
    ew = torch.randn(14, K, dtype=torch.bfloat16) if has_extra else None
    gos = [torch.randn(M, n, dtype=torch.bfloat16) for n in Ns] + ([torch.randn(M, 14, dtype=torch.bfloat16)] if has_extra else [])
    torch.manual_seed(88)
    sds = [int(torch.randint(0, 2**31 - 1, (1,)).item()) for _ in range(n_way)] if p > 0.0 else [0] * n_way
    torch.manual_seed(88)
    outs = fused_lora_multi_linear(x, tuple((bws[i], None, las[i], lbs[i], 2.0) for i in range(n_way)), p, extra=(ew, None) if has_extra else None)
    outs[0].add_(0.0)  # verify detached view allows downstream in-place ops
    sum((o * g).sum() for o, g in zip(outs, gos)).backward()
    xr = x.detach().double().requires_grad_(True)
    lars = [t.detach().double().requires_grad_(True) for t in las]
    lbrs = [t.detach().double().requires_grad_(True) for t in lbs]
    refs = []
    for i in range(n_way):
        xd = xr * _ref_mask(M, K, p, sds[i]) if p > 0.0 else xr
        refs.append(xr @ bws[i].double().t() + (xd @ lars[i].t() @ lbrs[i].t()) * 2.0)
    if has_extra:
        refs.append(xr @ ew.double().t())
    sum((r * g.double()).sum() for r, g in zip(refs, gos)).backward()
    errs = [_rel(x.grad, xr.grad)] + [_rel(o, r) for o, r in zip(outs, refs)] + [_rel(a.grad, ar.grad) for a, ar in zip(las, lars)] + [_rel(b.grad, br.grad) for b, br in zip(lbs, lbrs)]
    if max(errs) > 2.5e-2:
        findings.append(f"multi_lora(n={{n_way}},extra={{has_extra}},p={{p}},max={{max(errs)}})")

# 5. Fused GatedAct (SwiGLU & SigMul) + LoRA (p=0 and p=0.25, odd tail, downstream in-place op)
for is_swi in (True, False):
    for p in (0.0, 0.25):
        M, K, N, R = 11, 23, 15, 8
        a = torch.randn(M, K, dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(M, K, dtype=torch.bfloat16, requires_grad=True)
        bw = torch.randn(N, K, dtype=torch.bfloat16)
        la = torch.randn(R, K, dtype=torch.bfloat16, requires_grad=True)
        lb = torch.randn(N, R, dtype=torch.bfloat16, requires_grad=True)
        go = torch.randn(M, N, dtype=torch.bfloat16)
        torch.manual_seed(91)
        sd = int(torch.randint(0, 2**31 - 1, (1,)).item())
        torch.manual_seed(91)
        out = fused_gated_lora_linear(a, b, bw, None, la, lb, 2.0, p, is_swiglu=is_swi)
        out.add_(0.0)
        out.backward(go)
        ar, br, lar, lbr = (t.detach().double().requires_grad_(True) for t in (a, b, la, lb))
        act = (F.silu(ar) if is_swi else torch.sigmoid(ar)) * br
        act_d = act * _ref_mask(M, K, p, sd) if p > 0.0 else act
        ref = act @ bw.double().t() + (act_d @ lar.t() @ lbr.t()) * 2.0
        ref.backward(go.double())
        errs = (_rel(out, ref), _rel(a.grad, ar.grad), _rel(b.grad, br.grad), _rel(la.grad, lar.grad), _rel(lb.grad, lbr.grad))
        if max(errs) > 3e-2:
            findings.append(f"gated_lora(swi={{is_swi}},p={{p}},errs={{errs}})")

print({_MARKER!r} + "|".join(findings))
"""


def test_interpreted_muse_and_lora_kernels_match_fp64():
    findings = probe_findings(_INTERP_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


def test_all_muse_and_lora_kernels_compile_for_sm90_and_sm103():
    p4_sig = {"n_full": "i32", "tail": "i32", "p_thresh_f32": "fp32", "inv_keep": "fp32", "seed": "i32"}
    mp4_sig = {
        "n_full": "i32",
        "tail": "i32",
        "p_thresh_f32": "fp32",
        "inv_keep": "fp32",
        "s0": "i32",
        "s1": "i32",
        "s2": "i32",
    }
    specs = (
        (
            muse_glimmer._centered_rmsnorm_fwd_kernel,
            dict.fromkeys(("x_ptr", "w_ptr", "res_ptr", "out_ptr"), "*bf16")
            | {"rstd_ptr": "*fp32", "eps": "fp32"}
            | dict.fromkeys(("n_rows", "D", "stride_x", "stride_r", "stride_o"), "i32"),
            {"ADD_RESIDUAL": True, "BLOCK_D": 8192},
            {"num_warps": 8},
        ),
        (
            muse_glimmer._sandwich_centered_bwd_kernel,
            dict.fromkeys(
                ("attn_ptr", "res2_ptr", "wp_ptr", "wpre_ptr", "dr2_ptr", "dh_ptr", "dres_ptr", "dattn_ptr"), "*bf16"
            )
            | dict.fromkeys(("rp_ptr", "rpre_ptr"), "*fp32")
            | dict.fromkeys(
                ("n_rows", "D", "stride_a", "stride_r2", "stride_dr2", "stride_dh", "stride_dr", "stride_da"),
                "i32",
            ),
            {"HAS_DR2": True, "HAS_DH": True, "BLOCK_D": 8192},
            {"num_warps": 16},
        ),
        (
            muse_glimmer._qk_norm_rope_fwd_kernel,
            dict.fromkeys(("q_ptr", "k_ptr", "cos_ptr", "sin_ptr", "qo_ptr", "ko_ptr"), "*bf16")
            | {"rq_ptr": "*fp32", "rk_ptr": "*fp32", "eps": "fp32", "qk_scale": "fp32"}
            | dict.fromkeys(("B", "S", "Hq", "Hkv", "q_blocks", "sq_t", "sk_t", "cs_b", "cs_s"), "i32"),
            {"HAS_ROPE": True, "HALF": 64, "BH": 4},
            {"num_warps": 4},
        ),
        (
            muse_glimmer._qk_norm_rope_bwd_kernel,
            dict.fromkeys(("q_ptr", "k_ptr", "cos_ptr", "sin_ptr", "dq_ptr", "dk_ptr", "dqi_ptr", "dki_ptr"), "*bf16")
            | {"rq_ptr": "*fp32", "rk_ptr": "*fp32", "qk_scale": "fp32"}
            | dict.fromkeys(
                (
                    "B",
                    "S",
                    "Hq",
                    "Hkv",
                    "q_blocks",
                    "sq_t",
                    "sk_t",
                    "dqb",
                    "dqh",
                    "dqs",
                    "dkb",
                    "dkh",
                    "dks",
                    "cs_b",
                    "cs_s",
                ),
                "i32",
            ),
            {"HAS_ROPE": True, "HALF": 64, "BH": 4},
            {"num_warps": 4},
        ),
        (
            muse_glimmer._muse_softcap_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "y_ptr": "*bf16",
                "n_full": "i32",
                "tail": "i32",
                "two_scale_in": "fp32",
                "cap": "fp32",
            },
            {"BLOCK": 2048},
            {"num_warps": 8},
        ),
        (
            muse_glimmer._muse_softcap_bwd_kernel,
            {
                "y_ptr": "*bf16",
                "dy_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "n_full": "i32",
                "tail": "i32",
                "inv_cap": "fp32",
                "mult": "fp32",
            },
            {"BLOCK": 2048},
            {"num_warps": 8},
        ),
        (
            fused_lora._multi_philox4x_dropout_fwd_kernel,
            dict.fromkeys(("x_ptr", "y0", "y1", "y2"), "*bf16") | mp4_sig,
            {"N_OUT": 3, "BLOCK": 1024},
            {"num_warps": 8},
        ),
        (
            fused_lora._multi_philox4x_masked_add_kernel,
            dict.fromkeys(("dx_ptr", "l0", "l1", "l2"), "*bf16") | mp4_sig,
            {"N_IN": 3, "BLOCK": 1024},
            {"num_warps": 8},
        ),
        (
            fused_lora._gated_act_philox4x_fwd_kernel,
            dict.fromkeys(("ap", "bp", "yp", "ydp"), "*bf16") | p4_sig,
            {"IS_SWIGLU": True, "HAS_DROP": True, "BLOCK": 1024},
            {"num_warps": 8},
        ),
        (
            fused_lora._gated_act_philox4x_bwd_kernel,
            dict.fromkeys(("ap", "bp", "dxbp", "dxlp", "dap", "dbp"), "*bf16") | p4_sig,
            {"IS_SWIGLU": True, "HAS_DROP": True, "BLOCK": 1024},
            {"num_warps": 8},
        ),
    )
    for fn, sig, const, opts in specs:
        src = ASTSource(fn, signature=sig, constexprs=const)
        for cc in (90, 103):
            compiled = triton.compile(src, target=GPUTarget("cuda", cc, 32), options=opts)
            assert compiled.asm["ptx"]


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_muse_glimmer_patched_decoder_layer_keeps_gradient_checkpointing(use_reentrant):
    apply_muse_glimmer_patches()
    apply_muse_glimmer_patches()  # idempotent
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    layers = [m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]
    assert layers and all(layer.gradient_checkpointing for layer in layers)
    counts = [0] * len(layers)
    for i, layer in enumerate(layers):
        layer.self_attn.register_forward_pre_hook(lambda *_a, i=i: counts.__setitem__(i, counts[i] + 1))
    ids = torch.randint(0, model.get_input_embeddings().num_embeddings, (2, 8))
    model(input_ids=ids).logits.float().square().mean().backward()
    assert counts == [2] * len(layers)


def test_warmup_preserves_rng_state_and_lora_extractor_guards(caplog):
    def _rng_consuming_warmup(_model):
        torch.randn(16)
        torch.randint(0, 1000, (8,))

    mod = nn.Linear(4, 4)
    kernel_warmups.register_kernel_warmup(_rng_consuming_warmup)
    try:
        torch.manual_seed(1234)
        state_before = torch.get_rng_state().clone()
        kernel_warmups.warm_registered_kernels(mod)
        assert torch.equal(torch.get_rng_state(), state_before)
    finally:
        kernel_warmups._warmups.remove(_rng_consuming_warmup)

    base = nn.Sequential(nn.Linear(32, 16, bias=False).to(torch.bfloat16))
    peft_model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["0"]))
    lora_mod = next(m for m in peft_model.modules() if isinstance(m, PeftLoraLinear))
    x_cpu = torch.randn(4, 32, dtype=torch.bfloat16)
    assert extract_fused_lora_args(lora_mod, x_cpu) is None

    # Fake CUDA input: mismatched fp32 adapters must return None and warn exactly once on global rank 0.
    x_fake_cuda = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, device=torch.device("cpu"))
    muse_glimmer_family._warned_fallbacks.clear()
    with caplog.at_level(logging.WARNING, logger=muse_glimmer_family.__name__):
        assert extract_fused_lora_args(lora_mod, x_fake_cuda) is None
        assert extract_fused_lora_args(lora_mod, x_fake_cuda) is None
    lora_warns = [r.getMessage() for r in caplog.records if "fused LoRA off" in r.getMessage()]
    assert len(lora_warns) == 1 and "adapters are" in lora_warns[0]

    # Casting adapters to bf16 makes the module eligible; HALO_FUSED_LORA=0 turns it off cleanly.
    lora_mod.to(torch.bfloat16)
    assert extract_fused_lora_args(lora_mod, x_fake_cuda) is not None
    with patch.dict(os.environ, {"HALO_FUSED_LORA": "0"}):
        assert extract_fused_lora_args(lora_mod, x_fake_cuda) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
