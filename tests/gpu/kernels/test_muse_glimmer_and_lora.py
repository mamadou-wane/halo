#!/usr/bin/env python
"""GPU verification for Muse Glimmer fused norms, QK-norm+RoPE (incl. TP2 Hkv=1), logit softcap, and scoped fused
Philox4x LoRA: fp64/fp32 parity on 30B shapes, bitwise repeatability, tiny-model logits+grad parity, RNG-isolated
warm-ups, zero post-warmup compiles, and zero spills across all cached binaries."""

from __future__ import annotations

import copy
import os
from unittest.mock import patch

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
)

from halo.kernels import fused_lora, muse_glimmer
from halo.kernels.fused_lora import fused_gated_lora_linear, fused_lora_multi_linear
from halo.kernels.muse_glimmer import (
    fused_muse_centered_rmsnorm,
    fused_muse_logit_softcap,
    fused_muse_qk_norm_rope,
    fused_muse_sandwich,
)
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families import muse_glimmer as muse_glimmer_family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.fused_lora_reference import philox_dropout_mask
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_ROW_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)

_KERNELS = (
    muse_glimmer._centered_rmsnorm_fwd_kernel,
    muse_glimmer._centered_rmsnorm_bwd_kernel,
    muse_glimmer._sandwich_centered_fwd_kernel,
    muse_glimmer._sandwich_centered_bwd_kernel,
    muse_glimmer._qk_norm_rope_fwd_kernel,
    muse_glimmer._qk_norm_rope_bwd_kernel,
    muse_glimmer._muse_softcap_fwd_kernel,
    muse_glimmer._muse_softcap_bwd_kernel,
    fused_lora._multi_philox4x_dropout_fwd_kernel,
    fused_lora._multi_philox4x_masked_add_kernel,
    fused_lora._gated_act_philox4x_fwd_kernel,
    fused_lora._gated_act_philox4x_bwd_kernel,
)


def _compile_counts() -> dict[str, int]:
    dev = torch.cuda.current_device()
    return {k.__name__: len(k.device_caches[dev][0]) for k in _KERNELS}


def _assert_zero_spills() -> None:
    dev_idx = torch.cuda.current_device()
    for k in _KERNELS:
        for b in k.device_caches[dev_idx][0].values():
            assert b.n_spills == 0, f"spills={b.n_spills} in {k.__name__}"


def _finalize_from_cold_caches(model: torch.nn.Module) -> dict[str, int]:
    _assert_zero_spills()
    dev = torch.cuda.current_device()
    for k in _KERNELS:
        k.device_caches[dev][0].clear()
    assert all(v == 0 for v in _compile_counts().values())
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone()
    finalize_loaded_model(model)
    assert torch.equal(torch.get_rng_state(), cpu_rng), "warm-up perturbed CPU RNG"
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng), "warm-up perturbed CUDA RNG"
    counts = _compile_counts()
    missing = [k for k, v in counts.items() if v == 0]
    assert not missing, f"finalize_loaded_model did not warm all 12 kernels: missing={missing}"
    return counts


def _run_counting_routes(fn):
    counts = {"multi": 0, "gated": 0, "sandwich": 0, "peft": 0}
    orig_multi = muse_glimmer_family.fused_lora_multi_linear
    orig_gated = muse_glimmer_family.fused_gated_lora_linear
    orig_sand = muse_glimmer_family.fused_muse_sandwich
    orig_peft = PeftLoraLinear.forward

    def _wrap(key, orig):
        def _inner(*args, **kwargs):
            counts[key] += 1
            return orig(*args, **kwargs)

        return _inner

    with (
        patch.object(muse_glimmer_family, "fused_lora_multi_linear", _wrap("multi", orig_multi)),
        patch.object(muse_glimmer_family, "fused_gated_lora_linear", _wrap("gated", orig_gated)),
        patch.object(muse_glimmer_family, "fused_muse_sandwich", _wrap("sandwich", orig_sand)),
        patch.object(PeftLoraLinear, "forward", _wrap("peft", orig_peft)),
    ):
        result = fn()
    return result, counts


def _check_norms_sandwich_and_softcap() -> None:
    dev = torch.device("cuda")
    for dtype, tol in ((torch.float32, 2e-5), (torch.bfloat16, 4e-3)):
        for train_w in (False, True):
            torch.manual_seed(10)
            x = (torch.randn(2048, 6656, device=dev, dtype=dtype) * 0.01).requires_grad_(True)
            r = torch.randn(2048, 6656, device=dev, dtype=dtype, requires_grad=True)
            wp = torch.randn(6656, device=dev, dtype=dtype).mul_(0.1).detach().requires_grad_(train_w)
            wpre = torch.randn(6656, device=dev, dtype=dtype).mul_(0.1).detach().requires_grad_(train_w)
            g1, g2 = torch.randn_like(x), torch.randn_like(x)
            xr, rr = x.detach().double().requires_grad_(True), r.detach().double().requires_grad_(True)
            wpr, wprer = wp.detach().double().requires_grad_(train_w), wpre.detach().double().requires_grad_(train_w)
            r2_ref = rr + xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + 1e-8) * (1.0 + wpr)
            h_ref = r2_ref * torch.rsqrt(r2_ref.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + wprer)
            (r2_ref * g1.double() + h_ref * g2.double()).sum().backward()
            r2, h = fused_muse_sandwich(r, x, wp, wpre, 1e-8, 1e-5)
            (r2 * g1 + h * g2).sum().backward()
            errs = [
                fro_rel_err(r2, r2_ref),
                fro_rel_err(h, h_ref),
                fro_rel_err(x.grad, xr.grad),
                fro_rel_err(r.grad, rr.grad),
            ]
            if train_w:
                errs.extend([fro_rel_err(wp.grad, wpr.grad), fro_rel_err(wpre.grad, wprer.grad)])
            assert max(errs) <= tol, f"sandwich {dtype} train_w={train_w}: {errs}"
            r2_b, h_b = fused_muse_sandwich(r.detach(), x.detach(), wp.detach(), wpre.detach(), 1e-8, 1e-5)
            assert torch.equal(r2, r2_b) and torch.equal(h, h_b)
            y = fused_muse_centered_rmsnorm(
                x.detach().requires_grad_(True), wp.detach(), 1e-8, residual=r.detach().requires_grad_(True)
            )
            y.backward(g1)
            assert fro_rel_err(y, r2_ref) <= tol
        for inplace in (False, True):
            lg = torch.randn(512, 4099, device=dev, dtype=dtype, requires_grad=True)
            g = torch.randn_like(lg)
            lgr = lg.detach().double().requires_grad_(True)
            yr = torch.tanh(lgr * 0.19611613513818404 / 20.0) * 20.0
            yr.backward(g.double())
            y = fused_muse_logit_softcap(lg * 1.0 if inplace else lg, 0.19611613513818404, 20.0, inplace=inplace)
            y.backward(g)
            assert max(fro_rel_err(y, yr), fro_rel_err(lg.grad, lgr.grad)) <= tol


def _check_qk_norm_rope() -> None:
    dev = torch.device("cuda")
    for Hq, Hkv in ((32, 2), (16, 1)):  # full 30B + TP2 Hkv=1
        B, S, D = 2, 1024, 128
        for has_rope in (True, False):
            for dtype, tol in ((torch.float32, 2e-5), (torch.bfloat16, 4e-3)):
                torch.manual_seed(20)
                q = torch.randn(B, S, Hq * D, device=dev, dtype=dtype, requires_grad=True)
                k = torch.randn(B, S, Hkv * D, device=dev, dtype=dtype, requires_grad=True)
                cos = torch.randn(B, S, D, device=dev, dtype=dtype) if has_rope else None
                sin = torch.randn(B, S, D, device=dev, dtype=dtype) if has_rope else None
                dq_g = torch.randn(B, Hq, S, D, device=dev, dtype=dtype)
                dk_g = torch.randn(B, Hkv, S, D, device=dev, dtype=dtype)
                qr, kr = q.detach().double().requires_grad_(True), k.detach().double().requires_grad_(True)
                qv, kv = qr.view(B, S, Hq, D).transpose(1, 2), kr.view(B, S, Hkv, D).transpose(1, 2)
                qv = qv * torch.rsqrt(qv.pow(2).mean(-1, keepdim=True) + 1e-5) * 3.87
                kv = kv * torch.rsqrt(kv.pow(2).mean(-1, keepdim=True) + 1e-5)
                if has_rope:
                    c, s = cos.double().unsqueeze(1), sin.double().unsqueeze(1)
                    qv = qv * c + torch.cat((-qv[..., D // 2 :], qv[..., : D // 2]), dim=-1) * s
                    kv = kv * c + torch.cat((-kv[..., D // 2 :], kv[..., : D // 2]), dim=-1) * s
                (qv * dq_g.double()).sum().add((kv * dk_g.double()).sum()).backward()
                qo, ko = fused_muse_qk_norm_rope(q, k, cos, sin, D, 1e-5, 3.87)
                (qo * dq_g).sum().add((ko * dk_g).sum()).backward()
                errs = [
                    fro_rel_err(qo, qv),
                    fro_rel_err(ko, kv),
                    fro_rel_err(q.grad, qr.grad),
                    fro_rel_err(k.grad, kr.grad),
                ]
                assert max(errs) <= tol, f"qk_norm_rope Hq={Hq} Hkv={Hkv} rope={has_rope} {dtype}: {errs}"


def _check_fused_lora() -> None:
    dev, dt = torch.device("cuda"), torch.bfloat16
    for Ns, has_extra in (((19968, 19968), False), ((4096, 256, 256), True)):
        M, K, R, p = 1024, 6656, 64, 0.05
        torch.manual_seed(31)
        x = torch.randn(M, K, device=dev, dtype=dt, requires_grad=True)
        bws = [torch.randn(n, K, device=dev, dtype=dt).mul_(0.02) for n in Ns]
        las = [torch.randn(R, K, device=dev, dtype=dt).mul_(0.02).detach().requires_grad_(True) for _ in Ns]
        lbs = [torch.randn(n, R, device=dev, dtype=dt).mul_(0.02).detach().requires_grad_(True) for n in Ns]
        ew = torch.randn(4096, K, device=dev, dtype=dt).mul_(0.02) if has_extra else None
        gos = [torch.randn(M, n, device=dev, dtype=dt) for n in Ns] + (
            [torch.randn(M, 4096, device=dev, dtype=dt)] if has_extra else []
        )
        torch.manual_seed(101)
        seeds = [int(torch.randint(0, 2**31 - 1, (1,)).item()) for _ in Ns]
        torch.manual_seed(101)
        outs = fused_lora_multi_linear(
            x,
            tuple((bws[i], None, las[i], lbs[i], 2.0) for i in range(len(Ns))),
            p,
            extra=(ew, None) if has_extra else None,
        )
        outs[0].add_(0.0)
        sum((o * g).sum() for o, g in zip(outs, gos, strict=True)).backward()
        xr = x.detach().float().requires_grad_(True)
        lars = [t.detach().float().requires_grad_(True) for t in las]
        lbrs = [t.detach().float().requires_grad_(True) for t in lbs]
        refs = [
            xr @ bws[i].float().t()
            + ((xr * philox_dropout_mask(M, K, p, seeds[i], dev)) @ lars[i].t() @ lbrs[i].t()) * 2.0
            for i in range(len(Ns))
        ]
        if has_extra:
            refs.append(xr @ ew.float().t())
        sum((r * g.float()).sum() for r, g in zip(refs, gos, strict=True)).backward()
        errs = (
            [fro_rel_err(x.grad, xr.grad)]
            + [fro_rel_err(o, r) for o, r in zip(outs, refs, strict=True)]
            + [fro_rel_err(a.grad, ar.grad) for a, ar in zip(las, lars, strict=True)]
            + [fro_rel_err(b.grad, br.grad) for b, br in zip(lbs, lbrs, strict=True)]
        )
        assert max(errs) <= 6e-3, f"multi_lora Ns={Ns}: {errs}"

    for K, is_swi in ((19968, True), (4096, False)):
        M, N, R = 1024, 6656, 64
        for p in (0.0, 0.05):
            torch.manual_seed(32)
            a = torch.randn(M, K, device=dev, dtype=dt, requires_grad=True)
            b = torch.randn(M, K, device=dev, dtype=dt, requires_grad=True)
            bw = torch.randn(N, K, device=dev, dtype=dt).mul_(0.02)
            la = torch.randn(R, K, device=dev, dtype=dt).mul_(0.02).detach().requires_grad_(True)
            lb = torch.randn(N, R, device=dev, dtype=dt).mul_(0.02).detach().requires_grad_(True)
            go = torch.randn(M, N, device=dev, dtype=dt)
            torch.manual_seed(102)
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            torch.manual_seed(102)
            out = fused_gated_lora_linear(a, b, bw, None, la, lb, 2.0, p, is_swiglu=is_swi)
            out.add_(0.0)
            out.backward(go)
            ar, br, lar, lbr = (t.detach().float().requires_grad_(True) for t in (a, b, la, lb))
            act = (F.silu(ar) if is_swi else torch.sigmoid(ar)) * br
            act_d = act * philox_dropout_mask(M, K, p, seed, dev) if p > 0.0 else act
            ref = act @ bw.float().t() + (act_d @ lar.t() @ lbr.t()) * 2.0
            ref.backward(go.float())
            errs = [
                fro_rel_err(out, ref),
                fro_rel_err(a.grad, ar.grad),
                fro_rel_err(b.grad, br.grad),
                fro_rel_err(la.grad, lar.grad),
                fro_rel_err(lb.grad, lbr.grad),
            ]
            assert max(errs) <= 6e-3, f"gated_lora swi={is_swi} p={p}: {errs}"


def _build_tiny_muse_lora(dtype: torch.dtype, lora_dropout: float, lora_b_scale: float = 0.3) -> torch.nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=dtype).train()
    model = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, lora_dropout=lora_dropout, target_modules=_ROW_LORA_REGEX)
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(dtype)
                if "lora_B" in name:
                    p.copy_(torch.randn_like(p) * lora_b_scale)
        for mod in model.modules():
            if isinstance(mod, MuseGlimmerTextCenteredRMSNorm):
                mod.weight.copy_(torch.randn_like(mod.weight) * 0.3)
    return model


def _check_tiny_model_and_warmup() -> None:
    apply_muse_glimmer_patches()
    dev = torch.device("cuda")

    # 1. Non-trivial fp32 Muse-kernels leg (logits + every trainable param grad within 2e-4)
    m32 = _build_tiny_muse_lora(torch.float32, 0.0)
    r32 = copy.deepcopy(m32)
    after_fp32_warm = _finalize_from_cold_caches(m32)

    ids32 = torch.randint(0, 256, (2, 32), device=dev)
    o32_f = m32(input_ids=ids32, labels=ids32)
    o32_f.loss.backward()
    with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "0", "HALO_FUSED_LORA": "0"}):
        o32_e = r32(input_ids=ids32, labels=ids32)
        o32_e.loss.backward()
    assert fro_rel_err(o32_f.logits, o32_e.logits) <= 2e-4
    for (n, pf), (_, pe) in zip(m32.named_parameters(), r32.named_parameters(), strict=True):
        if pf.requires_grad:
            assert fro_rel_err(pf.grad, pe.grad) <= 2e-4, f"fp32 grad mismatch on {n}"

    # 2a. Single decoder layer bf16 fused LoRA vs eager bf16 anchored to fp32 (still under fp32 warm-up: 0 compiles)
    base = copy.deepcopy(m32).to(torch.bfloat16)
    base.zero_grad(set_to_none=True)
    layers = [m for m in base.modules() if isinstance(m, MuseGlimmerTextDecoderLayer)]
    assert layers
    l32 = copy.deepcopy(next(m for m in r32.modules() if isinstance(m, MuseGlimmerTextDecoderLayer))).float()
    lbf = copy.deepcopy(l32).to(torch.bfloat16)
    lbf_e = copy.deepcopy(lbf)
    h_in = torch.randn(2, 32, l32.hidden_size, device=dev, dtype=torch.bfloat16, requires_grad=True)
    h_in_e = h_in.detach().clone().requires_grad_(True)
    h32 = h_in.detach().float().requires_grad_(True)
    cos32 = torch.ones(2, 32, l32.self_attn.head_dim, device=dev, dtype=torch.float32)
    sin32 = torch.zeros(2, 32, l32.self_attn.head_dim, device=dev, dtype=torch.float32)
    cos_b, sin_b = cos32.to(torch.bfloat16), sin32.to(torch.bfloat16)
    g_l = torch.randn_like(h_in)
    with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "0", "HALO_FUSED_LORA": "0"}):
        y32 = l32(h32, position_embeddings=(cos32, sin32))
        y32.backward(g_l.float())
        ybf_e = lbf_e(h_in_e, position_embeddings=(cos_b, sin_b))
        ybf_e.backward(g_l)
    ybf = lbf(h_in, position_embeddings=(cos_b, sin_b))
    ybf.backward(g_l)
    assert fro_rel_err(ybf, y32) <= 1.5e-2
    for (n, pf), (_, pe), (_, p32) in zip(
        lbf.named_parameters(), lbf_e.named_parameters(), l32.named_parameters(), strict=True
    ):
        if pf.requires_grad:
            fe, ee = fro_rel_err(pf.grad, p32.grad), fro_rel_err(pe.grad, p32.grad)
            assert fe <= max(1.5 * ee, 1.5e-2), f"1-layer bf16+LoRA grad on {n}: fused={fe:.4f} eager={ee:.4f}"
    assert _compile_counts() == after_fp32_warm, f"fp32 warm-up missed bf16 kernels: {_compile_counts()}"

    # 2b. Full 8-layer bf16 fused vs eager anchored to fp32 (from cold caches; copy ref after finalize repairs inv_freq)
    after_bf16_warm = _finalize_from_cold_caches(base)
    ref = copy.deepcopy(base)
    expected_routes = {"multi": 2 * len(layers), "gated": 2 * len(layers), "sandwich": len(layers), "peft": 0}
    out_f, routes_p0 = _run_counting_routes(lambda: base(input_ids=ids32, labels=ids32))
    assert routes_p0 == expected_routes, f"p=0 route counts {routes_p0} != {expected_routes}"
    out_f.loss.backward()
    with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "0", "HALO_FUSED_LORA": "0"}):
        out_e = ref(input_ids=ids32, labels=ids32)
        out_e.loss.backward()
    e_logit, f_logit = fro_rel_err(out_e.logits, o32_e.logits), fro_rel_err(out_f.logits, o32_e.logits)
    assert f_logit <= max(1.5 * e_logit, 2e-2), f"bf16 logits vs fp32: fused={f_logit:.4f} eager={e_logit:.4f}"
    f_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in base.parameters() if p.requires_grad])
    e_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in ref.parameters() if p.requires_grad])
    r_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in r32.parameters() if p.requires_grad])
    fg, eg = fro_rel_err(f_vec, r_vec), fro_rel_err(e_vec, r_vec)
    assert fg <= max(1.5 * eg, 2e-2), f"8L bf16 concat grad vs fp32: fused={fg:.4f} eager={eg:.4f}"
    assert abs(out_f.loss.item() - out_e.loss.item()) / max(abs(out_e.loss.item()), 1e-6) < 1e-2

    # 3. Dropout=0.05 routes through fused LoRA + TP2 Hkv=1 (RoPE & NoPE) triggers 0 compiles
    base_d = _build_tiny_muse_lora(torch.bfloat16, 0.05)
    ids_d = torch.randint(0, 256, (2, 48), device=dev)
    out_d, routes_p05 = _run_counting_routes(lambda: base_d(input_ids=ids_d, labels=ids_d))
    assert routes_p05 == expected_routes, f"p=0.05 route counts {routes_p05} != {expected_routes}"
    out_d.loss.backward()
    hd = layers[0].self_attn.head_dim
    hq_tp = max(1, layers[0].self_attn.config.num_attention_heads // 2)
    q_tp = torch.randn(2, 16, hq_tp * hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_tp = torch.randn(2, 16, 1 * hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
    c_tp = torch.ones(2, 16, hd, device=dev, dtype=torch.bfloat16)
    s_tp = torch.zeros(2, 16, hd, device=dev, dtype=torch.bfloat16)
    for cos_arg, sin_arg in ((c_tp, s_tp), (None, None)):
        qo, ko = fused_muse_qk_norm_rope(q_tp, k_tp, cos_arg, sin_arg, hd, 1e-5, 3.87)
        (qo.sum() + ko.sum()).backward()

    after = _compile_counts()
    delta = {k: after[k] - after_bf16_warm[k] for k in after_bf16_warm if after[k] != after_bf16_warm[k]}
    assert not delta, f"post-warmup compiles: {delta}"
    _assert_zero_spills()


def _check_hidden_points() -> None:
    """Short, odd, and long off-grid shapes (seq 1, 17, 1000; batch 3) with left padding and truly packed position_ids
    (``use_cache=False``), verifying exact fused and eager route counts, per-row logits parity, and 0 compiles."""
    apply_muse_glimmer_patches()
    dev = torch.device("cuda")
    m32 = _build_tiny_muse_lora(torch.float32, 0.0, lora_b_scale=0.05)
    base = copy.deepcopy(m32).to(torch.bfloat16)
    layers = [m for m in base.modules() if isinstance(m, MuseGlimmerTextDecoderLayer)]
    expected_fused = {"multi": 2 * len(layers), "gated": 2 * len(layers), "sandwich": len(layers), "peft": 0}
    expected_eager = {"multi": 0, "gated": 0, "sandwich": 0, "peft": 7 * len(layers)}
    finalize_loaded_model(base)
    ref = copy.deepcopy(base)
    before = _compile_counts()

    batch = 3
    packed_splits = {1: (1,), 17: (5, 6, 6), 1000: (300, 200, 350, 150)}
    for seq in (1, 17, 1000):
        torch.manual_seed(300 + seq)
        ids = torch.randint(0, 256, (batch, seq), device=dev)
        cot = torch.randn(batch, seq, base.config.text_config.vocab_size, device=dev, dtype=torch.float32)

        # (a) Left-padded mask (rows have 0..k leading zeros for seq > 1)
        mask = torch.ones((batch, seq), dtype=torch.long, device=dev)
        if seq > 1:
            mask[0, : min(seq // 3, 5)] = 0
            mask[1, :1] = 0
        pos_pad = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        labels_pad = ids.masked_fill(mask == 0, -100) if seq > 1 else None

        # (b) Packed position_ids with mid-row document restarts (use_cache=False enables packed-mask detection)
        pos_row = torch.cat([torch.arange(n, device=dev) for n in packed_splits[seq]])
        pos_pack = pos_row.unsqueeze(0).expand(batch, -1).contiguous()
        labels_pack = ids if seq > 1 else None

        cases = (
            (
                "left_pad",
                {"attention_mask": mask, "position_ids": pos_pad, "labels": labels_pad, "use_cache": False},
                mask.bool(),
            ),
            (
                "packed",
                {"position_ids": pos_pack, "labels": labels_pack, "use_cache": False},
                torch.ones_like(mask, dtype=torch.bool),
            ),
        )
        for tag, kw, valid in cases:
            for mod in (m32, base, ref):
                mod.zero_grad(set_to_none=True)
            with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "0", "HALO_FUSED_LORA": "0"}):
                o32, r32_routes = _run_counting_routes(lambda kw=kw: m32(input_ids=ids, **kw))
                assert r32_routes == expected_eager, f"{tag} seq={seq} m32 routes {r32_routes} != {expected_eager}"
                (o32.loss if seq > 1 else (o32.logits * cot).sum()).backward()
                oe, ref_routes = _run_counting_routes(lambda kw=kw: ref(input_ids=ids, **kw))
                assert ref_routes == expected_eager, f"{tag} seq={seq} ref routes {ref_routes} != {expected_eager}"
                (oe.loss if seq > 1 else (oe.logits.float() * cot).sum()).backward()
            of, routes = _run_counting_routes(lambda kw=kw: base(input_ids=ids, **kw))
            assert routes == expected_fused, f"{tag} seq={seq}: routes {routes} != {expected_fused}"
            (of.loss if seq > 1 else (of.logits.float() * cot).sum()).backward()

            assert torch.isfinite(of.logits).all(), f"{tag} seq={seq}: non-finite logits"
            fl = max(fro_rel_err(of.logits[r][valid[r]], o32.logits[r][valid[r]]) for r in range(batch))
            el = max(fro_rel_err(oe.logits[r][valid[r]], o32.logits[r][valid[r]]) for r in range(batch))
            f_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in base.parameters() if p.requires_grad])
            e_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in ref.parameters() if p.requires_grad])
            r_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in m32.parameters() if p.requires_grad])
            assert torch.isfinite(f_vec).all(), f"{tag} seq={seq}: non-finite grads"
            fg, eg = fro_rel_err(f_vec, r_vec), fro_rel_err(e_vec, r_vec)
            print(f"hidden_point {tag} seq={seq}: fl={fl:.4e} el={el:.4e} fg={fg:.4e} eg={eg:.4e}", flush=True)
            assert 1.5 * eg < 1.0, f"{tag} seq={seq}: eager anchor too noisy (1.5*eg={1.5 * eg:.4f} >= 1.0)"
            assert fl <= max(1.5 * el, 2e-2), f"{tag} seq={seq} logits: fused={fl:.4f} eager={el:.4f}"
            if seq > 1:
                assert abs(of.loss.item() - oe.loss.item()) / max(abs(oe.loss.item()), 1e-6) < 1e-2
            assert fg <= max(1.5 * eg, 2e-2), f"{tag} seq={seq} grads: fused={fg:.4f} eager={eg:.4f}"

    # Optional p=0.05 (row-default dropout) leg at odd seq=17, batch=3, left-padded and packed
    base_d = _build_tiny_muse_lora(torch.bfloat16, 0.05)
    ids17 = torch.randint(0, 256, (batch, 17), device=dev)
    mask17 = torch.ones((batch, 17), dtype=torch.long, device=dev)
    mask17[0, :5] = 0
    mask17[1, :1] = 0
    pos17_pad = (mask17.cumsum(dim=-1) - 1).clamp_min(0)
    pos17_pack = (
        torch.cat([torch.arange(n, device=dev) for n in (5, 6, 6)]).unsqueeze(0).expand(batch, -1).contiguous()
    )
    for tag, kw in (
        (
            "p05_left_pad",
            {"attention_mask": mask17, "position_ids": pos17_pad, "labels": ids17.masked_fill(mask17 == 0, -100)},
        ),
        ("p05_packed", {"position_ids": pos17_pack, "labels": ids17}),
    ):
        base_d.zero_grad(set_to_none=True)
        od, routes_d = _run_counting_routes(lambda kw=kw: base_d(input_ids=ids17, use_cache=False, **kw))
        assert routes_d == expected_fused, f"{tag}: routes {routes_d} != {expected_fused}"
        assert torch.isfinite(od.logits).all() and torch.isfinite(od.loss), f"{tag}: non-finite forward"
        od.loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in base_d.parameters() if p.grad is not None), (
            f"{tag}: non-finite grads"
        )

    after = _compile_counts()
    delta = {k: after[k] - before[k] for k in before if after[k] != before[k]}
    assert not delta, f"hidden-point post-warmup compiles: {delta}"
    _assert_zero_spills()


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_and_lora", partial_state=False)
def run(_ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "centered_rmsnorm_sandwich_and_softcap_parity", _check_norms_sandwich_and_softcap)
    record_check(checks, "qk_norm_rope_and_nope_fp64_parity", _check_qk_norm_rope)
    record_check(checks, "fused_lora_multi_and_gated_parity", _check_fused_lora)
    record_check(checks, "tiny_muse_glimmer_lora_parity_rng_and_zero_compiles", _check_tiny_model_and_warmup)
    record_check(checks, "hidden_points_short_odd_padded_and_packed", _check_hidden_points)
    return {"checks": checks}


if __name__ == "__main__":
    run()
