#!/usr/bin/env python
"""GPU verification for Muse Glimmer fused norms, QK-norm+RoPE (incl. TP2 Hkv=1), logit softcap, and scoped fused
Philox4x LoRA (multi-projection and gated-activation): fp64/fp32 parity on real 30B shapes, bitwise repeatability,
Philox mask consistency, non-trivial tiny-model logits+per-param-grad parity (fp32 Muse & bf16 Muse+LoRA), RNG-isolated
warm-ups, zero post-warmup compiles, zero spills across all cached binaries, and B300 microbenchmarks."""

from __future__ import annotations

import copy
import os
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
)

from halo.kernels import fused_lora, muse_glimmer
from halo.kernels.fused_lora import (
    _BLOCK,
    _U32_SCALE,
    _p4x_thresh,
    _philox4x_u32,
    fused_gated_lora_linear,
    fused_lora_multi_linear,
)
from halo.kernels.muse_glimmer import (
    fused_muse_centered_rmsnorm,
    fused_muse_logit_softcap,
    fused_muse_qk_norm_rope,
    fused_muse_sandwich,
)
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families import muse_glimmer as muse_glimmer_family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, extract_fused_lora_args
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


@triton.jit
def _philox_mask_ref(out_ptr, n_elems, p_thresh_f32, inv_keep, seed, BLOCK: tl.constexpr):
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


def _ref_mask_gpu(M: int, K: int, p: float, seed: int, dev: torch.device) -> torch.Tensor:
    n = M * K
    m = torch.empty(n, device=dev, dtype=torch.float32)
    _philox_mask_ref[(triton.cdiv(n, 4 * _BLOCK),)](
        m, n, float(p * _U32_SCALE), float(1.0 / (1.0 - p)), seed, BLOCK=_BLOCK
    )
    if n >= 10000:
        drop_rate = float((m == 0).float().mean().item())
        assert abs(drop_rate - p) < 0.005, f"drop_rate={drop_rate}"
    return m.view(M, K)


def _compile_counts() -> dict[str, int]:
    dev = torch.cuda.current_device()
    return {k.__name__: len(k.device_caches[dev][0]) for k in _KERNELS}


def _clear_kernel_caches() -> None:
    dev = torch.cuda.current_device()
    for k in _KERNELS:
        k.device_caches[dev][0].clear()


def _assert_zero_spills(*, verbose: bool = False) -> int:
    dev_idx = torch.cuda.current_device()
    total_bins = 0
    for k in _KERNELS:
        for b in k.device_caches[dev_idx][0].values():
            total_bins += 1
            if verbose:
                print(
                    f"[kernel] {k.__name__:36s} regs={b.n_regs:3d} spills={b.n_spills:3d} smem={b.metadata.shared:6d}",
                    flush=True,
                )
            assert b.n_spills == 0, f"spills={b.n_spills} in {k.__name__}"
    return total_bins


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


def _check_norms_sandwich_and_softcap() -> str:
    dev = torch.device("cuda")
    worst = 0.0
    for dtype, tol in ((torch.float32, 2e-5), (torch.bfloat16, 4e-3)):
        for train_w in (False, True):
            torch.manual_seed(10)
            x = torch.randn(2048, 6656, device=dev, dtype=dtype, requires_grad=True)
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
            worst = max(worst, max(errs))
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
    return f"max_rel_err={worst:.2e} (6656 sandwich/norm + softcap bf16/fp32, bitwise OK)"


def _check_qk_norm_rope() -> str:
    dev = torch.device("cuda")
    worst = 0.0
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
                worst = max(worst, max(errs))
    return f"max_rel_err={worst:.2e} (32q/2kv & TP2 16q/1kv d=128 RoPE+NoPE OK)"


def _check_fused_lora() -> str:
    dev, dt = torch.device("cuda"), torch.bfloat16
    worst = 0.0
    # 1. Multi-projection shared-input LoRA (2-way MLP & 3-way QKV + extra gate)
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
        outs[0].add_(0.0)  # downstream in-place op must work on detached views
        sum((o * g).sum() for o, g in zip(outs, gos, strict=True)).backward()
        xr = x.detach().float().requires_grad_(True)
        lars = [t.detach().float().requires_grad_(True) for t in las]
        lbrs = [t.detach().float().requires_grad_(True) for t in lbs]
        refs = [
            xr @ bws[i].float().t() + ((xr * _ref_mask_gpu(M, K, p, seeds[i], dev)) @ lars[i].t() @ lbrs[i].t()) * 2.0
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
        worst = max(worst, max(errs))

    # 2. Fused GatedAct (SwiGLU 19968->6656 & SigMul 4096->6656) + LoRA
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
            act_d = act * _ref_mask_gpu(M, K, p, seed, dev) if p > 0.0 else act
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
            worst = max(worst, max(errs))
    return f"max_rel_err={worst:.2e} (2/3-way multi & SwiGLU/SigMul gated LoRA + detached-view inplace OK)"


def _build_tiny_muse_lora(dtype: torch.dtype, lora_dropout: float) -> torch.nn.Module:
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
                    p.copy_(torch.randn_like(p) * 0.3)
        for mod in model.modules():
            if isinstance(mod, MuseGlimmerTextCenteredRMSNorm):
                mod.weight.copy_(torch.randn_like(mod.weight) * 0.3)
    return model


def _check_tiny_model_and_warmup() -> str:
    apply_muse_glimmer_patches()
    dev = torch.device("cuda")

    # Spill-check all large-shape binaries from checks 1-3 before clearing caches to prove warm-up compiles all 12.
    _assert_zero_spills()
    _clear_kernel_caches()
    assert all(v == 0 for v in _compile_counts().values())

    # 1. Non-trivial fp32 Muse-kernels leg (logits + every trainable param grad within 2e-4)
    # Warming an fp32 model must compile ALL 12 kernels (incl. bf16 LoRA & softcap) without perturbing RNG.
    m32 = _build_tiny_muse_lora(torch.float32, 0.0)
    r32 = copy.deepcopy(m32)
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone()
    finalize_loaded_model(m32)
    assert torch.equal(torch.get_rng_state(), cpu_rng), "fp32 warm-up perturbed CPU RNG"
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng), "fp32 warm-up perturbed CUDA RNG"
    after_fp32_warm = _compile_counts()
    missing = [k for k, v in after_fp32_warm.items() if v == 0]
    assert not missing, f"fp32 finalize_loaded_model did not warm all 12 kernels: missing={missing}"

    ids32 = torch.randint(0, 256, (2, 32), device=dev)
    o32_f = m32(input_ids=ids32, labels=ids32)
    o32_f.loss.backward()
    with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "0", "HALO_FUSED_LORA": "0"}):
        o32_e = r32(input_ids=ids32, labels=ids32)
        o32_e.loss.backward()
    max_fp32_logit = fro_rel_err(o32_f.logits, o32_e.logits)
    max_fp32_grad = 0.0
    for (n, pf), (_, pe) in zip(m32.named_parameters(), r32.named_parameters(), strict=True):
        if pf.requires_grad:
            err = fro_rel_err(pf.grad, pe.grad)
            assert err <= 2e-4, f"fp32 grad mismatch on {n}: {err}"
            max_fp32_grad = max(max_fp32_grad, err)
    assert max_fp32_logit <= 2e-4, f"fp32 logits mismatch: {max_fp32_logit}"

    # 2. Full bf16 Muse + fused LoRA leg: verify all 7 adapted projections are eligible AND actually routed
    base = copy.deepcopy(m32).to(torch.bfloat16)
    base.zero_grad(set_to_none=True)
    ref = copy.deepcopy(base)
    layers = [m for m in base.modules() if isinstance(m, MuseGlimmerTextDecoderLayer)]
    assert layers
    dummy = torch.empty((2, 4, layers[0].hidden_size), device=dev, dtype=torch.bfloat16)
    for layer in layers:
        for proj in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            assert extract_fused_lora_args(proj, dummy) is not None
        assert extract_fused_lora_args(layer.self_attn.gate_proj, dummy) is None

    # 2a. Single decoder layer bf16 fused LoRA vs eager bf16 anchored to fp32 (still under fp32 warm-up: 0 compiles)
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
    layer_out_err = fro_rel_err(ybf, y32)
    assert layer_out_err <= 1.5e-2, f"1-layer bf16+LoRA out err: {layer_out_err}"
    layer_grad_err = 0.0
    for (n, pf), (_, pe), (_, p32) in zip(
        lbf.named_parameters(), lbf_e.named_parameters(), l32.named_parameters(), strict=True
    ):
        if pf.requires_grad:
            fe, ee = fro_rel_err(pf.grad, p32.grad), fro_rel_err(pe.grad, p32.grad)
            assert fe <= max(1.5 * ee, 1.5e-2), f"1-layer bf16+LoRA grad on {n}: fused={fe:.4f} eager={ee:.4f}"
            layer_grad_err = max(layer_grad_err, fe)
    assert _compile_counts() == after_fp32_warm, f"fp32 warm-up missed bf16 kernels: {_compile_counts()}"

    # Clear caches again and prove bf16 finalize_loaded_model alone warms all 12 kernels (incl. warm_fused_lora_kernels)
    _assert_zero_spills()
    _clear_kernel_caches()
    assert all(v == 0 for v in _compile_counts().values())
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone()
    finalize_loaded_model(base)
    assert torch.equal(torch.get_rng_state(), cpu_rng), "bf16 warm-up perturbed CPU RNG"
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng), "bf16 warm-up perturbed CUDA RNG"
    after_bf16_warm = _compile_counts()
    missing_bf16 = [k for k, v in after_bf16_warm.items() if v == 0]
    assert not missing_bf16, f"bf16 finalize_loaded_model did not warm all 12 kernels: missing={missing_bf16}"

    # 2b. Full 8-layer bf16 fused vs eager anchored to fp32 (concat grad vector de-flakes per-param bf16 noise)
    expected_routes = {"multi": 2 * len(layers), "gated": 2 * len(layers), "sandwich": len(layers), "peft": 0}
    max_bf16_logit = bf16_concat_grad = 0.0
    for seq in (32, 64):
        ids = ids32 if seq == 32 else torch.randint(0, 256, (2, seq), device=dev)
        out_f, routes_p0 = _run_counting_routes(lambda ids=ids: base(input_ids=ids, labels=ids))
        assert routes_p0 == expected_routes, f"p=0 route counts {routes_p0} != {expected_routes}"
        out_f.loss.backward()
        with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "0", "HALO_FUSED_LORA": "0"}):
            out_e = ref(input_ids=ids, labels=ids)
            out_e.loss.backward()
        if seq == 32:
            e_logit = fro_rel_err(out_e.logits, o32_e.logits)
            f_logit = fro_rel_err(out_f.logits, o32_e.logits)
            max_bf16_logit = f_logit
            assert f_logit <= max(1.5 * e_logit, 2e-2), f"bf16 logits vs fp32: fused={f_logit:.4f} eager={e_logit:.4f}"
            f_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in base.parameters() if p.requires_grad])
            e_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in ref.parameters() if p.requires_grad])
            r_vec = torch.cat([p.grad.detach().float().reshape(-1) for p in r32.parameters() if p.requires_grad])
            fg, eg = fro_rel_err(f_vec, r_vec), fro_rel_err(e_vec, r_vec)
            assert fg <= max(1.5 * eg, 2e-2), f"8L bf16 concat grad vs fp32: fused={fg:.4f} eager={eg:.4f}"
            bf16_concat_grad = fg
        assert abs(out_f.loss.item() - out_e.loss.item()) / max(abs(out_e.loss.item()), 1e-6) < 1e-2
        base.zero_grad(set_to_none=True)
        ref.zero_grad(set_to_none=True)

    # 3. Dropout=0.05 (bf16 adapters) routes through fused LoRA + TP2 Hkv=1 (RoPE & NoPE) triggers 0 compiles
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
    return (
        f"fp32 logit/grad={max_fp32_logit:.1e}/{max_fp32_grad:.1e}, "
        f"1L bf16+LoRA out/grad={layer_out_err:.2e}/{layer_grad_err:.2e}, "
        f"8L bf16 vs fp32={max_bf16_logit:.2e}/{bf16_concat_grad:.2e}, "
        f"routes={expected_routes}, RNG bitwise OK, 0 post-warmup compiles ({sum(after.values())} bf16 binaries)"
    )


def _bench_8k_microbench() -> str:
    dev, dt = torch.device("cuda"), torch.bfloat16

    def _ms(fn, iters=10):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    x = torch.randn(8192, 6656, device=dev, dtype=dt, requires_grad=True)
    r = torch.randn(8192, 6656, device=dev, dtype=dt, requires_grad=True)
    wp, wpre = torch.zeros(6656, device=dev, dtype=dt), torch.zeros(6656, device=dev, dtype=dt)
    g1, g2 = torch.randn_like(x), torch.randn_like(x)
    t_sf = _ms(
        lambda: (lambda r2, h: (r2 * g1 + h * g2).sum().backward())(*fused_muse_sandwich(r, x, wp, wpre, 1e-8, 1e-5))
    )
    t_se = _ms(
        lambda: (
            lambda r2: (
                r2 * g1
                + (
                    r2.float() * torch.rsqrt(r2.float().pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + wpre.float())
                ).to(dt)
                * g2
            )
            .sum()
            .backward()
        )(r + (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-8) * (1.0 + wp.float())).to(dt))
    )

    mg = torch.randn(8192, 19968, device=dev, dtype=dt, requires_grad=True)
    mu = torch.randn(8192, 19968, device=dev, dtype=dt, requires_grad=True)
    bwd = torch.randn(6656, 19968, device=dev, dtype=dt)
    lad = torch.randn(64, 19968, device=dev, dtype=dt, requires_grad=True)
    lbd = torch.randn(6656, 64, device=dev, dtype=dt, requires_grad=True)
    god = torch.randn(8192, 6656, device=dev, dtype=dt)
    t_df = _ms(lambda: fused_gated_lora_linear(mg, mu, bwd, None, lad, lbd, 2.0, 0.05, is_swiglu=True).backward(god))
    t_de = _ms(
        lambda: (
            lambda act: (
                F.linear(act, bwd) + F.linear(F.linear(F.dropout(act, p=0.05, training=True), lad), lbd) * 2.0
            ).backward(god)
        )(F.silu(mg) * mu)
    )

    total_bins = _assert_zero_spills(verbose=True)
    msg = (
        f"8k fwd+bwd: sandwich {t_se:.2f}->{t_sf:.2f}ms ({t_se / t_sf:.2f}x), "
        f"swiglu+down_lora {t_de:.2f}->{t_df:.2f}ms ({t_de / t_df:.2f}x), 0 spills across all {total_bins} binaries"
    )
    print(f"[bench] {msg}", flush=True)
    return msg


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_and_lora", partial_state=False)
def run(_ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "centered_rmsnorm_sandwich_and_softcap_parity", _check_norms_sandwich_and_softcap)
    record_check(checks, "qk_norm_rope_and_nope_fp64_parity", _check_qk_norm_rope)
    record_check(checks, "fused_lora_multi_and_gated_parity", _check_fused_lora)
    record_check(checks, "tiny_muse_glimmer_lora_parity_rng_and_zero_compiles", _check_tiny_model_and_warmup)
    record_check(checks, "b300_8k_microbench_and_zero_spills", _bench_8k_microbench)
    return {"checks": checks}


if __name__ == "__main__":
    run()
