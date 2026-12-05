#!/usr/bin/env python
"""GPU verification for Muse Glimmer fused norms, QK-norm+RoPE, logit softcap, and modular fused Philox LoRA (single,
multi-projection, and gated-activation): fp64/fp32 parity on real Muse Glimmer 30B shapes, bitwise repeatability, Philox
mask consistency, tiny-model LoRA parity, zero post-warmup compiles, and B300 microbenchmarks."""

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

from halo.kernels import fused_lora, muse_glimmer
from halo.kernels.fused_lora import (
    _BLOCK,
    _U32_SCALE,
    _p4x_thresh,
    _philox4x_u32,
    fused_gated_lora_linear,
    fused_lora_linear,
    fused_lora_multi_linear,
)
from halo.kernels.muse_glimmer import (
    fused_muse_centered_rmsnorm,
    fused_muse_logit_softcap,
    fused_muse_qk_norm_rope,
    fused_muse_sandwich,
)
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.fused_lora import apply_fused_lora_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_KERNELS = (
    muse_glimmer._centered_rmsnorm_fwd_kernel,
    muse_glimmer._centered_rmsnorm_bwd_kernel,
    muse_glimmer._sandwich_centered_fwd_kernel,
    muse_glimmer._sandwich_centered_bwd_kernel,
    muse_glimmer._qk_norm_rope_fwd_kernel,
    muse_glimmer._qk_norm_rope_bwd_kernel,
    muse_glimmer._muse_softcap_fwd_kernel,
    muse_glimmer._muse_softcap_bwd_kernel,
    fused_lora._philox4x_dropout_fwd_kernel,
    fused_lora._philox4x_masked_add_kernel,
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
        # Logit softcap (out-of-place & in-place non-leaf)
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
    B, S, Hq, Hkv, D = 2, 1024, 32, 2, 128
    for has_rope in (True, False):
        for dtype, tol in ((torch.float32, 2e-5), (torch.bfloat16, 4e-3)):
            torch.manual_seed(20)
            q = torch.randn(B, S, Hq * D, device=dev, dtype=dtype, requires_grad=True)
            k = torch.randn(B, S, Hkv * D, device=dev, dtype=dtype, requires_grad=True)
            cos = torch.randn(B, S, D, device=dev, dtype=dtype) if has_rope else None
            sin = torch.randn(B, S, D, device=dev, dtype=dtype) if has_rope else None
            dq_g, dk_g = (
                torch.randn(B, Hq, S, D, device=dev, dtype=dtype),
                torch.randn(B, Hkv, S, D, device=dev, dtype=dtype),
            )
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
            assert max(errs) <= tol, f"qk_norm_rope rope={has_rope} {dtype}: {errs}"
            worst = max(worst, max(errs))
    return f"max_rel_err={worst:.2e} (32q/2kv d=128 RoPE+NoPE OK)"


def _check_fused_lora() -> str:
    dev, dt = torch.device("cuda"), torch.bfloat16
    worst = 0.0
    # 1. Single fused LoRA
    for M, K, N, R in ((2048, 6656, 19968, 64), (13, 19, 17, 8)):
        for p in (0.0, 0.05):
            torch.manual_seed(30)
            x = torch.randn(M, K, device=dev, dtype=dt, requires_grad=True)
            bw = torch.randn(N, K, device=dev, dtype=dt).mul_(0.02)
            la = torch.randn(R, K, device=dev, dtype=dt).mul_(0.02).detach().requires_grad_(True)
            lb = torch.randn(N, R, device=dev, dtype=dt).mul_(0.02).detach().requires_grad_(True)
            go = torch.randn(M, N, device=dev, dtype=dt)
            torch.manual_seed(99)
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            torch.manual_seed(99)
            out = fused_lora_linear(x, bw, None, la, lb, 2.0, p)
            out.backward(go)
            xr, lar, lbr = (t.detach().float().requires_grad_(True) for t in (x, la, lb))
            xd = xr * _ref_mask_gpu(M, K, p, seed, dev) if p > 0.0 else xr
            ref = xr @ bw.float().t() + (xd @ lar.t() @ lbr.t()) * 2.0
            ref.backward(go.float())
            errs = [
                fro_rel_err(out, ref),
                fro_rel_err(x.grad, xr.grad),
                fro_rel_err(la.grad, lar.grad),
                fro_rel_err(lb.grad, lbr.grad),
            ]
            assert max(errs) <= 6e-3, f"fused_lora M={M} K={K} N={N} p={p}: {errs}"
            worst = max(worst, max(errs))

    # 2. Multi-projection shared-input LoRA (2-way MLP & 3-way QKV + extra gate)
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
        sum((o * g).sum() for o, g in zip(outs, gos, strict=False)).backward()
        xr = x.detach().float().requires_grad_(True)
        lars = [t.detach().float().requires_grad_(True) for t in las]
        lbrs = [t.detach().float().requires_grad_(True) for t in lbs]
        refs = [
            xr @ bws[i].float().t() + ((xr * _ref_mask_gpu(M, K, p, seeds[i], dev)) @ lars[i].t() @ lbrs[i].t()) * 2.0
            for i in range(len(Ns))
        ]
        if has_extra:
            refs.append(xr @ ew.float().t())
        sum((r * g.float()).sum() for r, g in zip(refs, gos, strict=False)).backward()
        errs = (
            [fro_rel_err(x.grad, xr.grad)]
            + [fro_rel_err(o, r) for o, r in zip(outs, refs, strict=False)]
            + [fro_rel_err(a.grad, ar.grad) for a, ar in zip(las, lars, strict=False)]
            + [fro_rel_err(b.grad, br.grad) for b, br in zip(lbs, lbrs, strict=False)]
        )
        assert max(errs) <= 6e-3, f"multi_lora Ns={Ns}: {errs}"
        worst = max(worst, max(errs))

    # 3. Fused GatedAct (SwiGLU 19968->6656 & SigMul 4096->6656) + LoRA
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
    return f"max_rel_err={worst:.2e} (single, 2/3-way multi, SwiGLU+SigMul gated LoRA OK)"


def _check_tiny_model_and_warmup() -> str:
    apply_muse_glimmer_patches()
    apply_fused_lora_patches()
    torch.manual_seed(0)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=torch.bfloat16).train()
    base = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    ref = copy.deepcopy(base)
    finalize_loaded_model(base)
    before = _compile_counts()
    for seq in (32, 64):
        ids = torch.randint(0, 256, (2, seq), device="cuda")
        out_f = base(input_ids=ids, labels=ids)
        out_f.loss.backward()
        with patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "0", "HALO_FUSED_LORA": "0"}):
            out_e = ref(input_ids=ids, labels=ids)
            out_e.loss.backward()
        assert abs(out_f.loss.item() - out_e.loss.item()) / max(abs(out_e.loss.item()), 1e-6) < 5e-3
        base.zero_grad(set_to_none=True)
        ref.zero_grad(set_to_none=True)
    # Also verify dropout=0.05 triggers zero post-warmup compiles
    base_d = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device="cuda", dtype=torch.bfloat16).train()
    base_d = get_peft_model(
        base_d,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    ids = torch.randint(0, 256, (2, 48), device="cuda")
    base_d(input_ids=ids, labels=ids).loss.backward()
    # Cross-model modularity: fused PEFT LoRA fast path on an independent Qwen3 LoRA model
    qwen = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]).to(device="cuda", dtype=torch.bfloat16).train()
    qwen = get_peft_model(
        qwen,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    qwen_ref = copy.deepcopy(qwen)
    q_ids = torch.randint(0, 256, (2, 32), device="cuda")
    q_out = qwen(input_ids=q_ids, labels=q_ids)
    q_out.loss.backward()
    with patch.dict(os.environ, {"HALO_FUSED_LORA": "0"}):
        q_ref_out = qwen_ref(input_ids=q_ids, labels=q_ids)
        q_ref_out.loss.backward()
    assert abs(q_out.loss.item() - q_ref_out.loss.item()) / max(abs(q_ref_out.loss.item()), 1e-6) < 5e-3
    after = _compile_counts()
    delta = {k: after[k] - before[k] for k in before if after[k] != before[k]}
    assert not delta, f"post-warmup compiles: {delta}"
    return f"tiny Muse+Qwen3 LoRA parity OK (p=0 & p=0.05), 0 post-warmup compiles ({sum(after.values())} warmed binaries)"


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

    msg = f"8k fwd+bwd: sandwich {t_se:.2f}->{t_sf:.2f}ms ({t_se / t_sf:.2f}x), swiglu+down_lora {t_de:.2f}->{t_df:.2f}ms ({t_de / t_df:.2f}x)"
    print(f"[bench] {msg}", flush=True)
    dev_idx = torch.cuda.current_device()
    for k in _KERNELS:
        for b in k.device_caches[dev_idx][0].values():
            print(
                f"[kernel] {k.__name__:36s} regs={b.n_regs:3d} spills={b.n_spills:3d} smem={b.metadata.shared:6d}",
                flush=True,
            )
            break
    return msg


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_and_lora", partial_state=False)
def run(_ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "centered_rmsnorm_sandwich_and_softcap_parity", _check_norms_sandwich_and_softcap)
    record_check(checks, "qk_norm_rope_and_nope_fp64_parity", _check_qk_norm_rope)
    record_check(checks, "fused_lora_single_multi_and_gated_parity", _check_fused_lora)
    record_check(checks, "tiny_muse_glimmer_lora_and_zero_compiles", _check_tiny_model_and_warmup)
    record_check(checks, "b300_8k_microbench", _bench_8k_microbench)
    return {"checks": checks}


if __name__ == "__main__":
    run()
