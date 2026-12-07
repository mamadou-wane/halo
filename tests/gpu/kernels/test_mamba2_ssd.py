#!/usr/bin/env python
"""GPU verification for Nemotron-H fused Mamba-2 SSD chunk scan and strided grouped gated RMSNorm: exact fp64
recurrence parity (incl. extreme decay scale), Lightning & Super-VL bf16 parity + determinism, cold-cache warm-up
proof (bf16 & fp32_non_ep_params), exact routing counters, RNG isolation, and zero spills across all 14 kernels."""

from __future__ import annotations

import copy
import os
from unittest.mock import patch

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers.models.nemotron_h import modeling_nemotron_h as nm

from halo.kernels import mamba2_ssd
from halo.kernels.mamba2_ssd import fused_grouped_gated_rmsnorm, fused_mamba2_chunk_scan
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_NEMOTRON_H_NO_LATENT_FAMILY, tiny_family_model

_KERNELS = mamba2_ssd._ALL_TRITON_KERNELS


def _compile_counts() -> dict[str, int]:
    dev = torch.cuda.current_device()
    return {k.__name__: len(k.device_caches[dev][0]) for k in _KERNELS}


def _assert_zero_spills() -> None:
    dev = torch.cuda.current_device()
    for k in _KERNELS:
        for b in k.device_caches[dev][0].values():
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
    assert not missing, f"finalize_loaded_model missed kernels: {missing}"
    return counts


def _ref_fp64_recurrence(x, dt, A, B, C, D, dt_bias, seq_idx=None, *, quantize_dt_dtype: torch.dtype | None = None):
    Bs, S, H, P = x.shape
    R = H // B.shape[2]
    x64, dt64, A64 = x.double(), dt.double(), A.double()
    B64, C64 = B.double().repeat_interleave(R, 2), C.double().repeat_interleave(R, 2)
    if quantize_dt_dtype is not None:
        # Match Base's bf16/fp16 quantized dt_eff in forward while keeping exact fp64 softplus backward at dt_pre_q.
        dt_pre_q = (dt.detach().to(quantize_dt_dtype) + dt_bias.detach().to(quantize_dt_dtype)).to(quantize_dt_dtype)
        dt_eff_q = torch.clamp(F.softplus(dt_pre_q), min=0.0)
        dt_pre64 = dt64 + dt_bias.double()[None, None, :]
        dt_sp_st = F.softplus(dt_pre_q.double() + (dt_pre64 - dt_pre64.detach()))
        dt64 = dt_eff_q.double() + (dt_sp_st - dt_sp_st.detach())
    else:
        dt64 = torch.clamp(F.softplus(dt64 + dt_bias.double()[None, None, :]), min=0.0)
    h = torch.zeros((Bs, H, P, B.shape[3]), device=x.device, dtype=torch.float64)
    ys = []
    for t in range(S):
        if seq_idx is not None and t > 0:
            h = h * (1.0 - (seq_idx[:, t] != seq_idx[:, t - 1]).double()[:, None, None, None])
        h = (
            torch.exp(dt64[:, t, :, None, None] * A64[None, :, None, None]) * h
            + (dt64[:, t, :, None, None] * x64[:, t, :, :, None]) * B64[:, t, :, None, :]
        )
        ys.append((h * C64[:, t, :, None, :]).sum(-1) + D.double()[None, :, None] * x64[:, t])
    return torch.stack(ys, 1)


def _check_mamba2_ssd_fp64_and_bf16_parity() -> None:
    dev = torch.device("cuda")
    # 1. Extreme-scale exact FP64 recurrence parity (where upstream fp32 A_cumsum cancels by >1%)
    for seq_lens in (None, (70, 58, 90, 38)):
        torch.manual_seed(11)
        x = torch.randn(1, 256, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
        dt = (torch.randn(1, 256, 8, device=dev) * 12.0 + 10.0).detach().requires_grad_(True)
        A = (-torch.linspace(10.0, 80.0, 8, device=dev)).detach().requires_grad_(True)
        B_t = torch.randn(1, 256, 2, 128, device=dev, dtype=torch.float32, requires_grad=True)
        C_t = torch.randn(1, 256, 2, 128, device=dev, dtype=torch.float32, requires_grad=True)
        D = torch.randn(8, device=dev, dtype=torch.float32, requires_grad=True)
        db = (torch.randn(8, device=dev) + 5.0).detach().requires_grad_(True)
        sq = (
            torch.cat([torch.full((L,), i, device=dev, dtype=torch.int32) for i, L in enumerate(seq_lens)]).unsqueeze(
                0
            )
            if seq_lens
            else None
        )
        xr, dtr, Ar, Br, Cr, Dr, dbr = (t.detach().double().requires_grad_(True) for t in (x, dt, A, B_t, C_t, D, db))
        yr = _ref_fp64_recurrence(xr, dtr, Ar, Br, Cr, Dr, dbr, sq)
        go = torch.randn_like(yr, dtype=torch.float32)
        (yr * go.double()).sum().backward()
        yf = fused_mamba2_chunk_scan(x, dt, A, B_t, C_t, 128, D=D, dt_bias=db, dt_softplus=True, seq_idx=sq)
        (yf * go).sum().backward()
        errs = [
            fro_rel_err(yf, yr),
            *(
                fro_rel_err(t.grad, tr.grad)
                for t, tr in ((x, xr), (dt, dtr), (A, Ar), (B_t, Br), (C_t, Cr), (D, Dr), (db, dbr))
            ),
        ]
        assert max(errs) <= 1e-5, f"fp64 extreme seq={seq_lens}: {errs}"

    # 1b. Release-dims bf16 fused vs exact fp64 recurrence on the same bf16 inputs (incl. 1-token docs & fp32 dt_bias),
    #     plus non-monotonic seq_idx split-on-change and large-|x| fp16 non-overflow check.
    seq_1tok = torch.cat(
        [torch.full((L,), i, device=dev, dtype=torch.int32) for i, L in enumerate((1, 130, 1, 127, 1, 250, 1, 1))]
    ).unsqueeze(0)
    # Reuse doc ID 0 after doc 1 to verify canonical split-on-change matches fp64 recurrence.
    seq_nonmono = torch.cat(
        [
            torch.full((1,), 0, device=dev, dtype=torch.int32),
            torch.full((130,), 1, device=dev, dtype=torch.int32),
            torch.full((1,), 0, device=dev, dtype=torch.int32),
            torch.full((127,), 2, device=dev, dtype=torch.int32),
            torch.full((1,), 0, device=dev, dtype=torch.int32),
            torch.full((250,), 1, device=dev, dtype=torch.int32),
            torch.full((1,), 3, device=dev, dtype=torch.int32),
            torch.full((1,), 0, device=dev, dtype=torch.int32),
        ]
    ).unsqueeze(0)
    torch.manual_seed(42)
    xb = torch.randn(1, 512, 128, 64, device=dev, dtype=torch.bfloat16)
    dtb = (torch.randn(1, 512, 128, device=dev, dtype=torch.bfloat16) - 2.0).detach()
    Ab = (-torch.arange(1, 129, device=dev, dtype=torch.float32) * 0.1).detach()
    Bb = torch.randn(1, 512, 8, 128, device=dev, dtype=torch.bfloat16)
    Cb = torch.randn(1, 512, 8, 128, device=dev, dtype=torch.bfloat16)
    Db = torch.ones(128, device=dev, dtype=torch.bfloat16)
    dbb = torch.randn(128, device=dev, dtype=torch.float32)  # fp32_non_ep_params dt_bias rounding check
    gob = torch.randn(1, 512, 128, 64, device=dev, dtype=torch.float32)
    xr, dtr, Ar, Br, Cr, Dr, dbr = (t.detach().double().requires_grad_(True) for t in (xb, dtb, Ab, Bb, Cb, Db, dbb))
    yr = _ref_fp64_recurrence(xr, dtr, Ar, Br, Cr, Dr, dbr, seq_1tok, quantize_dt_dtype=dtb.dtype)
    (yr * gob.double()).sum().backward()
    for tag, sq in (("1tok_monotonic", seq_1tok), ("1tok_nonmonotonic", seq_nonmono)):
        tf = [t.detach().clone().requires_grad_(True) for t in (xb, dtb, Ab, Bb, Cb, Db, dbb)]
        yf = fused_mamba2_chunk_scan(
            tf[0], tf[1], tf[2], tf[3], tf[4], 128, D=tf[5], dt_bias=tf[6], dt_softplus=True, seq_idx=sq
        )
        yf.backward(gob)
        fp64_errs = {
            "out": fro_rel_err(yf, yr),
            **{
                n: fro_rel_err(a.grad, r.grad)
                for n, a, r in zip(
                    ("x", "dt", "A", "B", "C", "D", "bias"), tf, (xr, dtr, Ar, Br, Cr, Dr, dbr), strict=True
                )
            },
        }
        print(
            f"mamba2_fp64_base_dt {tag}: " + " ".join(f"{k}={v:.4e}" for k, v in fp64_errs.items()),
            flush=True,
        )
        assert fp64_errs["out"] <= 3.5e-3, f"bf16 vs fp64 {tag}: {fp64_errs}"
        assert fp64_errs["A"] <= 4e-3 and fp64_errs["bias"] <= 4e-3, f"bf16 vs fp64 {tag}: {fp64_errs}"
        assert max(fp64_errs[k] for k in ("x", "dt", "B", "C", "D")) <= 6e-3, f"bf16 vs fp64 {tag}: {fp64_errs}"
        # Verify bf16 direct output path (used by _document_chunk_scan) matches fp64 and is bitwise deterministic.
        tbf = [t.detach().clone().requires_grad_(True) for t in (xb, dtb, Ab, Bb, Cb, Db, dbb)]
        ybf = fused_mamba2_chunk_scan(
            tbf[0],
            tbf[1],
            tbf[2],
            tbf[3],
            tbf[4],
            128,
            D=tbf[5],
            dt_bias=tbf[6],
            dt_softplus=True,
            seq_idx=sq,
            out_dtype=torch.bfloat16,
        )
        assert ybf.dtype == torch.bfloat16
        ybf.backward(gob.to(torch.bfloat16))
        bf_errs = {
            "out": fro_rel_err(ybf, yr),
            **{
                n: fro_rel_err(a.grad, r.grad)
                for n, a, r in zip(
                    ("x", "dt", "A", "B", "C", "D", "bias"), tbf, (xr, dtr, Ar, Br, Cr, Dr, dbr), strict=True
                )
            },
        }
        print(
            f"mamba2_fp64_bf16_out {tag}: " + " ".join(f"{k}={v:.4e}" for k, v in bf_errs.items()),
            flush=True,
        )
        assert bf_errs["out"] <= 4.5e-3, f"bf16_out vs fp64 {tag}: {bf_errs}"
        assert max(bf_errs[k] for k in ("x", "dt", "A", "B", "C", "D", "bias")) <= 7e-3, (
            f"bf16_out vs fp64 {tag}: {bf_errs}"
        )

    # 1c. Large-|x| fp16 inputs stay finite (fp32 states never cast to fp16).
    torch.manual_seed(99)
    xf16 = (torch.randn(1, 512, 32, 64, device=dev, dtype=torch.float16) * 20.0).detach().requires_grad_(True)
    dtf16 = (torch.randn(1, 512, 32, device=dev, dtype=torch.float16) + 2.0).detach().requires_grad_(True)
    Af16 = (-torch.ones(32, device=dev, dtype=torch.float32) * 0.05).detach().requires_grad_(True)
    Bf16 = (torch.randn(1, 512, 4, 128, device=dev, dtype=torch.float16) * 5.0).detach().requires_grad_(True)
    Cf16 = (torch.randn(1, 512, 4, 128, device=dev, dtype=torch.float16) * 5.0).detach().requires_grad_(True)
    Df16 = torch.ones(32, device=dev, dtype=torch.float16, requires_grad=True)
    dbf16 = torch.zeros(32, device=dev, dtype=torch.float16, requires_grad=True)
    yf16 = fused_mamba2_chunk_scan(xf16, dtf16, Af16, Bf16, Cf16, 128, D=Df16, dt_bias=dbf16, dt_softplus=True)
    assert torch.isfinite(yf16).all(), f"fp16 overflow: {(~torch.isfinite(yf16)).sum().item()} non-finite outputs"
    yf16.mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in (xf16, dtf16, Af16, Bf16, Cf16, Df16, dbf16))

    # 2. Release-shape Lightning (H=64) & Super-VL (H=128) bf16 parity (unpacked & skewed, strided views, bitwise)
    skewed = torch.cat(
        [torch.full((L,), i, device=dev, dtype=torch.int32) for i, L in enumerate((2048, 1024, 512, 256, 128, 64, 64))]
    ).unsqueeze(0)
    for H in (64, 128):
        B, S, P, G, N, Q = 1, 4096, 64, 8, 128, 128
        g_gen = torch.Generator(device=dev).manual_seed(42 + H)
        conv_dim = H * P + 2 * G * N
        xbc = torch.randn(B, S, conv_dim, device=dev, dtype=torch.bfloat16, generator=g_gen)
        proj = torch.randn(B, S, H * P + conv_dim + H, device=dev, dtype=torch.bfloat16, generator=g_gen)
        x0, B0, C0 = xbc.split([H * P, G * N, G * N], dim=-1)
        x0, B0, C0 = x0.view(B, S, H, P), B0.view(B, S, G, N), C0.view(B, S, G, N)
        dt0 = (proj.split([H * P, conv_dim, H], dim=-1)[2] - 2.0).detach()
        A0 = -torch.arange(1, H + 1, device=dev, dtype=torch.float32) * 0.1
        D0 = torch.ones(H, device=dev, dtype=torch.bfloat16)
        db0 = torch.randn(H, device=dev, dtype=torch.float32, generator=g_gen)
        go = torch.randn(B, S, H, P, device=dev, dtype=torch.float32, generator=g_gen)
        for sq in (None, skewed):
            with patch.dict(os.environ, {"HALO_NEMOTRON_MAMBA_KERNELS": "0"}):
                te = [t.detach().clone().requires_grad_(True) for t in (x0, dt0, A0, B0, C0, D0, db0)]
                ye = nemotron_h._document_chunk_scan(
                    te[0],
                    te[1],
                    te[2],
                    te[3],
                    te[4],
                    Q,
                    te[5],
                    te[6],
                    None,
                    True,
                    (0.0, float("inf")),
                    False,
                    seq_idx=sq,
                )
                ye.backward(go)
            tf1 = [t.detach().clone().requires_grad_(True) for t in (x0, dt0, A0, B0, C0, D0, db0)]
            yf1 = fused_mamba2_chunk_scan(
                tf1[0], tf1[1], tf1[2], tf1[3], tf1[4], Q, D=tf1[5], dt_bias=tf1[6], dt_softplus=True, seq_idx=sq
            )
            yf1.backward(go)
            o_err = fro_rel_err(yf1, ye)
            names = ("x", "dt", "A", "B", "C", "D", "bias")
            g_errs = {n: fro_rel_err(a.grad, b.grad) for n, a, b in zip(names, tf1, te, strict=True)}
            print(
                f"mamba2_4k_vs_base H={H} packed={sq is not None}: out={o_err:.4e} "
                + " ".join(f"{k}={v:.4e}" for k, v in g_errs.items()),
                flush=True,
            )
            assert o_err <= 3.5e-3, f"H={H} sq={sq is not None} out={o_err:.2e}"
            for n, err in g_errs.items():
                tol = 4e-3 if n == "A" else (5e-3 if n in ("x", "B", "C") else 7e-3)
                assert err <= tol, f"H={H} sq={sq is not None} {n}={err:.2e} all={g_errs}"
            # Bitwise determinism
            tf2 = [t.detach().clone().requires_grad_(True) for t in (x0, dt0, A0, B0, C0, D0, db0)]
            yf2 = fused_mamba2_chunk_scan(
                tf2[0], tf2[1], tf2[2], tf2[3], tf2[4], Q, D=tf2[5], dt_bias=tf2[6], dt_softplus=True, seq_idx=sq
            )
            yf2.backward(go)
            assert torch.equal(yf1, yf2) and all(torch.equal(a.grad, b.grad) for a, b in zip(tf1, tf2, strict=True))


def _check_grouped_gated_rmsnorm() -> None:
    dev = torch.device("cuda")
    for D, gs in ((4096, 512), (8192, 1024)):
        for dt, tol in ((torch.float32, 2e-5), (torch.bfloat16, 4e-3)):
            for has_gate in (True, False):
                torch.manual_seed(30)
                x = torch.randn(1, 2048, D, device=dev, dtype=torch.float32, requires_grad=True)
                big = torch.randn(1, 2048, D + 4096, device=dev, dtype=dt)
                gate = big[..., :D].detach().requires_grad_(True) if has_gate else None
                w = torch.randn(D, device=dev, dtype=dt, requires_grad=True)
                dy = torch.randn(1, 2048, D, device=dev, dtype=torch.float32)
                yf = fused_grouped_gated_rmsnorm(x, gate, w, gs, 1e-5)
                yf.backward(dy)
                xr = x.detach().double().requires_grad_(True)
                gr = gate.detach().double().requires_grad_(True) if has_gate else None
                wr = w.detach().double().requires_grad_(True)
                z = xr * F.silu(gr) if has_gate else xr
                zg = z.view(1, 2048, D // gs, gs)
                yr = wr * (zg * torch.rsqrt(zg.pow(2).mean(-1, keepdim=True) + 1e-5)).view(1, 2048, D)
                yr.backward(dy.double())
                errs = [fro_rel_err(yf, yr), fro_rel_err(x.grad, xr.grad), fro_rel_err(w.grad, wr.grad)]
                if has_gate:
                    errs.append(fro_rel_err(gate.grad, gr.grad))
                assert max(errs) <= tol, f"norm D={D} dt={dt} gate={has_gate}: {errs}"
                yf2 = fused_grouped_gated_rmsnorm(
                    x.detach(), gate.detach() if has_gate else None, w.detach(), gs, 1e-5
                )
                assert torch.equal(yf, yf2)


def _run_counting_routes(fn):
    counts = {"fused_scan": 0, "fused_norm": 0, "eager_scan": 0}
    orig_fs = nemotron_h.fused_mamba2_chunk_scan
    orig_fn = nemotron_h.fused_grouped_gated_rmsnorm
    orig_es = nemotron_h._grouped_chunk_scan

    def _wrap(key, orig):
        def _inner(*args, **kwargs):
            counts[key] += 1
            return orig(*args, **kwargs)

        return _inner

    with (
        patch.object(nemotron_h, "fused_mamba2_chunk_scan", _wrap("fused_scan", orig_fs)),
        patch.object(nemotron_h, "fused_grouped_gated_rmsnorm", _wrap("fused_norm", orig_fn)),
        patch.object(nemotron_h, "_grouped_chunk_scan", _wrap("eager_scan", orig_es)),
    ):
        res = fn()
    return res, counts


def _check_tiny_model_warmup_routing_and_zero_spills() -> None:
    apply_nemotron_h_patches()
    dev = torch.device("cuda")

    # 1. bf16 Lightning model: cold-cache finalize warms all 14 kernels with RNG preserved and 0 post-warmup compiles
    torch.manual_seed(0)
    m_bf16 = tiny_family_model(TINY_NEMOTRON_H_NO_LATENT_FAMILY).to(device=dev, dtype=torch.bfloat16).train()
    ref_bf16 = copy.deepcopy(m_bf16)
    n_mamba = sum(isinstance(m, nm.NemotronHMamba2Mixer) for m in m_bf16.modules())
    assert n_mamba > 0
    expected = {"fused_scan": n_mamba, "fused_norm": n_mamba, "eager_scan": 0}
    after_bf16 = _finalize_from_cold_caches(m_bf16)

    vocab = m_bf16.get_input_embeddings().num_embeddings
    for seq_lens in (None, (48, 32, 16, 16, 16)):
        S = 128 if seq_lens is None else sum(seq_lens)
        ids = torch.randint(0, vocab, (1, S), device=dev)
        sq = (
            torch.cat([torch.full((L,), i, device=dev, dtype=torch.int32) for i, L in enumerate(seq_lens)]).unsqueeze(
                0
            )
            if seq_lens
            else None
        )
        kw = {"use_cache": False} if sq is None else {"use_cache": False, "seq_idx": sq}
        out_f, routes = _run_counting_routes(lambda: m_bf16(input_ids=ids, labels=ids, **kw))
        assert routes == expected, f"bf16 routes {routes} != {expected}"
        out_f.loss.backward()
        with patch.dict(os.environ, {"HALO_NEMOTRON_MAMBA_KERNELS": "0"}):
            out_e = ref_bf16(input_ids=ids, labels=ids, **kw)
            out_e.loss.backward()
        assert fro_rel_err(out_f.logits, out_e.logits) <= 1.5e-2
        assert abs(out_f.loss.item() - out_e.loss.item()) / max(abs(out_e.loss.item()), 1e-6) <= 1e-2
        m_bf16.zero_grad(set_to_none=True)
        ref_bf16.zero_grad(set_to_none=True)

    # Non-chunk-multiple length + LoRA on in_proj/out_proj must also trigger 0 post-warmup compiles
    m_lora = get_peft_model(
        copy.deepcopy(ref_bf16), LoraConfig(r=4, lora_alpha=8, target_modules=["in_proj", "out_proj"])
    )
    for p in m_lora.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    ids_odd = torch.randint(0, vocab, (1, 173), device=dev)
    out_l, routes_l = _run_counting_routes(lambda: m_lora(input_ids=ids_odd, labels=ids_odd, use_cache=False))
    assert routes_l == expected, f"lora routes {routes_l} != {expected}"
    out_l.loss.backward()
    assert _compile_counts() == after_bf16, f"post-warmup bf16 compiles: {_compile_counts()} vs {after_bf16}"

    # 2. fp32 model (fp32_non_ep_params + bf16 autocast): cold-cache finalize warms all 14 kernels & 0 post-warmup compiles
    torch.manual_seed(1)
    m_fp32 = tiny_family_model(TINY_NEMOTRON_H_NO_LATENT_FAMILY).to(device=dev, dtype=torch.float32).train()
    after_fp32 = _finalize_from_cold_caches(m_fp32)
    ids32 = torch.randint(0, m_fp32.get_input_embeddings().num_embeddings, (1, 128), device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_ac, routes_ac = _run_counting_routes(lambda: m_fp32(input_ids=ids32, labels=ids32, use_cache=False))
    assert routes_ac == expected, f"fp32+autocast routes {routes_ac} != {expected}"
    out_ac.loss.backward()
    assert _compile_counts() == after_fp32, f"post-warmup fp32+autocast compiles: {_compile_counts()} vs {after_fp32}"
    _assert_zero_spills()


@gpu_test_main(exact_world_size=1, prefix="mamba2_ssd", partial_state=False)
def run(_ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "mamba2_ssd_fp64_and_bf16_parity", _check_mamba2_ssd_fp64_and_bf16_parity)
    record_check(checks, "grouped_gated_rmsnorm_parity_and_strided", _check_grouped_gated_rmsnorm)
    record_check(
        checks, "tiny_nemotron_h_warmup_routing_rng_and_zero_spills", _check_tiny_model_warmup_routing_and_zero_spills
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
