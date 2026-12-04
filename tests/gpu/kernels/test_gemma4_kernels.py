#!/usr/bin/env python
"""B300 / CUDA verification for Gemma 4's fused QK-norm/proportional-RoPE, router, and sandwich-norm stack.

Checks at real 2k and 16k Gemma-4-26B-A4B shapes (bf16 and fp32, forward and backward):
- Parity against both an fp64 reference and the stock eager ops (including B>1 multi-row batches), plus bitwise
  repeatability (``torch.equal``).
- Zero mid-run Triton compiles after ``finalize_loaded_model`` warm-up (both B=1 and B=2).
- Real-layer forward parity on one cached sliding layer and one cached global layer of ``google/gemma-4-26B-A4B-it``
  at 2k and 16k tokens, reporting per-module max/rel error and router top-k index flip rate.
- Print-only 16k bf16 timing table (3 warmups, 10 iters, ``torch.cuda.Event``) comparing fused vs stock eager.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as mg
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors import safe_open
from transformers import AutoConfig
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels import gemma4_norms as norm_kernels
from halo.kernels import gemma4_rope as rope_kernels
from halo.kernels import gemma4_router as router_kernels
from halo.kernels.gemma4_norms import (
    gemma4_post_attn_split_pre_ffn,
    gemma4_post_ffn_sandwich,
    gemma4_rmsnorm,
)
from halo.kernels.gemma4_rope import (
    gemma4_keqv_norm_rope,
    gemma4_qk_norm_rope,
    gemma4_v_norm_transpose,
)
from halo.kernels.gemma4_router import (
    gemma4_router_norm_scale,
    gemma4_router_topk_scale,
)
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.families.gemma4 import (
    UPSTREAM_ATTENTION_FORWARD,
    UPSTREAM_ROUTER_FORWARD,
    _attention_unfusable_reason,
    _decoder_norms_unfusable_reason,
    _fused_attention_body,
    _router_unfusable_reason,
    apply_gemma4_patches,
    gemma4_rot_half,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import GEMMA4_26B_A4B
from tests.common.numerics import fro_rel_err

GEMMA4_26B_A4B_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"

SEQ_LEN = 16384
HIDDEN_SIZE = 2816
NUM_EXPERTS = 128
TOP_K = 8
EPS = 1e-6

FWD_TOL = {torch.float32: 1e-5, torch.bfloat16: 5e-3}
EAGER_FWD_TOL = {torch.float32: 1e-5, torch.bfloat16: 5e-4}
BWD_TOL = {torch.float32: 1e-5, torch.bfloat16: 1e-2}
ROUTER_DPES_TOL = {torch.float32: 1e-5, torch.bfloat16: 5e-3}

_ALL_TRITON_KERNELS = (
    rope_kernels._qk_norm_rope_fwd_kernel,
    rope_kernels._qk_norm_rope_bwd_kernel,
    rope_kernels._keqv_norm_rope_fwd_kernel,
    rope_kernels._keqv_norm_rope_bwd_kernel,
    rope_kernels._v_norm_transpose_fwd_kernel,
    rope_kernels._v_norm_transpose_bwd_kernel,
    router_kernels._router_norm_scale_fwd_kernel,
    router_kernels._router_norm_scale_bwd_kernel,
    router_kernels._router_renorm_scale_fwd_kernel,
    router_kernels._router_topk_scale_bwd_kernel,
    norm_kernels._gemma4_rmsnorm_fwd_kernel,
    norm_kernels._gemma4_rmsnorm_bwd_kernel,
    norm_kernels._post_attn_split_pre_ffn_fwd_kernel,
    norm_kernels._post_attn_split_pre_ffn_bwd_kernel,
    norm_kernels._post_ffn_sandwich_fwd_kernel,
    norm_kernels._post_ffn_sandwich_bwd_kernel,
)


@contextlib.contextmanager
def _env_overrides(**overrides: str):
    prev = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, val in prev.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def _make_cos_sin(batch: int, seq_len: int, head_dim: int, rot_half: int, dtype: torch.dtype, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    freqs = torch.randn(batch, seq_len, head_dim // 2, generator=gen, device="cuda", dtype=torch.float32)
    if rot_half < head_dim // 2:
        freqs[..., rot_half:] = 0.0
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _eager_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * weight.float()
    return normed.type_as(x)


def _fp64_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return normed * weight if weight is not None else normed


def _fp64_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos.unsqueeze(2) + rot * sin.unsqueeze(2)


def _assert_close(label: str, got: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
    err = fro_rel_err(got, ref)
    assert err <= tol, f"{label}: fro_rel_err={err:.3e} > tol={tol:.1e}"


def test_qk_norm_rope_parity_and_repeatability() -> None:
    shapes = (
        ("sliding_q", 1, SEQ_LEN, 16, 256, 128),
        ("sliding_k", 1, SEQ_LEN, 8, 256, 128),
        ("global_q", 1, SEQ_LEN, 16, 512, 64),
        ("sliding_q_b2_2k", 2, 2048, 16, 256, 128),
        ("global_q_b2_2k", 2, 2048, 16, 512, 64),
    )
    for dtype in (torch.float32, torch.bfloat16):
        fwd_tol, eager_fwd_tol, bwd_tol = FWD_TOL[dtype], EAGER_FWD_TOL[dtype], BWD_TOL[dtype]
        for idx, (tag, b, s, h, d, rot_half) in enumerate(shapes):
            gen = torch.Generator(device="cuda").manual_seed(100 + idx)
            x0 = torch.randn(b, s, h, d, generator=gen, device="cuda", dtype=dtype)
            w0 = (1.0 + 0.2 * torch.randn(d, generator=gen, device="cuda", dtype=dtype)).detach()
            cos, sin = _make_cos_sin(b, s, d, rot_half, dtype, seed=200 + idx)
            g0 = torch.randn(b, h, s, d, generator=gen, device="cuda", dtype=dtype)

            x = x0.clone().requires_grad_(True)
            w = w0.clone().requires_grad_(True)
            y = gemma4_qk_norm_rope(x, w, cos, sin, EPS, rot_half)
            assert y.is_contiguous(), f"{tag}[{dtype}]: output not contiguous"
            dx, dw = torch.autograd.grad(y, (x, w), g0)

            # Bitwise repeatability
            x_r = x0.clone().requires_grad_(True)
            w_r = w0.clone().requires_grad_(True)
            y_r = gemma4_qk_norm_rope(x_r, w_r, cos, sin, EPS, rot_half)
            dx_r, dw_r = torch.autograd.grad(y_r, (x_r, w_r), g0)
            assert torch.equal(y, y_r) and torch.equal(dx, dx_r) and torch.equal(dw, dw_r)

            # Stock eager comparison
            xe = x0.clone().requires_grad_(True)
            we = w0.clone().requires_grad_(True)
            ye = mg.apply_rotary_pos_emb(_eager_rms_norm(xe, we, EPS), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            dxe, dwe = torch.autograd.grad(ye, (xe, we), g0)
            _assert_close(f"{tag}[{dtype}].vs_eager.y", y, ye, eager_fwd_tol)
            _assert_close(f"{tag}[{dtype}].vs_eager.dx", dx, dxe, bwd_tol)
            _assert_close(f"{tag}[{dtype}].vs_eager.dw", dw, dwe, bwd_tol)

            # fp64 reference
            x64 = x0.double().requires_grad_(True)
            w64 = w0.double().requires_grad_(True)
            y64 = _fp64_rope(_fp64_rms_norm(x64, w64, EPS), cos.double(), sin.double()).transpose(1, 2)
            dx64, dw64 = torch.autograd.grad(y64, (x64, w64), g0.double())
            _assert_close(f"{tag}[{dtype}].vs_fp64.y", y, y64, fwd_tol)
            _assert_close(f"{tag}[{dtype}].vs_fp64.dx", dx, dx64, bwd_tol)
            _assert_close(f"{tag}[{dtype}].vs_fp64.dw", dw, dw64, bwd_tol)

            del x, w, y, dx, dw, xe, we, ye, dxe, dwe, x64, w64, y64, dx64, dw64
            torch.cuda.empty_cache()


def test_keqv_and_vnorm_parity_and_repeatability() -> None:
    for dtype in (torch.float32, torch.bfloat16):
        fwd_tol, eager_fwd_tol, bwd_tol = FWD_TOL[dtype], EAGER_FWD_TOL[dtype], BWD_TOL[dtype]

        # 1. gemma4_keqv_norm_rope: 16k B=1 and 2k B=2 (distinct per-row cos/sin)
        for kv_idx, (kv_tag, kv_b, kv_s) in enumerate((("keqv_16k", 1, SEQ_LEN), ("keqv_b2_2k", 2, 2048))):
            gen = torch.Generator(device="cuda").manual_seed(301 + kv_idx * 10)
            x0 = torch.randn(kv_b, kv_s, 2, 512, generator=gen, device="cuda", dtype=dtype)
            w0 = (1.0 + 0.2 * torch.randn(512, generator=gen, device="cuda", dtype=dtype)).detach()
            cos, sin = _make_cos_sin(kv_b, kv_s, 512, 64, dtype, seed=302 + kv_idx * 10)
            gk = torch.randn(kv_b, 2, kv_s, 512, generator=gen, device="cuda", dtype=dtype)
            gv = torch.randn(kv_b, 2, kv_s, 512, generator=gen, device="cuda", dtype=dtype)

            x = x0.clone().requires_grad_(True)
            w = w0.clone().requires_grad_(True)
            ko, vo = gemma4_keqv_norm_rope(x, w, cos, sin, EPS, 64)
            assert ko.is_contiguous() and vo.is_contiguous()
            dx, dw = torch.autograd.grad((ko, vo), (x, w), (gk, gv))

            x_r = x0.clone().requires_grad_(True)
            w_r = w0.clone().requires_grad_(True)
            ko_r, vo_r = gemma4_keqv_norm_rope(x_r, w_r, cos, sin, EPS, 64)
            dx_r, dw_r = torch.autograd.grad((ko_r, vo_r), (x_r, w_r), (gk, gv))
            assert torch.equal(ko, ko_r) and torch.equal(vo, vo_r) and torch.equal(dx, dx_r) and torch.equal(dw, dw_r)

            xe = x0.clone().requires_grad_(True)
            we = w0.clone().requires_grad_(True)
            ke = mg.apply_rotary_pos_emb(_eager_rms_norm(xe, we, EPS), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            ve = _eager_rms_norm(xe, None, EPS).transpose(1, 2)
            dxe, dwe = torch.autograd.grad((ke, ve), (xe, we), (gk, gv))
            _assert_close(f"{kv_tag}[{dtype}].vs_eager.k", ko, ke, eager_fwd_tol)
            _assert_close(f"{kv_tag}[{dtype}].vs_eager.v", vo, ve, eager_fwd_tol)
            _assert_close(f"{kv_tag}[{dtype}].vs_eager.dx", dx, dxe, bwd_tol)
            _assert_close(f"{kv_tag}[{dtype}].vs_eager.dw", dw, dwe, bwd_tol)

            x64 = x0.double().requires_grad_(True)
            w64 = w0.double().requires_grad_(True)
            k64 = _fp64_rope(_fp64_rms_norm(x64, w64, EPS), cos.double(), sin.double()).transpose(1, 2)
            v64 = _fp64_rms_norm(x64, None, EPS).transpose(1, 2)
            dx64, dw64 = torch.autograd.grad((k64, v64), (x64, w64), (gk.double(), gv.double()))
            _assert_close(f"{kv_tag}[{dtype}].vs_fp64.k", ko, k64, fwd_tol)
            _assert_close(f"{kv_tag}[{dtype}].vs_fp64.v", vo, v64, fwd_tol)
            _assert_close(f"{kv_tag}[{dtype}].vs_fp64.dx", dx, dx64, bwd_tol)
            _assert_close(f"{kv_tag}[{dtype}].vs_fp64.dw", dw, dw64, bwd_tol)

            del x, w, ko, vo, dx, dw, xe, we, ke, ve, dxe, dwe, x64, w64, k64, v64, dx64, dw64
            torch.cuda.empty_cache()

        # 2. gemma4_v_norm_transpose [1, 16384, 8, 256]
        xv0 = torch.randn(1, SEQ_LEN, 8, 256, generator=gen, device="cuda", dtype=dtype)
        gv2 = torch.randn(1, 8, SEQ_LEN, 256, generator=gen, device="cuda", dtype=dtype)
        xv = xv0.clone().requires_grad_(True)
        yv = gemma4_v_norm_transpose(xv, EPS)
        assert yv.is_contiguous()
        (dxv,) = torch.autograd.grad(yv, (xv,), gv2)

        xv_r = xv0.clone().requires_grad_(True)
        yv_r = gemma4_v_norm_transpose(xv_r, EPS)
        (dxv_r,) = torch.autograd.grad(yv_r, (xv_r,), gv2)
        assert torch.equal(yv, yv_r) and torch.equal(dxv, dxv_r)

        xve = xv0.clone().requires_grad_(True)
        yve = _eager_rms_norm(xve, None, EPS).transpose(1, 2)
        (dxve,) = torch.autograd.grad(yve, (xve,), gv2)
        _assert_close(f"vnorm[{dtype}].vs_eager.v", yv, yve, eager_fwd_tol)
        _assert_close(f"vnorm[{dtype}].vs_eager.dx", dxv, dxve, bwd_tol)

        xv64 = xv0.double().requires_grad_(True)
        yv64 = _fp64_rms_norm(xv64, None, EPS).transpose(1, 2)
        (dxv64,) = torch.autograd.grad(yv64, (xv64,), gv2.double())
        _assert_close(f"vnorm[{dtype}].vs_fp64.v", yv, yv64, fwd_tol)
        _assert_close(f"vnorm[{dtype}].vs_fp64.dx", dxv, dxv64, bwd_tol)

        torch.cuda.empty_cache()


def test_router_parity_and_repeatability() -> None:
    root_s = HIDDEN_SIZE**-0.5
    for dtype in (torch.float32, torch.bfloat16):
        fwd_tol, bwd_tol, dpes_tol = FWD_TOL[dtype], BWD_TOL[dtype], ROUTER_DPES_TOL[dtype]
        gen = torch.Generator(device="cuda").manual_seed(401)
        x0 = torch.randn(SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        s0 = (1.0 + 0.1 * torch.randn(HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)).detach()
        pw0 = (0.05 * torch.randn(NUM_EXPERTS, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)).detach()
        pes0 = (1.0 + 0.2 * torch.randn(NUM_EXPERTS, generator=gen, device="cuda", dtype=dtype)).detach()
        gw = torch.randn(SEQ_LEN, TOP_K, generator=gen, device="cuda", dtype=torch.float32)

        # 1. Direct topk_scale exact top_k_index parity on identical logits (both fp32 and bf16).
        logits_shared = F.linear(_eager_rms_norm(x0, None, EPS) * s0 * root_s, pw0).detach()
        lf = logits_shared.clone().requires_grad_(True)
        pf = pes0.clone().requires_grad_(True)
        probs_f, w_f, idx_f = gemma4_router_topk_scale(lf, pf, TOP_K)
        dl_f, dpes_f = torch.autograd.grad(w_f, (lf, pf), gw)

        le = logits_shared.clone().requires_grad_(True)
        pe = pes0.clone().requires_grad_(True)
        probs_e = F.softmax(le, dim=-1, dtype=torch.float32)
        tk_vals_e, idx_e = torch.topk(probs_e, k=TOP_K, dim=-1)
        w_e = (tk_vals_e / tk_vals_e.sum(dim=-1, keepdim=True)) * pe[idx_e]
        dl_e, dpes_e = torch.autograd.grad(w_e, (le, pe), gw)

        assert torch.equal(idx_f, idx_e), f"router_topk_scale[{dtype}]: top_k_index mismatch on identical logits"
        _assert_close(f"router_topk[{dtype}].vs_eager.probs", probs_f, probs_e, fwd_tol)
        _assert_close(f"router_topk[{dtype}].vs_eager.w", w_f, w_e, fwd_tol)
        _assert_close(f"router_topk[{dtype}].vs_eager.dlogits", dl_f, dl_e, bwd_tol)
        # In bf16 at 16k rows, eager IndexBackward0 accumulates ~1024 entries/expert via bf16 atomics (~3.9e-2 drift),
        # so verify fused dpes against fp64 on the shared logits (and against eager directly in fp32).
        ls64 = logits_shared.double().requires_grad_(True)
        ps64 = pes0.double().requires_grad_(True)
        p_sh64 = F.softmax(ls64, dim=-1)
        tk_sh64 = p_sh64.gather(-1, idx_f)
        w_sh64 = (tk_sh64 / tk_sh64.sum(dim=-1, keepdim=True)) * ps64[idx_f]
        (_, dpes_sh64) = torch.autograd.grad(w_sh64, (ls64, ps64), gw.double())
        _assert_close(f"router_topk[{dtype}].vs_fp64.dpes", dpes_f, dpes_sh64, dpes_tol)
        if dtype == torch.float32:
            _assert_close("router_topk[fp32].vs_eager.dpes", dpes_f, dpes_e, dpes_tol)

        # 2. Full fused router (norm_scale + linear + topk_scale) vs fp64 & repeatability.
        x = x0.clone().requires_grad_(True)
        s = s0.clone().requires_grad_(True)
        pw = pw0.clone().requires_grad_(True)
        pes = pes0.clone().requires_grad_(True)
        probs, weights, idx = gemma4_router_topk_scale(
            F.linear(gemma4_router_norm_scale(x, s, root_s, EPS), pw), pes, TOP_K
        )
        dx, ds, dpw, dpes = torch.autograd.grad(weights, (x, s, pw, pes), gw)

        x_r = x0.clone().requires_grad_(True)
        s_r = s0.clone().requires_grad_(True)
        pw_r = pw0.clone().requires_grad_(True)
        pes_r = pes0.clone().requires_grad_(True)
        probs_r, weights_r, idx_r = gemma4_router_topk_scale(
            F.linear(gemma4_router_norm_scale(x_r, s_r, root_s, EPS), pw_r), pes_r, TOP_K
        )
        dx_r, ds_r, dpw_r, dpes_r = torch.autograd.grad(weights_r, (x_r, s_r, pw_r, pes_r), gw)
        assert (
            torch.equal(probs, probs_r)
            and torch.equal(weights, weights_r)
            and torch.equal(idx, idx_r)
            and torch.equal(dx, dx_r)
            and torch.equal(ds, ds_r)
            and torch.equal(dpw, dpw_r)
            and torch.equal(dpes, dpes_r)
        )

        # Matching stock's three output-dtype roundings keeps full-router top-k flips near zero in both fp32 and bf16.
        if not torch.equal(idx, idx_e):
            diff_rows = (idx != idx_e).any(dim=-1)
            flip_rate = diff_rows.float().mean().item()
            assert flip_rate < 1e-3, f"full router[{dtype}] top-k flip rate too high: {flip_rate:.4%}"
            if dtype == torch.float32:
                top9 = torch.topk(probs_e, k=TOP_K + 1, dim=-1).values
                margins = top9[:, TOP_K - 1] - top9[:, TOP_K]
                assert (margins[diff_rows] < 1e-5).all(), (
                    f"full router fp32 index mismatch on non-tied row (max margin={margins[diff_rows].max().item():.2e})"
                )

        # fp64 reference evaluated on the selected top-k indices.
        x64 = x0.double().requires_grad_(True)
        s64 = s0.double().requires_grad_(True)
        pw64 = pw0.double().requires_grad_(True)
        pes64 = pes0.double().requires_grad_(True)
        xs64 = _fp64_rms_norm(x64, None, EPS) * s64 * root_s
        probs64 = F.softmax(F.linear(xs64, pw64), dim=-1)
        tk64 = probs64.gather(-1, idx)
        w64 = (tk64 / tk64.sum(dim=-1, keepdim=True)) * pes64[idx]
        dx64, ds64, dpw64, dpes64 = torch.autograd.grad(w64, (x64, s64, pw64, pes64), gw.double())

        _assert_close(f"router[{dtype}].vs_fp64.probs", probs, probs64, fwd_tol)
        _assert_close(f"router[{dtype}].vs_fp64.w", weights, w64, fwd_tol)
        _assert_close(f"router[{dtype}].vs_fp64.dx", dx, dx64, bwd_tol)
        _assert_close(f"router[{dtype}].vs_fp64.ds", ds, ds64, bwd_tol)
        _assert_close(f"router[{dtype}].vs_fp64.dpw", dpw, dpw64, bwd_tol)
        _assert_close(f"router[{dtype}].vs_fp64.dpes", dpes, dpes64, dpes_tol)

        torch.cuda.empty_cache()


def test_sandwich_norms_parity_and_repeatability() -> None:
    root_s = HIDDEN_SIZE**-0.5
    for dtype in (torch.float32, torch.bfloat16):
        fwd_tol, bwd_tol = FWD_TOL[dtype], BWD_TOL[dtype]
        gen = torch.Generator(device="cuda").manual_seed(501)
        res0 = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        attn0 = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        mlp0 = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        moe0 = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        ws0 = [
            (1.0 + 0.15 * torch.randn(HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)).detach()
            for _ in range(8)
        ]
        lscale = torch.tensor([0.85], device="cuda", dtype=dtype)

        # 1. gemma4_rmsnorm
        ga = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        x = res0.clone().requires_grad_(True)
        w = ws0[0].clone().requires_grad_(True)
        ya = gemma4_rmsnorm(x, w, EPS)
        dxa, dwa = torch.autograd.grad(ya, (x, w), ga)
        x_r, w_r = res0.clone().requires_grad_(True), ws0[0].clone().requires_grad_(True)
        ya_r = gemma4_rmsnorm(x_r, w_r, EPS)
        dxa_r, dwa_r = torch.autograd.grad(ya_r, (x_r, w_r), ga)
        assert torch.equal(ya, ya_r) and torch.equal(dxa, dxa_r) and torch.equal(dwa, dwa_r)

        x64, w64 = res0.double().requires_grad_(True), ws0[0].double().requires_grad_(True)
        ya64 = _fp64_rms_norm(x64, w64, EPS)
        dxa64, dwa64 = torch.autograd.grad(ya64, (x64, w64), ga.double())
        _assert_close(f"rmsnorm[{dtype}].y", ya, ya64, fwd_tol)
        _assert_close(f"rmsnorm[{dtype}].dx", dxa, dxa64, bwd_tol)
        _assert_close(f"rmsnorm[{dtype}].dw", dwa, dwa64, bwd_tol)

        # 2. gemma4_post_attn_split_pre_ffn
        gr2 = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        gm1 = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        gm2 = torch.randn(SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        grt = torch.randn(SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)

        r, a = res0.clone().requires_grad_(True), attn0.clone().requires_grad_(True)
        wb = [t.clone().requires_grad_(True) for t in ws0[1:5]]
        outs_b = gemma4_post_attn_split_pre_ffn(r, a, wb[0], wb[1], wb[2], wb[3], root_s, EPS)
        grads_b = torch.autograd.grad(outs_b, (r, a, *wb), (gr2, gm1, gm2, grt))

        r_r, a_r = res0.clone().requires_grad_(True), attn0.clone().requires_grad_(True)
        wb_r = [t.clone().requires_grad_(True) for t in ws0[1:5]]
        outs_br = gemma4_post_attn_split_pre_ffn(r_r, a_r, wb_r[0], wb_r[1], wb_r[2], wb_r[3], root_s, EPS)
        grads_br = torch.autograd.grad(outs_br, (r_r, a_r, *wb_r), (gr2, gm1, gm2, grt))
        assert all(torch.equal(u, v) for u, v in zip(outs_b, outs_br, strict=True))
        assert all(torch.equal(u, v) for u, v in zip(grads_b, grads_br, strict=True))

        r64, a64 = res0.double().requires_grad_(True), attn0.double().requires_grad_(True)
        wb64 = [t.double().requires_grad_(True) for t in ws0[1:5]]
        res2_64 = r64 + _fp64_rms_norm(a64, wb64[0], EPS)
        res2_flat64 = res2_64.reshape(-1, HIDDEN_SIZE)
        outs_b64 = (
            res2_64,
            _fp64_rms_norm(res2_64, wb64[1], EPS),
            _fp64_rms_norm(res2_flat64, wb64[2], EPS),
            _fp64_rms_norm(res2_flat64, wb64[3], EPS) * root_s,
        )
        grads_b64 = torch.autograd.grad(
            outs_b64, (r64, a64, *wb64), (gr2.double(), gm1.double(), gm2.double(), grt.double())
        )
        for i, (got, ref) in enumerate(zip(outs_b, outs_b64, strict=True)):
            _assert_close(f"post_attn_split[{dtype}].out_{i}", got, ref, fwd_tol)
        for i, (got, ref) in enumerate(zip(grads_b, grads_b64, strict=True)):
            _assert_close(f"post_attn_split[{dtype}].grad_{i}", got, ref, bwd_tol)

        # 3. gemma4_post_ffn_sandwich
        gc = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, generator=gen, device="cuda", dtype=dtype)
        rc, m1, m2 = (
            res0.clone().requires_grad_(True),
            mlp0.clone().requires_grad_(True),
            moe0.clone().requires_grad_(True),
        )
        wc = [t.clone().requires_grad_(True) for t in ws0[5:8]]
        yc = gemma4_post_ffn_sandwich(rc, m1, m2, wc[0], wc[1], wc[2], lscale, EPS)
        grads_c = torch.autograd.grad(yc, (rc, m1, m2, *wc), gc)

        rc_r, m1_r, m2_r = (
            res0.clone().requires_grad_(True),
            mlp0.clone().requires_grad_(True),
            moe0.clone().requires_grad_(True),
        )
        wc_r = [t.clone().requires_grad_(True) for t in ws0[5:8]]
        yc_r = gemma4_post_ffn_sandwich(rc_r, m1_r, m2_r, wc_r[0], wc_r[1], wc_r[2], lscale, EPS)
        grads_cr = torch.autograd.grad(yc_r, (rc_r, m1_r, m2_r, *wc_r), gc)
        assert torch.equal(yc, yc_r) and all(torch.equal(u, v) for u, v in zip(grads_c, grads_cr, strict=True))

        rc64, m1_64, m2_64 = (
            res0.double().requires_grad_(True),
            mlp0.double().requires_grad_(True),
            moe0.double().requires_grad_(True),
        )
        wc64 = [t.double().requires_grad_(True) for t in ws0[5:8]]
        comb64 = _fp64_rms_norm(m1_64, wc64[0], EPS) + _fp64_rms_norm(m2_64, wc64[1], EPS)
        yc64 = (rc64 + _fp64_rms_norm(comb64, wc64[2], EPS)) * lscale.double()
        grads_c64 = torch.autograd.grad(yc64, (rc64, m1_64, m2_64, *wc64), gc.double())
        _assert_close(f"post_ffn_sandwich[{dtype}].y", yc, yc64, fwd_tol)
        for i, (got, ref) in enumerate(zip(grads_c, grads_c64, strict=True)):
            _assert_close(f"post_ffn_sandwich[{dtype}].grad_{i}", got, ref, bwd_tol)

        torch.cuda.empty_cache()


def _tiny_gemma4_moe_config() -> Gemma4TextConfig:
    cfg = Gemma4TextConfig(
        hidden_size=256,
        hidden_size_per_layer_input=0,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=64,
        global_head_dim=128,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=16,
        top_k_experts=4,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
        },
    )
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    return cfg


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _ALL_TRITON_KERNELS if device in fn.device_caches)


def test_warmup_leaves_zero_mid_run_compiles() -> None:
    apply_gemma4_patches()
    cfg = _tiny_gemma4_moe_config()
    cfg.dtype = torch.bfloat16
    model = mg.Gemma4TextModel(cfg).cuda().to(torch.bfloat16)
    with torch.no_grad():
        for layer in model.layers:
            layer.experts.gate_up_proj.normal_(0.0, 0.02)
            layer.experts.down_proj.normal_(0.0, 0.02)

    for router_flag in ("1", "0"):
        for fn in _ALL_TRITON_KERNELS:
            fn.device_caches.clear()
        assert _compiled_binaries() == 0

        with _env_overrides(
            HALO_GEMMA4_FUSED_ROPE="1",
            HALO_GEMMA4_FUSED_ROUTER=router_flag,
            HALO_GEMMA4_FUSED_NORMS="1",
        ):
            finalize_loaded_model(model)
            warm = _compiled_binaries()
            assert warm > 0, f"finalize_loaded_model warmed zero Gemma-4 Triton kernels (router={router_flag})"

            for freeze_norms in (False, True):
                for name, p in model.named_parameters():
                    p.requires_grad_(not (freeze_norms and ("norm" in name or "router" in name)))
                for batch, seq in ((1, 1), (1, 37), (1, 64), (2, 32)):
                    input_ids = torch.randint(0, 64, (batch, seq), device="cuda")
                    pos_ids = (
                        torch.stack(
                            [torch.arange(seq, device="cuda"), torch.roll(torch.arange(seq, device="cuda"), 7)]
                        )
                        if batch == 2
                        else None
                    )
                    out = model(input_ids=input_ids, position_ids=pos_ids, use_cache=False).last_hidden_state
                    out.float().square().mean().backward()
                    model.zero_grad()

            for p in model.parameters():
                p.requires_grad_(True)

            after = _compiled_binaries()
            assert after == warm, (
                f"{after - warm} Triton binaries compiled mid-run after finalize_loaded_model (router={router_flag})"
            )


def _resolve_cached_gemma4_snapshot() -> Path | None:
    try:
        return Path(snapshot_download(GEMMA4_26B_A4B, revision=GEMMA4_26B_A4B_REVISION, local_files_only=True))
    except (LocalEntryNotFoundError, OSError):
        pass
    env_dir = os.environ.get("HALO_TEST_GEMMA4_MODEL")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    return None


def _load_weight_map(snapshot_dir: Path) -> dict[str, str]:
    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    single = snapshot_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            keys = f.keys()
            return dict.fromkeys(keys, "model.safetensors")
    raise FileNotFoundError(f"no safetensors weights found under {snapshot_dir}")


def _load_real_decoder_layer(
    snapshot_dir: Path,
    weight_map: dict[str, str],
    text_cfg: Gemma4TextConfig,
    layer_idx: int,
) -> mg.Gemma4TextDecoderLayer:
    suffix = f".layers.{layer_idx}.router.scale"
    match = next((k for k in weight_map if k.endswith(suffix) and "vision" not in k), None)
    if match is None:
        raise KeyError(f"could not find text MoE layer {layer_idx} weights in {snapshot_dir}")
    prefix = match[: -len("router.scale")]

    by_shard: dict[str, list[tuple[str, str]]] = {}
    for full_key, shard in weight_map.items():
        if full_key.startswith(prefix):
            by_shard.setdefault(shard, []).append((full_key[len(prefix) :], full_key))

    state: dict[str, torch.Tensor] = {}
    for shard, pairs in by_shard.items():
        with safe_open(str(snapshot_dir / shard), framework="pt", device="cuda") as f:
            for local_key, full_key in pairs:
                state[local_key] = f.get_tensor(full_key).to(torch.bfloat16)

    with torch.device("meta"):
        layer = mg.Gemma4TextDecoderLayer(text_cfg, layer_idx=layer_idx)
    layer.load_state_dict(state, strict=True, assign=True)
    layer.eval()
    layer.requires_grad_(False)
    return layer


def _sample_real_embeddings(
    snapshot_dir: Path,
    weight_map: dict[str, str],
    text_cfg: Gemma4TextConfig,
    batch: int,
    seq_len: int,
    seed: int,
) -> torch.Tensor:
    embed_key = next(
        (k for k in weight_map if k.endswith("embed_tokens.weight") and "vision" not in k and "per_layer" not in k),
        None,
    )
    if embed_key is None:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(batch, seq_len, text_cfg.hidden_size, generator=gen, device="cuda", dtype=torch.bfloat16)
    with safe_open(str(snapshot_dir / weight_map[embed_key]), framework="pt", device="cpu") as f:
        table = f.get_slice(embed_key)[:4096, :].to(device="cuda", dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(256, table.shape[0], (batch, seq_len), generator=gen, device="cuda")
    scale = text_cfg.hidden_size**0.5
    return (F.embedding(ids, table) * scale).to(torch.bfloat16)


def _pair_err(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    max_abs = (got.float() - ref.float()).abs().max().item()
    return {"max_abs": max_abs, "fro_rel": fro_rel_err(got, ref)}


def _topk_flip_stats(idx_got: torch.Tensor, idx_ref: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Return ``(set_match_mask, exact_flip_rate, set_flip_rate)`` for ``[N, K]`` top-k expert index tensors."""
    exact_match = (idx_got == idx_ref).all(dim=-1)
    set_match = (idx_got.sort(dim=-1).values == idx_ref.sort(dim=-1).values).all(dim=-1)
    return set_match, (~exact_match).float().mean().item(), (~set_match).float().mean().item()


def _masked_token_err(got: torch.Tensor, ref: torch.Tensor, token_mask: torch.Tensor) -> dict[str, float]:
    """Compute ``max_abs`` and ``fro_rel`` over the tokens selected by boolean ``token_mask`` (``[N]``)."""
    got_2d = got.reshape(-1, got.shape[-1])
    ref_2d = ref.reshape(-1, ref.shape[-1])
    matched = int(token_mask.sum().item())
    total = int(token_mask.numel())
    if matched == 0:
        return {"max_abs": float("nan"), "fro_rel": float("nan"), "matched": 0, "total": total}
    err = _pair_err(got_2d[token_mask], ref_2d[token_mask])
    return {**err, "matched": matched, "total": total}


def _calibrate_bf16_gaussian_perturbation(
    tensor: torch.Tensor,
    target_fro_rel: float,
    *,
    seed: int,
) -> tuple[torch.Tensor, float]:
    """Add seeded Gaussian noise calibrated so post-dtype-rounding ``fro_rel`` matches ``target_fro_rel``.

    Naive scaling before casting to bf16 loses 2x-3x of the perturbation to round-to-nearest zeroing when
    ``target_fro_rel`` sits below half a bf16 ULP (~3.9e-3); bisection restores the intended realized ``fro_rel``.
    """
    if target_fro_rel <= 0.0 or tensor.numel() == 0:
        return tensor, 0.0
    t_f32 = tensor.float()
    t_norm = float(t_f32.norm().item())
    if t_norm == 0.0:
        return tensor, 0.0
    gen = torch.Generator(device=tensor.device).manual_seed(seed)
    noise = torch.randn(tensor.shape, generator=gen, device=tensor.device, dtype=torch.float32)
    unit_noise = noise * (t_norm / noise.norm().clamp_min(1e-12))

    def _eval(scale: float) -> tuple[torch.Tensor, float]:
        cand = (t_f32 + unit_noise * scale).to(tensor.dtype)
        rel = float((cand.float() - t_f32).norm().item() / t_norm)
        return cand, rel

    lo = 0.0
    hi = max(target_fro_rel, 1e-6)
    best_cand, best_rel = _eval(hi)
    while best_rel < target_fro_rel and hi < 1.0:
        lo = hi
        hi *= 2.0
        best_cand, best_rel = _eval(hi)

    best_gap = abs(best_rel - target_fro_rel)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        cand, rel = _eval(mid)
        gap = abs(rel - target_fro_rel)
        if gap < best_gap:
            best_cand, best_rel, best_gap = cand, rel, gap
        if rel < target_fro_rel:
            lo = mid
        else:
            hi = mid
    return best_cand, best_rel


def _run_decoder_layer_capture_idx(
    layer: mg.Gemma4TextDecoderLayer,
    hs: torch.Tensor,
    pe: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor | None,
    pos_ids: torch.Tensor,
    *,
    attn_noise_rel: float | None = None,
    input_norm_noise_rel: float | None = None,
    noise_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, float | None]:
    """Run ``layer`` while capturing ``top_k_index`` at ``layer.experts`` (hook-free on fused norm/router modules)."""
    assert not (attn_noise_rel is not None and input_norm_noise_rel is not None), (
        "attn_noise_rel and input_norm_noise_rel are mutually exclusive"
    )
    captured_idx: list[torch.Tensor] = []
    realized_noise_rel: list[float] = []

    def _capture_experts_idx(_mod, args, kwargs):
        idx = args[1] if len(args) >= 2 else kwargs["top_k_index"]
        captured_idx.append(idx.detach())

    def _inject_attn_noise(_mod, _args, output):
        attn_out = output[0]
        noisy, realized = _calibrate_bf16_gaussian_perturbation(attn_out, attn_noise_rel, seed=noise_seed)
        realized_noise_rel.append(realized)
        return (noisy, *output[1:])

    def _inject_input_norm_noise(_mod, _args, output):
        noisy, realized = _calibrate_bf16_gaussian_perturbation(output, input_norm_noise_rel, seed=noise_seed)
        realized_noise_rel.append(realized)
        return noisy

    handles = [layer.experts.register_forward_pre_hook(_capture_experts_idx, with_kwargs=True)]
    if attn_noise_rel is not None:
        handles.append(layer.self_attn.register_forward_hook(_inject_attn_noise))
    elif input_norm_noise_rel is not None:
        handles.append(layer.input_layernorm.register_forward_hook(_inject_input_norm_noise))
    try:
        out = layer(hs, shared_kv_states={}, position_embeddings=pe, attention_mask=mask, position_ids=pos_ids)
    finally:
        for handle in handles:
            handle.remove()

    assert len(captured_idx) == 1, f"expected 1 experts call per decoder layer forward, saw {len(captured_idx)}"
    if attn_noise_rel is not None or input_norm_noise_rel is not None:
        assert len(realized_noise_rel) == 1, f"expected 1 noise hook call, saw {len(realized_noise_rel)}"
    return out, captured_idx[0], (realized_noise_rel[0] if realized_noise_rel else None)


def _full_layer_variant_metrics(
    out: torch.Tensor,
    idx: torch.Tensor,
    out_ref: torch.Tensor,
    idx_ref: torch.Tensor,
    *,
    noise_note: str | None = None,
) -> dict[str, object]:
    set_match, exact_flip, set_flip = _topk_flip_stats(idx, idx_ref)
    return {
        "all": _pair_err(out, out_ref),
        "matched": _masked_token_err(out, out_ref, set_match),
        "exact_flip": exact_flip,
        "set_flip": set_flip,
        "noise_note": noise_note,
    }


def _format_full_layer_variant_line(case_key: str, variant: str, stats: dict[str, object]) -> str:
    all_e = stats["all"]
    match_e = stats["matched"]
    note_parts = [f"matched={match_e['matched']}/{match_e['total']}"]
    if stats["noise_note"] is not None:
        note_parts.append(str(stats["noise_note"]))
    return (
        f"{case_key:30s} | {variant:14s} | {all_e['max_abs']:10.3e} | {all_e['fro_rel']:10.3e} | "
        f"{match_e['max_abs']:10.3e} | {match_e['fro_rel']:10.3e} | "
        f"{stats['exact_flip']:7.3%} | {stats['set_flip']:7.3%} | {' '.join(note_parts)}"
    )


def _eval_real_gemma4_26b_layers_fused_vs_upstream() -> dict[str, dict]:
    """Load one real sliding layer and one real global layer from cached Gemma-4-26B-A4B and verify bf16 parity."""
    snapshot_dir = _resolve_cached_gemma4_snapshot()
    if snapshot_dir is None:
        print(
            f"SKIP: cached snapshot {GEMMA4_26B_A4B}@{GEMMA4_26B_A4B_REVISION[:8]} not found locally under HF_HOME",
            flush=True,
        )
        return {}

    apply_gemma4_patches()
    patch_sdpa_for_wide_heads()
    weight_map = _load_weight_map(snapshot_dir)
    root_cfg = AutoConfig.from_pretrained(str(snapshot_dir), local_files_only=True)
    text_cfg = getattr(root_cfg, "text_config", root_cfg)
    text_cfg._attn_implementation = "sdpa"
    text_cfg._experts_implementation = "eager"

    sliding_idx = next(i for i, t in enumerate(text_cfg.layer_types) if t == "sliding_attention")
    global_idx = next(i for i, t in enumerate(text_cfg.layer_types) if t == "full_attention")
    rotary = mg.Gemma4TextRotaryEmbedding(text_cfg).to("cuda")
    sliding_layer = _load_real_decoder_layer(snapshot_dir, weight_map, text_cfg, sliding_idx)
    global_layer = _load_real_decoder_layer(snapshot_dir, weight_map, text_cfg, global_idx)

    report: dict[str, dict] = {}
    failures: list[str] = []
    lines = [
        f"\n=== Real Gemma-4-26B-A4B ({GEMMA4_26B_A4B_REVISION[:8]}) Fused vs Upstream bf16 Parity ===",
        f"{'Case':30s} | {'Submodule':20s} | {'max_abs':>10s} | {'fro_rel':>10s}",
        "-" * 80,
    ]
    layer_lines = [
        "\n=== Section 7: Full Decoder Layer Route-Flip, Per-Knob Ablation, and Stock-Floor Diagnostics ===",
        (
            f"{'Case':30s} | {'Variant':14s} | {'all_max':>10s} | {'all_rel':>10s} | "
            f"{'match_max':>10s} | {'match_rel':>10s} | {'exact_f':>7s} | {'set_f':>7s} | Notes"
        ),
        "-" * 136,
    ]
    cases = (("2k_b1", 1, 2048), ("2k_b2", 2, 2048), ("16k_b1", 1, SEQ_LEN))
    logged_dtypes = False

    with torch.no_grad():
        for shape_tag, batch, seq_len in cases:
            hs_embed = _sample_real_embeddings(
                snapshot_dir, weight_map, text_cfg, batch, seq_len, seed=900 + seq_len + batch
            )
            if batch == 1:
                pos_ids = torch.arange(seq_len, device="cuda").unsqueeze(0)
            else:
                half_s = seq_len // 2
                pos_ids = torch.stack(
                    [
                        torch.arange(seq_len, device="cuda"),
                        torch.cat(
                            [torch.arange(half_s, device="cuda"), torch.arange(seq_len - half_s, device="cuda")]
                        ),
                    ]
                )
            mask_kwargs = {
                "config": text_cfg,
                "inputs_embeds": hs_embed,
                "attention_mask": None,
                "cache": None,
                "position_ids": pos_ids,
            }
            masks = {
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "full_attention": create_causal_mask(**mask_kwargs),
            }

            hs_for_global = None
            for layer_tag, ltype, layer in (
                (f"L{sliding_idx}_sliding", "sliding_attention", sliding_layer),
                (f"L{global_idx}_global", "full_attention", global_layer),
            ):
                hs = hs_embed if ltype == "sliding_attention" else hs_for_global
                pe = rotary(hs, pos_ids, ltype)
                cos, sin = pe
                mask = masks[ltype]
                attn = layer.self_attn
                rot_half = gemma4_rot_half(attn)
                hidden_size = text_cfg.hidden_size
                eps_in = layer.input_layernorm.eps
                eps_pre = layer.post_attention_layernorm.eps
                eps_post = layer.post_feedforward_layernorm.eps
                if not logged_dtypes:
                    lines.insert(
                        1,
                        (
                            f"dtypes: hs={hs.dtype} cos={cos.dtype} sin={sin.dtype} "
                            f"q_norm.w={attn.q_norm.weight.dtype} router.scale={layer.router.scale.dtype} "
                            f"layer_scalar={layer.layer_scalar.dtype}"
                        ),
                    )
                    logged_dtypes = True

                case_key = f"{layer_tag}_{shape_tag}"
                metrics: dict[str, object] = {}

                # 1. input_layernorm (compare against actual installed HF module)
                h_in_u = layer.input_layernorm(hs)
                h_in_f = gemma4_rmsnorm(hs, layer.input_layernorm.weight, eps_in)
                metrics["input_layernorm"] = _pair_err(h_in_f, h_in_u)

                # 2. Q/K/V norm + RoPE (actual HF q_norm/k_norm/v_norm + apply_rotary_pos_emb)
                hidden_shape = (*hs.shape[:-1], -1, attn.head_dim)
                raw_q = attn.q_proj(h_in_u).view(hidden_shape)
                q_u = mg.apply_rotary_pos_emb(attn.q_norm(raw_q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                q_f = gemma4_qk_norm_rope(raw_q, attn.q_norm.weight, cos, sin, attn.q_norm.eps, rot_half)
                metrics["attn_q_rope"] = _pair_err(q_f, q_u)

                raw_k = attn.k_proj(h_in_u).view(hidden_shape)
                k_u = mg.apply_rotary_pos_emb(attn.k_norm(raw_k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                if attn.v_proj is None:
                    v_u = attn.v_norm(raw_k).transpose(1, 2)
                    k_f, v_f = gemma4_keqv_norm_rope(raw_k, attn.k_norm.weight, cos, sin, attn.k_norm.eps, rot_half)
                else:
                    raw_v = attn.v_proj(h_in_u).view(hidden_shape)
                    v_u = attn.v_norm(raw_v).transpose(1, 2)
                    k_f = gemma4_qk_norm_rope(raw_k, attn.k_norm.weight, cos, sin, attn.k_norm.eps, rot_half)
                    v_f = gemma4_v_norm_transpose(raw_v, attn.v_norm.eps)
                metrics["attn_k_rope"] = _pair_err(k_f, k_u)
                metrics["attn_v_norm"] = _pair_err(v_f, v_u)
                del raw_q, raw_k, q_u, q_f, k_u, k_f, v_u, v_f

                # 3. Full attention module
                attn_u, _ = UPSTREAM_ATTENTION_FORWARD(attn, h_in_u, pe, mask, {})
                attn_f, _ = _fused_attention_body(attn, h_in_u, pe, mask, {})
                metrics["self_attn"] = _pair_err(attn_f, attn_u)

                # 4. Post-attn split + pre-FFN norms (actual HF modules)
                res2_u = hs + layer.post_attention_layernorm(attn_u)
                h_mlp_u = layer.pre_feedforward_layernorm(res2_u)
                res2_u_flat = res2_u.reshape(-1, hidden_size)
                h_moe_u = layer.pre_feedforward_layernorm_2(res2_u_flat)
                h_r_u = layer.router.norm(res2_u_flat) * layer.router.scale * layer.router.scalar_root_size

                res2_f, h_mlp_f, h_moe_f, h_r_f = gemma4_post_attn_split_pre_ffn(
                    hs,
                    attn_u,
                    layer.post_attention_layernorm.weight,
                    layer.pre_feedforward_layernorm.weight,
                    layer.pre_feedforward_layernorm_2.weight,
                    layer.router.scale,
                    layer.router.scalar_root_size,
                    eps_pre,
                )
                metrics["post_attn_res2"] = _pair_err(res2_f, res2_u)
                metrics["pre_ffn_mlp"] = _pair_err(h_mlp_f, h_mlp_u)
                metrics["pre_ffn_moe"] = _pair_err(h_moe_f, h_moe_u)
                metrics["pre_ffn_router"] = _pair_err(h_r_f, h_r_u)

                # 5. Router logits, probs, weights, and top-k index flip rate
                logits_u = layer.router.proj(h_r_u)
                logits_f = layer.router.proj(h_r_f)
                probs_u, w_u, idx_u = UPSTREAM_ROUTER_FORWARD(layer.router, res2_u_flat)
                probs_f, w_f, idx_f = gemma4_router_topk_scale(
                    logits_f, layer.router.per_expert_scale, text_cfg.top_k_experts
                )
                metrics["router_logits"] = _pair_err(logits_f, logits_u)
                metrics["router_probs"] = _pair_err(probs_f, probs_u)
                metrics["router_weights"] = _pair_err(w_f, w_u)
                _, exact_flip, set_flip = _topk_flip_stats(idx_f, idx_u)
                metrics["router_topk_exact_flip_rate"] = exact_flip
                metrics["router_topk_set_flip_rate"] = set_flip

                # 6. Post-FFN sandwich (on identical mlp_out & moe_out via actual HF modules)
                mlp_out = layer.mlp(h_mlp_u)
                moe_out = layer.experts(h_moe_u, idx_u, w_u).reshape(res2_u.shape)
                h1_u = layer.post_feedforward_layernorm_1(mlp_out)
                h2_u = layer.post_feedforward_layernorm_2(moe_out)
                hp_u = layer.post_feedforward_layernorm(h1_u + h2_u)
                sand_u = res2_u + hp_u
                sand_u *= layer.layer_scalar
                sand_f = gemma4_post_ffn_sandwich(
                    res2_u,
                    mlp_out,
                    moe_out,
                    layer.post_feedforward_layernorm_1.weight,
                    layer.post_feedforward_layernorm_2.weight,
                    layer.post_feedforward_layernorm.weight,
                    layer.layer_scalar,
                    eps_post,
                )
                metrics["post_ffn_sandwich"] = _pair_err(sand_f, sand_u)
                del mlp_out, moe_out, h1_u, h2_u, hp_u, sand_u, sand_f

                # 7. End-to-end decoder layer: all-off reference, all-on, per-knob ablations, and stock floor.
                with _env_overrides(
                    HALO_GEMMA4_FUSED_ROPE="0", HALO_GEMMA4_FUSED_ROUTER="0", HALO_GEMMA4_FUSED_NORMS="0"
                ):
                    out_u, idx_full_u, _ = _run_decoder_layer_capture_idx(layer, hs, pe, mask, pos_ids)

                with _env_overrides(
                    HALO_GEMMA4_FUSED_ROPE="1", HALO_GEMMA4_FUSED_ROUTER="1", HALO_GEMMA4_FUSED_NORMS="1"
                ):
                    norm_fb = _decoder_norms_unfusable_reason(layer, hs)
                    if norm_fb is not None:
                        failures.append(f"{case_key}: decoder norms unexpectedly fell back: {norm_fb}")
                    attn_fb = _attention_unfusable_reason(attn, h_in_u, pe)
                    if attn_fb is not None:
                        failures.append(f"{case_key}: attention RoPE unexpectedly fell back: {attn_fb}")
                    out_f, idx_full_f, _ = _run_decoder_layer_capture_idx(layer, hs, pe, mask, pos_ids)

                all_on_stats = _full_layer_variant_metrics(out_f, idx_full_f, out_u, idx_full_u)
                metrics["full_decoder_layer"] = all_on_stats["all"]
                metrics["full_layer_variants"] = {"all_on": all_on_stats}
                layer_lines.append(_format_full_layer_variant_line(case_key, "all_on", all_on_stats))
                del out_f, idx_full_f

                # Per-knob ablations against all-off (anti-vacuity guard confirms the enabled knob stayed fused).
                ablation_specs = (
                    (
                        "rope_only",
                        {
                            "HALO_GEMMA4_FUSED_ROPE": "1",
                            "HALO_GEMMA4_FUSED_ROUTER": "0",
                            "HALO_GEMMA4_FUSED_NORMS": "0",
                        },
                    ),
                    (
                        "norms_only",
                        {
                            "HALO_GEMMA4_FUSED_ROPE": "0",
                            "HALO_GEMMA4_FUSED_ROUTER": "0",
                            "HALO_GEMMA4_FUSED_NORMS": "1",
                        },
                    ),
                    (
                        "router_only",
                        {
                            "HALO_GEMMA4_FUSED_ROPE": "0",
                            "HALO_GEMMA4_FUSED_ROUTER": "1",
                            "HALO_GEMMA4_FUSED_NORMS": "0",
                        },
                    ),
                )
                for variant_name, env_map in ablation_specs:
                    with _env_overrides(**env_map):
                        if variant_name == "rope_only":
                            fb = _attention_unfusable_reason(attn, h_in_u, pe)
                        elif variant_name == "norms_only":
                            fb = _decoder_norms_unfusable_reason(layer, hs)
                        else:
                            fb = _router_unfusable_reason(layer.router, res2_u_flat)
                        if fb is not None:
                            failures.append(f"{case_key}.{variant_name}: unexpectedly fell back: {fb}")
                        out_v, idx_v, _ = _run_decoder_layer_capture_idx(layer, hs, pe, mask, pos_ids)
                    v_stats = _full_layer_variant_metrics(out_v, idx_v, out_u, idx_full_u)
                    metrics["full_layer_variants"][variant_name] = v_stats
                    layer_lines.append(_format_full_layer_variant_line(case_key, variant_name, v_stats))
                    del out_v, idx_v

                # Stock floor: all-off layer with seeded Gaussian noise on self_attn output matching measured self_attn fro_rel.
                floor_seed = 1700 + seq_len + batch + (1 if ltype == "full_attention" else 0)
                with _env_overrides(
                    HALO_GEMMA4_FUSED_ROPE="0", HALO_GEMMA4_FUSED_ROUTER="0", HALO_GEMMA4_FUSED_NORMS="0"
                ):
                    out_fl, idx_fl, floor_attn_rel = _run_decoder_layer_capture_idx(
                        layer,
                        hs,
                        pe,
                        mask,
                        pos_ids,
                        attn_noise_rel=metrics["self_attn"]["fro_rel"],
                        noise_seed=floor_seed,
                    )
                floor_stats = _full_layer_variant_metrics(
                    out_fl, idx_fl, out_u, idx_full_u, noise_note=f"attn_rel={floor_attn_rel:.3e}"
                )
                metrics["full_layer_variants"]["stock_floor"] = floor_stats
                layer_lines.append(_format_full_layer_variant_line(case_key, "stock_floor", floor_stats))
                del out_fl, idx_fl

                # Norms floor (print-only): all-off with seeded Gaussian noise on input_layernorm matching measured fro_rel.
                norms_floor_seed = 2700 + seq_len + batch + (1 if ltype == "full_attention" else 0)
                with _env_overrides(
                    HALO_GEMMA4_FUSED_ROPE="0", HALO_GEMMA4_FUSED_ROUTER="0", HALO_GEMMA4_FUSED_NORMS="0"
                ):
                    out_nf, idx_nf, norms_floor_rel = _run_decoder_layer_capture_idx(
                        layer,
                        hs,
                        pe,
                        mask,
                        pos_ids,
                        input_norm_noise_rel=metrics["input_layernorm"]["fro_rel"],
                        noise_seed=norms_floor_seed,
                    )
                norms_floor_stats = _full_layer_variant_metrics(
                    out_nf, idx_nf, out_u, idx_full_u, noise_note=f"in_norm_rel={norms_floor_rel:.3e}"
                )
                metrics["full_layer_variants"]["norms_floor"] = norms_floor_stats
                layer_lines.append(_format_full_layer_variant_line(case_key, "norms_floor", norms_floor_stats))
                del out_nf, idx_nf

                if ltype == "sliding_attention":
                    hs_for_global = out_u.detach()

                report[case_key] = metrics
                for sub_name, sub_val in metrics.items():
                    if isinstance(sub_val, dict) and "max_abs" in sub_val and "fro_rel" in sub_val:
                        lines.append(
                            f"{case_key:30s} | {sub_name:20s} | {sub_val['max_abs']:10.3e} | {sub_val['fro_rel']:10.3e}"
                        )
                lines.append(
                    f"{case_key:30s} | {'router_topk_flips':20s} | exact={exact_flip:7.3%} | set={set_flip:7.3%}"
                )

                for sub_name in (
                    "input_layernorm",
                    "attn_q_rope",
                    "attn_k_rope",
                    "attn_v_norm",
                    "self_attn",
                    "post_attn_res2",
                    "pre_ffn_mlp",
                    "pre_ffn_moe",
                    "pre_ffn_router",
                    "router_logits",
                    "router_probs",
                    "router_weights",
                    "post_ffn_sandwich",
                ):
                    rel = metrics[sub_name]["fro_rel"]
                    if rel > 2e-3:
                        failures.append(f"{case_key}.{sub_name}: fro_rel={rel:.3e} > 2.0e-3")
                if set_flip > 0.01:
                    failures.append(f"{case_key}: router top-k set flip rate {set_flip:.3%} > 1.0%")
                # Stock plus noise sized to the attention difference exceeds the old 5e-3 all-token bound via MoE route flips.
                all_m = all_on_stats["matched"]
                floor_m = floor_stats["matched"]
                if all_m["max_abs"] > floor_m["max_abs"]:
                    failures.append(
                        f"{case_key}.all_on matched max_abs={all_m['max_abs']:.3e} > "
                        f"stock_floor={floor_m['max_abs']:.3e}"
                    )
                if all_m["fro_rel"] > 1.5 * floor_m["fro_rel"]:
                    failures.append(
                        f"{case_key}.all_on matched fro_rel={all_m['fro_rel']:.3e} > "
                        f"1.5x stock_floor={1.5 * floor_m['fro_rel']:.3e}"
                    )
                if all_on_stats["set_flip"] > 0.01:
                    failures.append(
                        f"{case_key}.all_on end-to-end set flip rate {all_on_stats['set_flip']:.3%} > 1.0%"
                    )
                router_stats = metrics["full_layer_variants"]["router_only"]
                if router_stats["matched"]["fro_rel"] > 1e-4:
                    failures.append(
                        f"{case_key}.router_only matched fro_rel={router_stats['matched']['fro_rel']:.3e} > 1.0e-4"
                    )
                if router_stats["all"]["fro_rel"] > 1e-3 or router_stats["set_flip"] > 1e-3:
                    failures.append(
                        f"{case_key}.router_only all fro_rel={router_stats['all']['fro_rel']:.3e} "
                        f"(set_flip={router_stats['set_flip']:.3%}) exceeds 1.0e-3 / 0.1%"
                    )

                del h_in_u, h_in_f, attn_u, attn_f, res2_u, h_mlp_u, h_moe_u, h_r_u, res2_f, h_mlp_f, h_moe_f, h_r_f
                del logits_u, logits_f, probs_u, w_u, idx_u, probs_f, w_f, idx_f, out_u, idx_full_u
                torch.cuda.empty_cache()

            del hs_embed, hs_for_global, masks
            torch.cuda.empty_cache()

    lines.append("-" * 80)
    layer_lines.append("-" * 136)
    print("\n".join(lines), flush=True)
    print("\n".join(layer_lines), flush=True)
    del sliding_layer, global_layer, rotary
    torch.cuda.empty_cache()
    assert not failures, "Real Gemma-4-26B-A4B parity failures:\n  " + "\n  ".join(failures)
    return report


def test_real_gemma4_26b_layers_fused_vs_upstream() -> None:
    _eval_real_gemma4_26b_layers_fused_vs_upstream()


def _time_cuda_ms(fn, *, warmups: int = 3, iters: int = 10) -> float:
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def benchmark_16k_timings() -> dict[str, dict[str, float]]:
    """Print-only 16k bf16 timing table (3 warmups, 10 iters, torch.cuda.Event); never asserts or fails."""
    dtype = torch.bfloat16
    root_s = HIDDEN_SIZE**-0.5
    results: dict[str, dict[str, float]] = {}
    lines = [
        "\n=== Gemma-4 16k bf16 Kernel Timing (3 warmups, 10 iters, ms/call) ===",
        f"{'Kernel':42s} | {'Layers':>6s} | {'Fwd Eager':>9s} | {'Fwd Fused':>9s} | {'F+B Eager':>9s} | {'F+B Fused':>9s} | {'Speedup':>7s} | {'Save/step':>9s}",
        "-" * 118,
    ]
    total_eager_step = 0.0
    total_fused_step = 0.0

    def _bench_pair(name: str, layers: int, make_eager, make_fused):
        nonlocal total_eager_step, total_fused_step
        with torch.no_grad():
            fwd_e = _time_cuda_ms(lambda: make_eager(bwd=False))
            fwd_f = _time_cuda_ms(lambda: make_fused(bwd=False))
        fb_e = _time_cuda_ms(lambda: make_eager(bwd=True))
        fb_f = _time_cuda_ms(lambda: make_fused(bwd=True))
        speedup = fb_e / max(fb_f, 1e-6)
        save_ms = (fb_e - fb_f) * layers
        total_eager_step += fb_e * layers
        total_fused_step += fb_f * layers
        results[name] = {
            "layers": layers,
            "fwd_eager_ms": fwd_e,
            "fwd_fused_ms": fwd_f,
            "fb_eager_ms": fb_e,
            "fb_fused_ms": fb_f,
            "speedup": speedup,
            "save_step_ms": save_ms,
        }
        lines.append(
            f"{name:42s} | {layers:6d} | {fwd_e:9.3f} | {fwd_f:9.3f} | {fb_e:9.3f} | {fb_f:9.3f} | {speedup:6.2f}x | {save_ms:+8.2f}ms"
        )
        torch.cuda.empty_cache()

    # 1. RoPE + QK/V norms
    for tag, layers, h, d, rot_half in (
        ("qk_norm_rope sliding Q [1,16k,16,256]", 25, 16, 256, 128),
        ("qk_norm_rope sliding K [1,16k,8,256]", 25, 8, 256, 128),
        ("qk_norm_rope global Q  [1,16k,16,512]", 5, 16, 512, 64),
    ):
        x = torch.randn(1, SEQ_LEN, h, d, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.ones(d, device="cuda", dtype=dtype, requires_grad=True)
        cos, sin = _make_cos_sin(1, SEQ_LEN, d, rot_half, dtype, seed=700 + h + d)
        g = torch.randn(1, h, SEQ_LEN, d, device="cuda", dtype=dtype)

        def _e(bwd: bool, x=x, w=w, cos=cos, sin=sin, g=g, d=d):
            y = mg.apply_rotary_pos_emb(F.rms_norm(x, (d,), w, EPS), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            if bwd:
                torch.autograd.grad(y, (x, w), g)

        def _f(bwd: bool, x=x, w=w, cos=cos, sin=sin, g=g, rot_half=rot_half):
            y = gemma4_qk_norm_rope(x, w, cos, sin, EPS, rot_half)
            if bwd:
                torch.autograd.grad(y, (x, w), g)

        _bench_pair(tag, layers, _e, _f)

    # 2. Global k_eq_v [1, 16k, 2, 512]
    xk = torch.randn(1, SEQ_LEN, 2, 512, device="cuda", dtype=dtype, requires_grad=True)
    wk = torch.ones(512, device="cuda", dtype=dtype, requires_grad=True)
    cos_g, sin_g = _make_cos_sin(1, SEQ_LEN, 512, 64, dtype, seed=750)
    gk = torch.randn(1, 2, SEQ_LEN, 512, device="cuda", dtype=dtype)
    gv = torch.randn(1, 2, SEQ_LEN, 512, device="cuda", dtype=dtype)

    def _keqv_e(bwd: bool):
        k = mg.apply_rotary_pos_emb(F.rms_norm(xk, (512,), wk, EPS), cos_g, sin_g, unsqueeze_dim=2).transpose(1, 2)
        v = F.rms_norm(xk, (512,), None, EPS).transpose(1, 2)
        if bwd:
            torch.autograd.grad((k, v), (xk, wk), (gk, gv))

    def _keqv_f(bwd: bool):
        k, v = gemma4_keqv_norm_rope(xk, wk, cos_g, sin_g, EPS, 64)
        if bwd:
            torch.autograd.grad((k, v), (xk, wk), (gk, gv))

    _bench_pair("keqv_norm_rope global KV [1,16k,2,512]", 5, _keqv_e, _keqv_f)

    # 3. Sliding V norm + transpose [1, 16k, 8, 256]
    xv = torch.randn(1, SEQ_LEN, 8, 256, device="cuda", dtype=dtype, requires_grad=True)
    gv_s = torch.randn(1, 8, SEQ_LEN, 256, device="cuda", dtype=dtype)

    def _v_e(bwd: bool):
        v = F.rms_norm(xv, (256,), None, EPS).transpose(1, 2)
        if bwd:
            torch.autograd.grad(v, (xv,), gv_s)

    def _v_f(bwd: bool):
        v = gemma4_v_norm_transpose(xv, EPS)
        if bwd:
            torch.autograd.grad(v, (xv,), gv_s)

    _bench_pair("v_norm_transpose sliding V [1,16k,8,256]", 25, _v_e, _v_f)

    # 4. Router [16k, 2816] -> [16k, 128] top-8
    xr = torch.randn(SEQ_LEN, HIDDEN_SIZE, device="cuda", dtype=dtype, requires_grad=True)
    sr = torch.ones(HIDDEN_SIZE, device="cuda", dtype=dtype, requires_grad=True)
    pwr = (0.02 * torch.randn(NUM_EXPERTS, HIDDEN_SIZE, device="cuda", dtype=dtype)).detach().requires_grad_(True)
    pesr = torch.ones(NUM_EXPERTS, device="cuda", dtype=dtype, requires_grad=True)
    gwr = torch.randn(SEQ_LEN, TOP_K, device="cuda", dtype=torch.float32)

    def _router_e(bwd: bool):
        xs = F.rms_norm(xr, (HIDDEN_SIZE,), None, EPS) * sr * root_s
        probs = F.softmax(F.linear(xs, pwr), dim=-1, dtype=torch.float32)
        tk_v, tk_i = torch.topk(probs, k=TOP_K, dim=-1)
        w_out = (tk_v / tk_v.sum(dim=-1, keepdim=True)) * pesr[tk_i]
        if bwd:
            torch.autograd.grad(w_out, (xr, sr, pwr, pesr), gwr)

    def _router_f(bwd: bool):
        xs = gemma4_router_norm_scale(xr, sr, root_s, EPS)
        _, w_out, _ = gemma4_router_topk_scale(F.linear(xs, pwr), pesr, TOP_K)
        if bwd:
            torch.autograd.grad(w_out, (xr, sr, pwr, pesr), gwr)

    _bench_pair("router full [16k,2816]->[16k,128] top-8", 30, _router_e, _router_f)

    # 5. Sandwich norms [1, 16k, 2816]
    res = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, device="cuda", dtype=dtype, requires_grad=True)
    attn = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, device="cuda", dtype=dtype, requires_grad=True)
    mlp = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, device="cuda", dtype=dtype, requires_grad=True)
    moe = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, device="cuda", dtype=dtype, requires_grad=True)
    ws = [torch.ones(HIDDEN_SIZE, device="cuda", dtype=dtype, requires_grad=True) for _ in range(8)]
    lscale = torch.ones(1, device="cuda", dtype=dtype)
    gd = torch.randn(1, SEQ_LEN, HIDDEN_SIZE, device="cuda", dtype=dtype)
    gd_flat = gd.reshape(-1, HIDDEN_SIZE)

    def _rms_e(bwd: bool):
        y = F.rms_norm(res, (HIDDEN_SIZE,), ws[0], EPS)
        if bwd:
            torch.autograd.grad(y, (res, ws[0]), gd)

    def _rms_f(bwd: bool):
        y = gemma4_rmsnorm(res, ws[0], EPS)
        if bwd:
            torch.autograd.grad(y, (res, ws[0]), gd)

    _bench_pair("gemma4_rmsnorm [1,16k,2816]", 30, _rms_e, _rms_f)

    def _split_e(bwd: bool):
        r2 = res + F.rms_norm(attn, (HIDDEN_SIZE,), ws[1], EPS)
        hm = F.rms_norm(r2, (HIDDEN_SIZE,), ws[2], EPS)
        r2_f = r2.reshape(-1, HIDDEN_SIZE)
        he = F.rms_norm(r2_f, (HIDDEN_SIZE,), ws[3], EPS)
        hr = F.rms_norm(r2_f, (HIDDEN_SIZE,), None, EPS) * ws[4] * root_s
        if bwd:
            torch.autograd.grad((r2, hm, he, hr), (res, attn, ws[1], ws[2], ws[3], ws[4]), (gd, gd, gd_flat, gd_flat))

    def _split_f(bwd: bool):
        r2, hm, he, hr = gemma4_post_attn_split_pre_ffn(res, attn, ws[1], ws[2], ws[3], ws[4], root_s, EPS)
        if bwd:
            torch.autograd.grad((r2, hm, he, hr), (res, attn, ws[1], ws[2], ws[3], ws[4]), (gd, gd, gd_flat, gd_flat))

    _bench_pair("post_attn_split_pre_ffn [1,16k,2816]", 30, _split_e, _split_f)

    def _sand_e(bwd: bool):
        h1 = F.rms_norm(mlp, (HIDDEN_SIZE,), ws[5], EPS)
        h2 = F.rms_norm(moe, (HIDDEN_SIZE,), ws[6], EPS)
        hp = F.rms_norm(h1 + h2, (HIDDEN_SIZE,), ws[7], EPS)
        out = (res + hp) * lscale
        if bwd:
            torch.autograd.grad(out, (res, mlp, moe, ws[5], ws[6], ws[7]), gd)

    def _sand_f(bwd: bool):
        out = gemma4_post_ffn_sandwich(res, mlp, moe, ws[5], ws[6], ws[7], lscale, EPS)
        if bwd:
            torch.autograd.grad(out, (res, mlp, moe, ws[5], ws[6], ws[7]), gd)

    _bench_pair("post_ffn_sandwich [1,16k,2816]", 30, _sand_e, _sand_f)

    lines.append("-" * 118)
    lines.append(
        f"Projected 30-layer non-attention total: eager={total_eager_step:.1f} ms -> fused={total_fused_step:.1f} ms "
        f"(save={total_eager_step - total_fused_step:+.1f} ms/step, {total_eager_step / max(total_fused_step, 1e-6):.2f}x)"
    )
    print("\n".join(lines), flush=True)
    return results


@gpu_test_main(exact_world_size=1, prefix="gemma4_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    real_metrics: dict[str, dict] = {}
    record_check(checks, "qk_norm_rope_16k_parity", test_qk_norm_rope_parity_and_repeatability)
    record_check(checks, "keqv_and_vnorm_16k_parity", test_keqv_and_vnorm_parity_and_repeatability)
    record_check(checks, "router_16k_parity", test_router_parity_and_repeatability)
    record_check(checks, "sandwich_norms_16k_parity", test_sandwich_norms_parity_and_repeatability)
    record_check(checks, "warmup_zero_mid_run_compiles", test_warmup_leaves_zero_mid_run_compiles)

    def _run_real_layers() -> None:
        real_metrics.update(_eval_real_gemma4_26b_layers_fused_vs_upstream())

    record_check(checks, "real_gemma4_26b_layers_fused_vs_upstream", _run_real_layers)
    timings = benchmark_16k_timings()
    return {"checks": checks, "metrics": {"real_26b_layers": real_metrics, "timings": timings}}


if __name__ == "__main__":
    run()
