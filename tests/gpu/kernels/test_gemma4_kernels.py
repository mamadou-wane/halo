#!/usr/bin/env python
"""B300 / CUDA verification for Gemma 4's fused QK-norm/proportional-RoPE, router, sandwich-norm, and overlap stack.

Checks at real 16k Gemma-4-26B-A4B shapes (bf16 and fp32, forward and backward):
- Parity against both an fp64 reference and the stock eager ops, plus bitwise repeatability (``torch.equal``).
- Single-GPU side-stream overlap correctness (slow MLP on a side stream, plain and FSDP2) vs serial execution.
- Zero mid-run Triton compiles after ``finalize_loaded_model`` warm-up.
- Print-only 16k bf16 timing table (3 warmups, 10 iters, ``torch.cuda.Event``) comparing fused vs stock eager.
"""

from __future__ import annotations

import contextlib
import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as mg
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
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
from halo.models.families.gemma4 import _can_overlap_mlp_ep, apply_gemma4_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

SEQ_LEN = 16384
HIDDEN_SIZE = 2816
NUM_EXPERTS = 128
TOP_K = 8
EPS = 1e-6

FWD_TOL = {torch.float32: 1e-5, torch.bfloat16: 5e-3}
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
    )
    for dtype in (torch.float32, torch.bfloat16):
        fwd_tol, bwd_tol = FWD_TOL[dtype], BWD_TOL[dtype]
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
            _assert_close(f"{tag}[{dtype}].vs_eager.y", y, ye, fwd_tol)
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
        fwd_tol, bwd_tol = FWD_TOL[dtype], BWD_TOL[dtype]

        # 1. gemma4_keqv_norm_rope [1, 16384, 2, 512] rot=64
        gen = torch.Generator(device="cuda").manual_seed(301)
        x0 = torch.randn(1, SEQ_LEN, 2, 512, generator=gen, device="cuda", dtype=dtype)
        w0 = (1.0 + 0.2 * torch.randn(512, generator=gen, device="cuda", dtype=dtype)).detach()
        cos, sin = _make_cos_sin(1, SEQ_LEN, 512, 64, dtype, seed=302)
        gk = torch.randn(1, 2, SEQ_LEN, 512, generator=gen, device="cuda", dtype=dtype)
        gv = torch.randn(1, 2, SEQ_LEN, 512, generator=gen, device="cuda", dtype=dtype)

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
        _assert_close(f"keqv[{dtype}].vs_eager.k", ko, ke, fwd_tol)
        _assert_close(f"keqv[{dtype}].vs_eager.v", vo, ve, fwd_tol)
        _assert_close(f"keqv[{dtype}].vs_eager.dx", dx, dxe, bwd_tol)
        _assert_close(f"keqv[{dtype}].vs_eager.dw", dw, dwe, bwd_tol)

        x64 = x0.double().requires_grad_(True)
        w64 = w0.double().requires_grad_(True)
        k64 = _fp64_rope(_fp64_rms_norm(x64, w64, EPS), cos.double(), sin.double()).transpose(1, 2)
        v64 = _fp64_rms_norm(x64, None, EPS).transpose(1, 2)
        dx64, dw64 = torch.autograd.grad((k64, v64), (x64, w64), (gk.double(), gv.double()))
        _assert_close(f"keqv[{dtype}].vs_fp64.k", ko, k64, fwd_tol)
        _assert_close(f"keqv[{dtype}].vs_fp64.v", vo, v64, fwd_tol)
        _assert_close(f"keqv[{dtype}].vs_fp64.dx", dx, dx64, bwd_tol)
        _assert_close(f"keqv[{dtype}].vs_fp64.dw", dw, dw64, bwd_tol)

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
        _assert_close(f"vnorm[{dtype}].vs_eager.v", yv, yve, fwd_tol)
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

        # In fp32, any full-router index tie flip vs eager must occur only on near-tied top-8/top-9 rows.
        if dtype == torch.float32 and not torch.equal(idx, idx_e):
            diff_rows = (idx != idx_e).any(dim=-1)
            top9 = torch.topk(probs_e, k=TOP_K + 1, dim=-1).values
            margins = top9[:, TOP_K - 1] - top9[:, TOP_K]
            assert (margins[diff_rows] < 1e-5).all(), (
                f"full router fp32 index mismatch on non-tied row (max margin={margins[diff_rows].max().item():.2e})"
            )
            assert diff_rows.float().mean().item() < 1e-3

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


class _GpuSleepIdentity(torch.autograd.Function):
    """Identity delaying the executing CUDA stream in both forward and backward to expose stream-sync races."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cycles: int) -> torch.Tensor:
        torch.cuda._sleep(cycles)
        ctx.cycles = cycles
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        torch.cuda._sleep(ctx.cycles)
        return grad, None


class _SlowMLPWrapper(nn.Module):
    def __init__(self, mlp: nn.Module, cycles: int = 40_000_000):
        super().__init__()
        self.mlp = mlp
        self.cycles = cycles

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.mlp(x)
        return _GpuSleepIdentity.apply(out, self.cycles)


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
    return cfg


def test_side_stream_overlap_correctness_plain_and_fsdp2() -> None:
    apply_gemma4_patches()
    cfg = _tiny_gemma4_moe_config()
    rotary = mg.Gemma4TextRotaryEmbedding(cfg).cuda()
    pos_ids = torch.arange(32, device="cuda").unsqueeze(0).expand(2, 32)

    def _run_layer(layer: nn.Module, hs0: torch.Tensor, cotangent: torch.Tensor, *, fused_norms: str, overlap: str):
        layer.zero_grad()
        hs = hs0.detach().clone().requires_grad_(True)
        pe = rotary(hs, pos_ids, "full_attention")
        with _env_overrides(
            HALO_GEMMA4_FUSED_ROPE="1",
            HALO_GEMMA4_FUSED_ROUTER="1",
            HALO_GEMMA4_FUSED_NORMS=fused_norms,
            HALO_GEMMA4_MLP_EP_OVERLAP=overlap,
        ):
            out = layer(hs, shared_kv_states={}, position_embeddings=pe, position_ids=pos_ids)
        out.backward(cotangent)
        torch.cuda.synchronize()
        grads = {
            name: (p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad).detach().clone()
            for name, p in layer.named_parameters()
            if p.grad is not None
        }
        return out.detach().clone(), hs.grad.detach().clone(), grads

    # 1. Plain single-GPU check (fp32 + bf16, fused norms both on and off) with forced slow side-stream MLP.
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(601)
        base_layer = mg.Gemma4TextDecoderLayer(cfg, layer_idx=1).cuda().to(dtype)
        with torch.no_grad():
            base_layer.layer_scalar.fill_(0.9)
            base_layer.router.scale.add_(0.1 * torch.randn_like(base_layer.router.scale))
            base_layer.router.per_expert_scale.add_(0.15 * torch.randn_like(base_layer.router.per_expert_scale))
        base_layer.mlp = _SlowMLPWrapper(base_layer.mlp, cycles=40_000_000)

        hs0 = torch.randn(2, 32, cfg.hidden_size, device="cuda", dtype=dtype)
        cot = torch.randn_like(hs0)

        # Gate checks: off without ep_size > 1, off when requires_grad=False (Layer 0 / LoRA), off in eval/no_grad.
        hs_grad = hs0.detach().clone().requires_grad_(True)
        with _env_overrides(HALO_GEMMA4_MLP_EP_OVERLAP="1"):
            assert _can_overlap_mlp_ep(base_layer, hs_grad) is False, "overlap must require ep_size > 1"
            base_layer.experts.ep_size = 2
            assert _can_overlap_mlp_ep(base_layer, hs0) is False, (
                "overlap must stay off when hidden_states has no grad"
            )
            assert _can_overlap_mlp_ep(base_layer, hs_grad) is True, "overlap must activate when ep_size > 1"
            base_layer.eval()
            assert _can_overlap_mlp_ep(base_layer, hs_grad) is False, "overlap must stay off in eval()"
            base_layer.train()
            with torch.no_grad():
                assert _can_overlap_mlp_ep(base_layer, hs_grad) is False, "overlap must stay off under no_grad()"

        ov_tol = 1e-5 if dtype == torch.float32 else 5e-3
        for fused_norms in ("1", "0"):
            serial_out, serial_dx, serial_grads = _run_layer(
                copy.deepcopy(base_layer), hs0, cot, fused_norms=fused_norms, overlap="0"
            )
            ov_out, ov_dx, ov_grads = _run_layer(
                copy.deepcopy(base_layer), hs0, cot, fused_norms=fused_norms, overlap="1"
            )
            _assert_close(f"overlap[{dtype}, norms={fused_norms}].out", ov_out, serial_out, ov_tol)
            _assert_close(f"overlap[{dtype}, norms={fused_norms}].dx", ov_dx, serial_dx, ov_tol)
            assert ov_grads.keys() == serial_grads.keys()
            for name, g_ref in serial_grads.items():
                if g_ref.norm().item() > 0:
                    _assert_close(f"overlap[{dtype}, norms={fused_norms}].grad[{name}]", ov_grads[name], g_ref, ov_tol)
                else:
                    assert ov_grads[name].norm().item() == 0.0

    # 2. Single-GPU FSDP2 check (reshard_after_forward False and True) verifying backward sync before FSDP2 hooks.
    torch.manual_seed(602)
    fp32_layer = mg.Gemma4TextDecoderLayer(cfg, layer_idx=1).cuda().float()
    fp32_layer.mlp = _SlowMLPWrapper(fp32_layer.mlp, cycles=40_000_000)
    fp32_layer.experts.ep_size = 2
    hs_f = torch.randn(2, 32, cfg.hidden_size, device="cuda", dtype=torch.float32)
    cot_f = torch.randn_like(hs_f)
    ref_out, ref_dx, ref_grads = _run_layer(copy.deepcopy(fp32_layer), hs_f, cot_f, fused_norms="1", overlap="0")

    mesh = DeviceMesh("cuda", [0])
    for reshard in (False, True):
        sharded = copy.deepcopy(fp32_layer)
        fully_shard(sharded, mesh=mesh, reshard_after_forward=reshard)
        assert isinstance(sharded.mlp.mlp.gate_proj.weight, DTensor)
        sh_out, sh_dx, sh_grads = _run_layer(sharded, hs_f, cot_f, fused_norms="1", overlap="1")
        _assert_close(f"fsdp2_overlap[reshard={reshard}].out", sh_out, ref_out, 1e-5)
        _assert_close(f"fsdp2_overlap[reshard={reshard}].dx", sh_dx, ref_dx, 1e-5)
        assert sh_grads.keys() == ref_grads.keys()
        for name, g_ref in ref_grads.items():
            if g_ref.norm().item() > 0:
                _assert_close(f"fsdp2_overlap[reshard={reshard}].grad[{name}]", sh_grads[name], g_ref, 1e-5)
            else:
                assert sh_grads[name].norm().item() == 0.0


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _ALL_TRITON_KERNELS if device in fn.device_caches)


def test_warmup_leaves_zero_mid_run_compiles() -> None:
    apply_gemma4_patches()
    cfg = _tiny_gemma4_moe_config()
    cfg.dtype = torch.bfloat16
    model = mg.Gemma4TextModel(cfg).cuda().to(torch.bfloat16)

    for router_flag in ("1", "0"):
        for fn in _ALL_TRITON_KERNELS:
            fn.device_caches.clear()
        assert _compiled_binaries() == 0

        with _env_overrides(
            HALO_GEMMA4_FUSED_ROPE="1",
            HALO_GEMMA4_FUSED_ROUTER=router_flag,
            HALO_GEMMA4_FUSED_NORMS="1",
            HALO_GEMMA4_MLP_EP_OVERLAP="0",
        ):
            finalize_loaded_model(model)
            warm = _compiled_binaries()
            assert warm > 0, f"finalize_loaded_model warmed zero Gemma-4 Triton kernels (router={router_flag})"

            for freeze_norms in (False, True):
                for name, p in model.named_parameters():
                    p.requires_grad_(not (freeze_norms and ("norm" in name or "router" in name)))
                for seq in (1, 37, 64):
                    input_ids = torch.randint(0, 64, (1, seq), device="cuda")
                    out = model(input_ids=input_ids, use_cache=False).last_hidden_state
                    out.float().square().mean().backward()
                    model.zero_grad()

            for p in model.parameters():
                p.requires_grad_(True)

            after = _compiled_binaries()
            assert after == warm, (
                f"{after - warm} Triton binaries compiled mid-run after finalize_loaded_model (router={router_flag})"
            )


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
    record_check(checks, "qk_norm_rope_16k_parity", test_qk_norm_rope_parity_and_repeatability)
    record_check(checks, "keqv_and_vnorm_16k_parity", test_keqv_and_vnorm_parity_and_repeatability)
    record_check(checks, "router_16k_parity", test_router_parity_and_repeatability)
    record_check(checks, "sandwich_norms_16k_parity", test_sandwich_norms_parity_and_repeatability)
    record_check(checks, "side_stream_overlap_plain_and_fsdp2", test_side_stream_overlap_correctness_plain_and_fsdp2)
    record_check(checks, "warmup_zero_mid_run_compiles", test_warmup_leaves_zero_mid_run_compiles)
    timings = benchmark_16k_timings()
    return {"checks": checks, "metrics": {"timings": timings}}


if __name__ == "__main__":
    run()
