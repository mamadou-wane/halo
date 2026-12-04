#!/usr/bin/env python
"""CPU + Triton-interpreter numerical parity tests for Gemma 4's fused QK-norm/proportional-RoPE and MoE router kernels.

Runs in a fresh process with ``TRITON_INTERPRET=1`` set before importing Triton (since Triton reads that variable at
kernel definition time) and compares forward and backward against both fp64 references and stock transformers modules.
"""

from __future__ import annotations

import pytest

from tests.common.repo import probe_findings

_MARKER = "GEMMA4_KERNEL_FINDINGS:"

_ROPE_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from halo.kernels.gemma4_rope import (
    gemma4_keqv_norm_rope,
    gemma4_qk_norm_rope,
    gemma4_v_norm_transpose,
)
from halo.models.families.gemma4 import UPSTREAM_ATTENTION_FORWARD, _fused_attention_body

findings = []

def check_rel(label, got, ref, tol):
    err = (got.double() - ref.double()).norm().item() / max(ref.double().norm().item(), 1e-12)
    if err > tol:
        findings.append(f"{{label}}: rel_err={{err:.3e}} > {{tol:.1e}}")

torch.manual_seed(0)

# 1. Direct kernel parity vs fp64 (sliding D=256 rot=128, global D=512 rot=64, broadcast cos, mixed fp32 weight)
cases = [
    ("sliding_fp32", 2, 7, 4, 256, 128, torch.float32, torch.float32, False, 1e-5),
    ("sliding_bf16", 2, 7, 4, 256, 128, torch.bfloat16, torch.bfloat16, False, 1.5e-2),
    ("global_fp32", 2, 7, 2, 512, 64, torch.float32, torch.float32, False, 1e-5),
    ("global_bf16", 2, 7, 2, 512, 64, torch.bfloat16, torch.bfloat16, False, 1.5e-2),
    ("bcast_cos_bf16", 3, 5, 2, 512, 64, torch.bfloat16, torch.bfloat16, True, 1.5e-2),
    ("mixed_w_fp32", 2, 5, 2, 512, 64, torch.bfloat16, torch.float32, False, 1.5e-2),
]
eps = 1e-6
for name, b, s, h, d, rot_half, dtype, w_dtype, bcast_cos, tol in cases:
    x = torch.randn(b, s, h, d, dtype=dtype, requires_grad=True)
    w = (1.0 + 0.2 * torch.randn(d, dtype=w_dtype)).detach().requires_grad_(True)
    cb = 1 if bcast_cos else b
    freqs = torch.randn(cb, s, d // 2, dtype=torch.float32)
    if rot_half < d // 2:
        freqs[..., rot_half:] = 0.0
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)

    x64 = x.detach().double().requires_grad_(True)
    w64 = w.detach().double().requires_grad_(True)
    c64 = cos.double().unsqueeze(2)
    s64 = sin.double().unsqueeze(2)
    rstd64 = torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + eps)
    v_ref = (x64 * rstd64).transpose(1, 2)
    u64 = x64 * rstd64 * w64
    rot_u = torch.cat((-u64[..., d // 2 :], u64[..., : d // 2]), dim=-1)
    k_ref = (u64 * c64 + rot_u * s64).transpose(1, 2)

    gk = torch.randn_like(k_ref, dtype=dtype)
    gv = torch.randn_like(v_ref, dtype=dtype)

    y = gemma4_qk_norm_rope(x, w, cos, sin, eps, rot_half)
    if not y.is_contiguous():
        findings.append(f"{{name}}: qk output not contiguous")
    dx, dw = torch.autograd.grad(y, (x, w), gk)
    dx_r, dw_r = torch.autograd.grad(k_ref, (x64, w64), gk.double(), retain_graph=True)
    check_rel(f"{{name}}.qk.y", y, k_ref, tol)
    check_rel(f"{{name}}.qk.dx", dx, dx_r, tol)
    check_rel(f"{{name}}.qk.dw", dw, dw_r, tol)

    # Bitwise repeatability on deterministic reduction
    y_rep = gemma4_qk_norm_rope(x, w, cos, sin, eps, rot_half)
    dx_rep, dw_rep = torch.autograd.grad(y_rep, (x, w), gk)
    if not (torch.equal(y, y_rep) and torch.equal(dx, dx_rep) and torch.equal(dw, dw_rep)):
        findings.append(f"{{name}}: qk_norm_rope not bitwise repeatable")

    # Frozen weight path (COMPUTE_DW=False)
    w_frozen = w.detach().requires_grad_(False)
    y_f = gemma4_qk_norm_rope(x, w_frozen, cos, sin, eps, rot_half)
    (dx_f,) = torch.autograd.grad(y_f, (x,), gk)
    if not torch.equal(dx_f, dx):
        findings.append(f"{{name}}: frozen-weight dx differs from trained-weight dx")

    # Shared-KV k_eq_v kernel
    k_out, v_out = gemma4_keqv_norm_rope(x, w, cos, sin, eps, rot_half)
    dx_kv, dw_kv = torch.autograd.grad((k_out, v_out), (x, w), (gk, gv))
    dx_kv_r, dw_kv_r = torch.autograd.grad((k_ref, v_ref), (x64, w64), (gk.double(), gv.double()), retain_graph=True)
    check_rel(f"{{name}}.keqv.k", k_out, k_ref, tol)
    check_rel(f"{{name}}.keqv.v", v_out, v_ref, tol)
    check_rel(f"{{name}}.keqv.dx", dx_kv, dx_kv_r, tol)
    check_rel(f"{{name}}.keqv.dw", dw_kv, dw_kv_r, tol)

    # Weightless v_norm transpose kernel
    v_only = gemma4_v_norm_transpose(x, eps)
    (dx_v,) = torch.autograd.grad(v_only, (x,), gv)
    (dx_v_r,) = torch.autograd.grad(v_ref, (x64,), gv.double())
    check_rel(f"{{name}}.vnorm.v", v_only, v_ref, tol)
    check_rel(f"{{name}}.vnorm.dx", dx_v, dx_v_r, tol)

# 2. Empty sequence guard (zero-token forward + backward)
x_empty = torch.empty(1, 0, 2, 64, dtype=torch.float32, requires_grad=True)
w_empty = torch.ones(64, dtype=torch.float32, requires_grad=True)
c_empty = torch.ones(1, 0, 64, dtype=torch.float32)
s_empty = torch.zeros(1, 0, 64, dtype=torch.float32)
y_empty = gemma4_qk_norm_rope(x_empty, w_empty, c_empty, s_empty, eps, 16)
dx_e, dw_e = torch.autograd.grad(y_empty.sum(), (x_empty, w_empty))
if y_empty.shape != (1, 2, 0, 64) or dx_e.shape != x_empty.shape or not torch.equal(dw_e, torch.zeros_like(w_empty)):
    findings.append("empty-token qk_norm_rope shape/grad mismatch")

# 3. End-to-end parity of _fused_attention_body vs UPSTREAM_ATTENTION_FORWARD on real Gemma4TextAttention
cfg = Gemma4TextConfig(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_global_key_value_heads=2,
    head_dim=64,
    global_head_dim=128,
    attention_k_eq_v=True,
    sliding_window=8,
    layer_types=["sliding_attention", "full_attention"],
    rope_parameters={{
        "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}},
        "full_attention": {{"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}},
    }},
)
cfg._attn_implementation = "eager"
rotary = mg.Gemma4TextRotaryEmbedding(cfg)
pos_ids = torch.arange(6).unsqueeze(0).expand(2, 6)
for layer_idx, ltype in enumerate(cfg.layer_types):
    attn = mg.Gemma4TextAttention(cfg, layer_idx=layer_idx)
    hs = torch.randn(2, 6, 128, dtype=torch.float32, requires_grad=True)
    hs_ref = hs.detach().clone().requires_grad_(True)
    pe = rotary(hs, pos_ids, ltype)
    out_ref, _ = UPSTREAM_ATTENTION_FORWARD(attn, hs_ref, pe, None, {{}})
    g = torch.randn_like(out_ref)
    grads_ref = torch.autograd.grad(out_ref, (hs_ref, *attn.parameters()), g)
    out_fused, _ = _fused_attention_body(attn, hs, pe, None, {{}})
    grads_fused = torch.autograd.grad(out_fused, (hs, *attn.parameters()), g)
    check_rel(f"e2e_attn_{{ltype}}.out", out_fused, out_ref, 1e-5)
    for idx, (gf, gr) in enumerate(zip(grads_fused, grads_ref, strict=True)):
        check_rel(f"e2e_attn_{{ltype}}.grad_{{idx}}", gf, gr, 1e-5)

print({_MARKER!r} + "|".join(findings))
"""

_ROUTER_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
import torch.nn.functional as F
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from halo.kernels.gemma4_router import gemma4_router_norm_scale, gemma4_router_topk_scale
from halo.models.families.gemma4 import UPSTREAM_ROUTER_FORWARD, _fused_router_body

findings = []

def check_rel(label, got, ref, tol):
    err = (got.double() - ref.double()).norm().item() / max(ref.double().norm().item(), 1e-12)
    if err > tol:
        findings.append(f"{{label}}: rel_err={{err:.3e}} > {{tol:.1e}}")

torch.manual_seed(7)

# 1. Direct kernel parity vs fp64 at small + exact Gemma-4-26B-A4B shapes (H=2816, E=128, K=8)
for name, n, h, e, k, dtype, tol in [
    ("small_fp32", 19, 128, 32, 4, torch.float32, 1e-5),
    ("gemma4_fp32", 17, 2816, 128, 8, torch.float32, 1e-5),
    ("gemma4_bf16", 17, 2816, 128, 8, torch.bfloat16, 2e-2),
]:
    eps = 1e-6
    root_s = h ** -0.5
    x = torch.randn(n, h, dtype=dtype, requires_grad=True)
    scale = (1.0 + 0.1 * torch.randn(h, dtype=dtype)).detach().requires_grad_(True)
    proj_w = (0.02 * torch.randn(e, h, dtype=dtype)).detach().requires_grad_(True)
    pes = (1.0 + 0.2 * torch.randn(e, dtype=dtype)).detach().requires_grad_(True)

    xs = gemma4_router_norm_scale(x, scale, root_s, eps)
    logits = F.linear(xs, proj_w)
    probs, weights, idx = gemma4_router_topk_scale(logits, pes, k)

    gw = torch.randn_like(weights)
    gp = torch.randn_like(probs)

    # Grad through top_k_weights only (normal decoder-layer path)
    dx1, ds1, dpw1, dpes1 = torch.autograd.grad(weights, (x, scale, proj_w, pes), gw, retain_graph=True)
    # Grad through BOTH router_probabilities and top_k_weights
    dx2, ds2, dpw2, dpes2 = torch.autograd.grad((probs, weights), (x, scale, proj_w, pes), (gp, gw))

    # Bitwise repeatability
    xs_r = gemma4_router_norm_scale(x, scale, root_s, eps)
    probs_r, weights_r, idx_r = gemma4_router_topk_scale(F.linear(xs_r, proj_w), pes, k)
    dx_rep, ds_rep, dpw_rep, dpes_rep = torch.autograd.grad(weights_r, (x, scale, proj_w, pes), gw)
    if not (
        torch.equal(weights, weights_r)
        and torch.equal(idx, idx_r)
        and torch.equal(dx1, dx_rep)
        and torch.equal(ds1, ds_rep)
        and torch.equal(dpes1, dpes_rep)
    ):
        findings.append(f"{{name}}: router kernels not bitwise repeatable")

    # fp64 reference using same topk indices
    x64 = x.detach().double().requires_grad_(True)
    s64 = scale.detach().double().requires_grad_(True)
    pw64 = proj_w.detach().double().requires_grad_(True)
    pes64 = pes.detach().double().requires_grad_(True)
    rstd64 = torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + eps)
    logits64 = F.linear(x64 * rstd64 * s64 * root_s, pw64)
    probs64 = F.softmax(logits64, dim=-1)
    tk_vals64 = probs64.gather(-1, idx)
    w64 = (tk_vals64 / tk_vals64.sum(-1, keepdim=True)) * pes64[idx]

    dx1_r, ds1_r, dpw1_r, dpes1_r = torch.autograd.grad(w64, (x64, s64, pw64, pes64), gw.double(), retain_graph=True)
    dx2_r, ds2_r, dpw2_r, dpes2_r = torch.autograd.grad((probs64, w64), (x64, s64, pw64, pes64), (gp.double(), gw.double()))

    check_rel(f"{{name}}.probs", probs, probs64, tol)
    check_rel(f"{{name}}.weights", weights, w64, tol)
    check_rel(f"{{name}}.w_only.dx", dx1, dx1_r, tol)
    check_rel(f"{{name}}.w_only.ds", ds1, ds1_r, tol)
    check_rel(f"{{name}}.w_only.dpw", dpw1, dpw1_r, tol)
    check_rel(f"{{name}}.w_only.dpes", dpes1, dpes1_r, tol)
    check_rel(f"{{name}}.both.dx", dx2, dx2_r, tol)
    check_rel(f"{{name}}.both.dpes", dpes2, dpes2_r, tol)

    # Frozen parameter path (COMPUTE_DSCALE=False, COMPUTE_DPES=False)
    xs_f = gemma4_router_norm_scale(x, scale.detach(), root_s, eps)
    _, w_f, _ = gemma4_router_topk_scale(F.linear(xs_f, proj_w.detach()), pes.detach(), k)
    (dx_f,) = torch.autograd.grad(w_f, (x,), gw)
    if not torch.equal(dx_f, dx1):
        findings.append(f"{{name}}: frozen-scale router dx differs")

# 2. Empty batch guard
x0 = torch.empty(0, 64, dtype=torch.float32, requires_grad=True)
s0 = torch.ones(64, dtype=torch.float32, requires_grad=True)
l0 = torch.empty(0, 16, dtype=torch.float32, requires_grad=True)
p0 = torch.ones(16, dtype=torch.float32, requires_grad=True)
y0 = gemma4_router_norm_scale(x0, s0, 64**-0.5, 1e-6)
_, w0, i0 = gemma4_router_topk_scale(l0, p0, 4)
dx0, ds0 = torch.autograd.grad(y0.sum(), (x0, s0))
dl0, dp0 = torch.autograd.grad(w0.sum(), (l0, p0))
if y0.shape != (0, 64) or w0.shape != (0, 4) or i0.shape != (0, 4) or not torch.equal(dp0, torch.zeros_like(p0)):
    findings.append("empty-row router shape/grad mismatch")

# 3. End-to-end parity of _fused_router_body vs UPSTREAM_ROUTER_FORWARD on real Gemma4TextRouter
cfg = Gemma4TextConfig(hidden_size=128, enable_moe_block=True, num_experts=32, top_k_experts=4)
router = mg.Gemma4TextRouter(cfg)
with torch.no_grad():
    router.scale.add_(0.1 * torch.randn_like(router.scale))
    router.per_expert_scale.add_(0.2 * torch.randn_like(router.per_expert_scale))
hs = torch.randn(21, 128, dtype=torch.float32, requires_grad=True)
hs_ref = hs.detach().clone().requires_grad_(True)
p_ref, w_ref, i_ref = UPSTREAM_ROUTER_FORWARD(router, hs_ref)
g = torch.randn_like(w_ref)
grads_ref = torch.autograd.grad(w_ref, (hs_ref, *router.parameters()), g)
p_f, w_f, i_f = _fused_router_body(router, hs)
grads_f = torch.autograd.grad(w_f, (hs, *router.parameters()), g)
if not torch.equal(i_f, i_ref):
    findings.append("e2e_router: top_k_index differs from upstream")
check_rel("e2e_router.probs", p_f, p_ref, 1e-5)
check_rel("e2e_router.weights", w_f, w_ref, 1e-5)
for idx_g, (gf, gr) in enumerate(zip(grads_f, grads_ref, strict=True)):
    check_rel(f"e2e_router.grad_{{idx_g}}", gf, gr, 1e-5)

print({_MARKER!r} + "|".join(findings))
"""


_NORMS_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from transformers.models.gemma4 import modeling_gemma4 as mg
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from halo.kernels.gemma4_norms import (
    gemma4_post_attn_split_pre_ffn,
    gemma4_post_ffn_sandwich,
    gemma4_rmsnorm,
)
from halo.models.families.gemma4 import UPSTREAM_DECODER_LAYER_FORWARD, _fused_decoder_layer_body

findings = []

def check_rel(label, got, ref, tol):
    err = (got.double() - ref.double()).norm().item() / max(ref.double().norm().item(), 1e-12)
    if err > tol:
        findings.append(f"{{label}}: rel_err={{err:.3e}} > {{tol:.1e}}")

def rms64(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

torch.manual_seed(11)
eps = 1e-6

# 1. Direct kernel parity vs fp64 at small + exact Gemma-4-26B-A4B hidden_size=2816
for name, b, s, h, dtype, tol in [
    ("small_fp32", 2, 5, 128, torch.float32, 1e-5),
    ("gemma4_fp32", 2, 5, 2816, torch.float32, 1e-5),
    ("gemma4_bf16", 2, 5, 2816, torch.bfloat16, 1.5e-2),
]:
    root_s = h ** -0.5
    res = torch.randn(b, s, h, dtype=dtype, requires_grad=True)
    attn = torch.randn(b, s, h, dtype=dtype, requires_grad=True)
    mlp = torch.randn(b, s, h, dtype=dtype, requires_grad=True)
    moe = torch.randn(b, s, h, dtype=dtype, requires_grad=True)
    ws = [(1.0 + 0.15 * torch.randn(h, dtype=dtype)).detach().requires_grad_(True) for _ in range(8)]
    lscale = torch.tensor([0.85], dtype=dtype)

    # Kernel A: gemma4_rmsnorm
    ya = gemma4_rmsnorm(res, ws[0], eps)
    ga = torch.randn_like(ya)
    dxa, dwa = torch.autograd.grad(ya, (res, ws[0]), ga)
    r64 = res.detach().double().requires_grad_(True)
    w0_64 = ws[0].detach().double().requires_grad_(True)
    ya64 = rms64(r64, w0_64, eps)
    dxa64, dwa64 = torch.autograd.grad(ya64, (r64, w0_64), ga.double())
    check_rel(f"{{name}}.A.y", ya, ya64, tol)
    check_rel(f"{{name}}.A.dx", dxa, dxa64, tol)
    check_rel(f"{{name}}.A.dw", dwa, dwa64, tol)

    # Kernel B: gemma4_post_attn_split_pre_ffn
    res2, h_mlp, h_moe, h_router = gemma4_post_attn_split_pre_ffn(
        res, attn, ws[1], ws[2], ws[3], ws[4], root_s, eps
    )
    gr2, gm1, gm2, grt = [torch.randn_like(t) for t in (res2, h_mlp, h_moe, h_router)]
    gb = torch.autograd.grad((res2, h_mlp, h_moe, h_router), (res, attn, *ws[1:5]), (gr2, gm1, gm2, grt))
    # Bitwise repeatability
    res2_r, hm_r, he_r, hr_r = gemma4_post_attn_split_pre_ffn(
        res, attn, ws[1], ws[2], ws[3], ws[4], root_s, eps
    )
    gb_r = torch.autograd.grad((res2_r, hm_r, he_r, hr_r), (res, attn, *ws[1:5]), (gr2, gm1, gm2, grt))
    if not (torch.equal(res2, res2_r) and all(torch.equal(a, b_) for a, b_ in zip(gb, gb_r, strict=True))):
        findings.append(f"{{name}}.B: not bitwise repeatable")

    r64b = res.detach().double().requires_grad_(True)
    a64b = attn.detach().double().requires_grad_(True)
    w1_64, w2_64, w3_64, w4_64 = [w.detach().double().requires_grad_(True) for w in ws[1:5]]
    res2_64 = r64b + rms64(a64b, w1_64, eps)
    res2_flat = res2_64.reshape(-1, h)
    hm_64 = rms64(res2_64, w2_64, eps)
    he_64 = rms64(res2_flat, w3_64, eps)
    hr_64 = rms64(res2_flat, w4_64, eps) * root_s
    gb64 = torch.autograd.grad(
        (res2_64, hm_64, he_64, hr_64),
        (r64b, a64b, w1_64, w2_64, w3_64, w4_64),
        (gr2.double(), gm1.double(), gm2.double(), grt.double()),
    )
    for k, (got, ref) in enumerate(zip((res2, h_mlp, h_moe, h_router), (res2_64, hm_64, he_64, hr_64), strict=True)):
        check_rel(f"{{name}}.B.out_{{k}}", got, ref, tol)
    for k, (got, ref) in enumerate(zip(gb, gb64, strict=True)):
        check_rel(f"{{name}}.B.grad_{{k}}", got, ref, tol)

    # Kernel C: gemma4_post_ffn_sandwich
    yc = gemma4_post_ffn_sandwich(res, mlp, moe, ws[5], ws[6], ws[7], lscale, eps)
    gc = torch.randn_like(yc)
    gc_grads = torch.autograd.grad(yc, (res, mlp, moe, *ws[5:8]), gc)
    r64c = res.detach().double().requires_grad_(True)
    m64c = mlp.detach().double().requires_grad_(True)
    e64c = moe.detach().double().requires_grad_(True)
    w5_64, w6_64, w7_64 = [w.detach().double().requires_grad_(True) for w in ws[5:8]]
    comb64 = rms64(m64c, w5_64, eps) + rms64(e64c, w6_64, eps)
    yc64 = (r64c + rms64(comb64, w7_64, eps)) * lscale.double()
    gc64 = torch.autograd.grad(yc64, (r64c, m64c, e64c, w5_64, w6_64, w7_64), gc.double())
    check_rel(f"{{name}}.C.y", yc, yc64, tol)
    for k, (got, ref) in enumerate(zip(gc_grads, gc64, strict=True)):
        check_rel(f"{{name}}.C.grad_{{k}}", got, ref, tol)

    # Frozen weights check (COMPUTE_DW=False)
    yc_f = gemma4_post_ffn_sandwich(res, mlp, moe, ws[5].detach(), ws[6].detach(), ws[7].detach(), lscale, eps)
    d_r_f, d_m_f, d_e_f = torch.autograd.grad(yc_f, (res, mlp, moe), gc)
    if not (torch.equal(d_r_f, gc_grads[0]) and torch.equal(d_m_f, gc_grads[1]) and torch.equal(d_e_f, gc_grads[2])):
        findings.append(f"{{name}}.C: frozen-weight input grads differ")

# 2. Empty sequence guard
x0 = torch.empty(1, 0, 64, dtype=torch.float32, requires_grad=True)
w0 = torch.ones(64, dtype=torch.float32, requires_grad=True)
y0 = gemma4_rmsnorm(x0, w0, eps)
dx0, dw0 = torch.autograd.grad(y0.sum(), (x0, w0))
if y0.shape != (1, 0, 64) or dx0.shape != (1, 0, 64) or not torch.equal(dw0, torch.zeros_like(w0)):
    findings.append("empty-token gemma4_rmsnorm shape/grad mismatch")

# 3. End-to-end parity of _fused_decoder_layer_body vs UPSTREAM_DECODER_LAYER_FORWARD on real Gemma4TextDecoderLayer
cfg = Gemma4TextConfig(
    hidden_size=64,
    hidden_size_per_layer_input=0,
    intermediate_size=128,
    moe_intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_global_key_value_heads=2,
    head_dim=32,
    global_head_dim=64,
    attention_k_eq_v=True,
    enable_moe_block=True,
    num_experts=8,
    top_k_experts=2,
    sliding_window=8,
    layer_types=["sliding_attention", "full_attention"],
    rope_parameters={{
        "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}},
        "full_attention": {{"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}},
    }},
)
cfg._attn_implementation = "eager"
rotary = mg.Gemma4TextRotaryEmbedding(cfg)
pos_ids = torch.arange(5).unsqueeze(0).expand(2, 5)
for layer_idx, ltype in enumerate(cfg.layer_types):
    layer = mg.Gemma4TextDecoderLayer(cfg, layer_idx=layer_idx)
    with torch.no_grad():
        layer.layer_scalar.fill_(0.9)
        layer.router.scale.add_(0.1 * torch.randn_like(layer.router.scale))
        layer.router.per_expert_scale.add_(0.15 * torch.randn_like(layer.router.per_expert_scale))
    hs = torch.randn(2, 5, 64, dtype=torch.float32, requires_grad=True)
    hs_ref = hs.detach().clone().requires_grad_(True)
    pe = rotary(hs, pos_ids, ltype)
    out_ref = UPSTREAM_DECODER_LAYER_FORWARD(
        layer, hs_ref, shared_kv_states={{}}, position_embeddings=pe, position_ids=pos_ids
    )
    g = torch.randn_like(out_ref)
    params = list(layer.parameters())
    grads_ref = torch.autograd.grad(out_ref, (hs_ref, *params), g, allow_unused=True)
    out_fused = _fused_decoder_layer_body(
        layer,
        hs,
        position_embeddings=pe,
        attention_mask=None,
        shared_kv_states={{}},
        position_ids=pos_ids,
        cache=None,
        overlap_mlp_ep=False,
    )
    grads_fused = torch.autograd.grad(out_fused, (hs, *params), g, allow_unused=True)
    check_rel(f"e2e_layer_{{ltype}}.out", out_fused, out_ref, 1e-4)
    for p_idx, (gf, gr) in enumerate(zip(grads_fused, grads_ref, strict=True)):
        if (gf is None) != (gr is None):
            findings.append(f"e2e_layer_{{ltype}}.grad_{{p_idx}}: None mismatch")
        elif gf is not None:
            check_rel(f"e2e_layer_{{ltype}}.grad_{{p_idx}}", gf, gr, 1e-4)

print({_MARKER!r} + "|".join(findings))
"""


def test_gemma4_rope_kernels_match_fp64_and_upstream():
    findings = probe_findings(_ROPE_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


def test_gemma4_router_kernels_match_fp64_and_upstream():
    findings = probe_findings(_ROUTER_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


def test_gemma4_sandwich_norm_kernels_and_decoder_layer_match_fp64_and_upstream():
    findings = probe_findings(_NORMS_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
