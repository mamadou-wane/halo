#!/usr/bin/env python
"""CPU tests for Nemotron-H Mamba-2 SSD and grouped gated RMSNorm kernels: interpreted fp64 parity, SM90/SM103
compilation, fallback guards, once-per-reason rank-0 logging, and warm-up RNG isolation."""

from __future__ import annotations

import inspect
import logging
import os
import re
import subprocess
import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

from halo.kernels import mamba2_ssd
from halo.kernels.mamba2_ssd import (
    grouped_gated_rmsnorm_fallback_reason,
    mamba2_chunk_scan_fallback_reason,
)
from halo.models import kernel_warmups
from halo.models.families import nemotron_h
from tests.common.repo import probe_findings

_MARKER = "NEMOTRON_MAMBA_FINDINGS:"
_INTERP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from triton.runtime import interpreter as _ti
_orig = _ti._patch_lang_tensor
def _patch_t(t, s):
    _orig(t, s)
    t.__index__ = lambda self: int(self.handle.data.item())
_ti._patch_lang_tensor = _patch_t
from halo.kernels import mamba2_ssd as _m
from halo.kernels.mamba2_ssd import fused_grouped_gated_rmsnorm, fused_mamba2_chunk_scan
from tests.common.numerics import fro_rel_err as _rel

findings = []

def _ref_fp64(x, dt, A, B, C, D=None, dt_bias=None, init=None, dt_softplus=True, dt_limit=(0.0, float("inf")), seq_idx=None):
    Bs, S, H, P = x.shape
    R = H // B.shape[2]
    x64, dt64, A64 = x.double(), dt.double(), A.double()
    B64, C64 = B.double().repeat_interleave(R, 2), C.double().repeat_interleave(R, 2)
    if dt_bias is not None:
        dt64 = dt64 + dt_bias.double()[None, None, :]
    if dt_softplus:
        dt64 = F.softplus(dt64)
    dt64 = torch.clamp(dt64, min=dt_limit[0], max=dt_limit[1])
    h = torch.zeros((Bs, H, P, B.shape[3]), dtype=torch.float64) if init is None else init.double().clone()
    ys = []
    for t in range(S):
        if seq_idx is not None and t > 0:
            h = h * (1.0 - (seq_idx[:, t] != seq_idx[:, t - 1]).double()[:, None, None, None])
        h = torch.exp(dt64[:, t, :, None, None] * A64[None, :, None, None]) * h + (dt64[:, t, :, None, None] * x64[:, t, :, :, None]) * B64[:, t, :, None, :]
        yt = (h * C64[:, t, :, None, :]).sum(-1)
        if D is not None:
            yt = yt + D.double()[None, :, None] * x64[:, t]
        ys.append(yt)
    return torch.stack(ys, 1), h

def _check_scan(name, B=1, S=256, H=4, G=2, P=16, N=16, Q=128, extreme=False, seq_lens=None, use_init=False, ret_fin=False, has_d=True, has_bias=True, dt_softplus=True, dt_limit=(0.0, float("inf")), strided=False):
    torch.manual_seed(42)
    if strided:
        x = torch.randn(B, S, H * P + 37)[:, :, : H * P].view(B, S, H, P).detach().requires_grad_(True)
        B_t = torch.randn(B, S, G * N + 19)[:, :, : G * N].view(B, S, G, N).detach().requires_grad_(True)
        C_t = torch.randn(B, S, G * N + 19)[:, :, : G * N].view(B, S, G, N).detach().requires_grad_(True)
        dt = (torch.randn(B, S, H + 11)[:, :, :H] * 0.5).detach().requires_grad_(True)
    else:
        x = torch.randn(B, S, H, P, requires_grad=True)
        B_t = torch.randn(B, S, G, N, requires_grad=True)
        C_t = torch.randn(B, S, G, N, requires_grad=True)
        dt = (torch.randn(B, S, H) * (12.0 if extreme else 0.5) + (10.0 if extreme else 0.3)).detach().requires_grad_(True)
    A = (-torch.linspace(10.0, 80.0, H) if extreme else -torch.linspace(0.5, 4.0, H)).detach().requires_grad_(True)
    D = torch.randn(H, requires_grad=True) if has_d else None
    db = (torch.randn(H) + (5.0 if extreme else 0.0)).detach().requires_grad_(True) if has_bias else None
    init = torch.randn(B, H, P, N, requires_grad=True) if use_init else None
    sq = torch.cat([torch.full((L,), i, dtype=torch.int32) for i, L in enumerate(seq_lens)]).unsqueeze(0).expand(B, -1).contiguous() if seq_lens else None
    xr, dtr, Ar, Br, Cr = (t.detach().double().requires_grad_(True) for t in (x, dt, A, B_t, C_t))
    Dr = D.detach().double().requires_grad_(True) if has_d else None
    dbr = db.detach().double().requires_grad_(True) if has_bias else None
    ir = init.detach().double().requires_grad_(True) if use_init else None
    yr, fr = _ref_fp64(xr, dtr, Ar, Br, Cr, Dr, dbr, ir, dt_softplus, dt_limit, sq)
    go = torch.randn_like(yr, dtype=torch.float32)
    gf = torch.randn_like(fr, dtype=torch.float32) if ret_fin else None
    ((yr * go.double()).sum() + ((fr * gf.double()).sum() if ret_fin else 0.0)).backward()
    res = fused_mamba2_chunk_scan(x, dt, A, B_t, C_t, Q, D=D, dt_bias=db, initial_states=init, dt_softplus=dt_softplus, dt_limit=dt_limit, return_final_states=ret_fin, seq_idx=sq)
    yf, ff = res if ret_fin else (res, None)
    ((yf * go).sum() + ((ff * gf).sum() if ret_fin else 0.0)).backward()
    errs = [_rel(yf, yr), _rel(x.grad, xr.grad), _rel(dt.grad, dtr.grad), _rel(A.grad, Ar.grad), _rel(B_t.grad, Br.grad), _rel(C_t.grad, Cr.grad)]
    if has_d: errs.append(_rel(D.grad, Dr.grad))
    if has_bias: errs.append(_rel(db.grad, dbr.grad))
    if use_init: errs.append(_rel(init.grad, ir.grad))
    if ret_fin: errs.append(_rel(ff, fr))
    if max(errs) > 1e-5:
        findings.append(f"{{name}}:max={{max(errs):.2e}}")

_check_scan("extreme_unpacked_Q128", S=256, Q=128, extreme=True)
_check_scan("extreme_packed_unaligned_Q128", S=256, Q=128, extreme=True, seq_lens=(70, 58, 90, 38))
_check_scan("Q256_nq8", S=300, Q=256)
_check_scan("init_final_strided_clamp", B=2, S=150, Q=64, use_init=True, ret_fin=True, dt_limit=(0.1, 1.5), strided=True)
_check_scan("noD_noBias_noSoftplus", S=96, Q=32, has_d=False, has_bias=False, dt_softplus=False)

# Direct _chunk_cumsum_bwd_kernel check: NaN-poison unwritten off_row/off_col slots and plant 1e6 dominant elements
# (both per-block and single-block J == r + 1 to isolate suf), asserting per-element |err| / sum|included terms| < 2e-6.
_cbwd = _m._chunk_cumsum_bwd_kernel
def _check_direct_dda(Q, S, single_row_dom, seed):
    g = torch.Generator().manual_seed(seed)
    BM, NQ, N_N, N_PN, H, B = 32, Q // 32, 4, 3, 2, 1
    nc = (S + Q - 1) // Q
    dt = torch.full((B, S, H), 0.5)
    a = torch.ones(H)
    dt_out = torch.full((B, H, nc, Q), 0.5)
    ddt_out = torch.zeros((B, H, nc, Q))
    intra = torch.randn((B, H, nc, Q), generator=g)
    off_row = torch.full((B, H, nc, NQ, Q), float("nan"))
    off_col = torch.full((B, H, nc, NQ, Q), float("nan"))
    blk = torch.arange(Q) // BM
    for r in range(NQ):
        row_ok, col_ok = r < blk, r > blk
        off_row[:, :, :, r, row_ok] = torch.randn((B, H, nc, int(row_ok.sum())), generator=g)
        off_col[:, :, :, r, col_ok] = torch.randn((B, H, nc, int(col_ok.sum())), generator=g)
    for r in range(NQ):
        for J in range(NQ):
            if r > J:
                off_col[:, :, :, r, J * BM + int(torch.randint(0, BM, (1,), generator=g))] *= 1e6
            if r < J and (not single_row_dom or J == r + 1):
                off_row[:, :, :, r, J * BM + int(torch.randint(0, BM, (1,), generator=g))] *= 1e6
    u_st = torch.randn((B, H, nc, Q), generator=g)
    u_st[..., Q - 2] *= 1e6
    dda_off = torch.randn((B, H, nc, N_N, Q), generator=g)
    dda_part = torch.randn((B, H, nc, N_PN), generator=g)
    dd_part = torch.zeros((B, H, nc, Q))
    ddt_raw = torch.full((B, S, H), float("nan"))
    param = torch.empty((3, B * nc, H))
    _cbwd[(B * nc, H)](
        dt, a, a, dt_out, ddt_out, intra, off_row, off_col, u_st, dda_off, dda_part, dd_part, ddt_raw, param,
        S, nc, dt.stride(0), dt.stride(1), 0.0, 1e30,
        HAS_BIAS=False, HAS_D=False, DT_SOFTPLUS=False, H=H, Q=Q, BQ=Q,
        N_Q=NQ, BM_DCB=BM, N_N=N_N, N_PN=N_PN, BPN_PART=4,
        **_m._LAUNCH_CFGS[_cbwd],
    )
    ref = torch.zeros((B, H, nc, Q), dtype=torch.float64)
    mag = torch.zeros_like(ref)
    orow, ocol = torch.nan_to_num(off_row.double()), torch.nan_to_num(off_col.double())
    for l in range(Q):
        I = l // BM
        terms = [intra.double()[..., l : l + 1], u_st.double()[..., :l], dda_off.double().sum(3)[..., l:], dda_part.double().sum(-1, keepdim=True)]
        for r in range(NQ):
            if r < I:
                terms.append(orow[..., r, l : (I + 1) * BM])
                if I + 1 < NQ:
                    terms.append(orow[..., r, (I + 1) * BM :])
            if r > I and l > I * BM:
                terms.append(ocol[..., r, I * BM : l])
        cat = torch.cat(terms, dim=-1)
        ref[..., l], mag[..., l] = cat.sum(-1), cat.abs().sum(-1)
    got_bhcq = torch.zeros_like(ref)
    for c in range(nc):
        n = min(Q, S - c * Q)
        got_bhcq[:, :, c, :n] = ddt_raw.double()[:, c * Q : c * Q + n, :].permute(0, 2, 1)
        ref[:, :, c, n:], mag[:, :, c, n:] = 0.0, 1.0
    if torch.isnan(got_bhcq).any():
        findings.append(f"direct_dda(Q={{Q}},S={{S}},single={{single_row_dom}}):nan")
    cond = ((got_bhcq - ref).abs() / mag).max().item()
    if cond >= 2e-6:
        findings.append(f"direct_dda(Q={{Q}},S={{S}},single={{single_row_dom}}):cond={{cond:.2e}}")

for _q, _s in ((64, 64), (64, 165), (128, 128), (128, 293), (256, 256), (256, 549)):
    _check_direct_dda(_q, _s, False, _q + _s)
    _check_direct_dda(_q, _s, True, _q + _s + 1000)

# Non-monotonic seq_idx (reused doc ID 0 after doc 1) must match split-on-change recurrence.
torch.manual_seed(99)
x_nm = torch.randn(1, 64, 4, 16, requires_grad=True)
dt_nm = (torch.randn(1, 64, 4) * 0.5).detach().requires_grad_(True)
A_nm = (-torch.linspace(0.5, 4.0, 4)).detach().requires_grad_(True)
B_nm = torch.randn(1, 64, 2, 16, requires_grad=True)
C_nm = torch.randn(1, 64, 2, 16, requires_grad=True)
D_nm = torch.randn(4, requires_grad=True)
db_nm = torch.randn(4, requires_grad=True)
sq_nm = torch.cat([torch.zeros(20), torch.ones(15), torch.zeros(25), torch.full((4,), 2)]).to(torch.int32).unsqueeze(0)
yr_nm, _ = _ref_fp64(x_nm.double(), dt_nm.double(), A_nm.double(), B_nm.double(), C_nm.double(), D_nm.double(), db_nm.double(), None, True, (0.0, float("inf")), sq_nm)
yf_nm = fused_mamba2_chunk_scan(x_nm, dt_nm, A_nm, B_nm, C_nm, 32, D=D_nm, dt_bias=db_nm, dt_softplus=True, seq_idx=sq_nm)
if _rel(yf_nm, yr_nm) > 1e-5:
    findings.append(f"nonmonotonic_seq_idx:{{_rel(yf_nm, yr_nm):.2e}}")

for has_gate in (True, False):
    torch.manual_seed(7)
    raw = torch.randn(2, 17, 128 * 3)
    xn = raw[:, :, :128].clone().requires_grad_(True)
    gn = raw[:, :, 128:256].detach().requires_grad_(True) if has_gate else None
    wn = torch.randn(128, requires_grad=True)
    yf = fused_grouped_gated_rmsnorm(xn, gn, wn, 32, 1e-5)
    go = torch.randn_like(yf)
    (yf * go).sum().backward()
    xr2 = xn.detach().double().requires_grad_(True)
    gr2 = gn.detach().double().requires_grad_(True) if has_gate else None
    wr2 = wn.detach().double().requires_grad_(True)
    z = xr2 * F.silu(gr2) if has_gate else xr2
    zg = z.view(2, 17, 4, 32)
    yr2 = wr2 * (zg * torch.rsqrt(zg.pow(2).mean(-1, keepdim=True) + 1e-5)).view(2, 17, 128)
    (yr2 * go.double()).sum().backward()
    nerrs = [_rel(yf, yr2), _rel(xn.grad, xr2.grad), _rel(wn.grad, wr2.grad)] + ([_rel(gn.grad, gr2.grad)] if has_gate else [])
    if max(nerrs) > 1e-5:
        findings.append(f"norm(gate={{has_gate}}):max={{max(nerrs):.2e}}")

xe = torch.empty(0, 128, requires_grad=True)
ge = torch.empty(0, 128, requires_grad=True)
we = torch.ones(128, requires_grad=True)
fused_grouped_gated_rmsnorm(xe, ge, we, 32, 1e-5).sum().backward()
if xe.grad.shape != (0, 128) or ge.grad.shape != (0, 128) or not torch.equal(we.grad, torch.zeros_like(we)):
    findings.append("empty_norm")

print({_MARKER!r} + "|".join(findings))
"""

_BF16_PTRS = frozenset(
    {
        "x_ptr",
        "dt_ptr",
        "b_ptr",
        "c_ptr",
        "d_ptr",
        "bias_ptr",
        "ddt_raw_ptr",
        "g_ptr",
        "w_ptr",
        "dg_ptr",
        "dx_ptr",
        "db_ptr",
        "dc_ptr",
    }
)
_BF16_ON_DOT1_PTRS = frozenset({"st_in_ptr", "dcs_ptr", "out_ptr", "dout_ptr"})
_I32_PTRS = frozenset({"seq_ptr"})
_I64_SCALARS = frozenset(
    {
        "sdt_b",
        "sdt_s",
        "sx_b",
        "sx_s",
        "sx_h",
        "sb_b",
        "sb_s",
        "sb_g",
        "sc_b",
        "sc_s",
        "sc_g",
        "sseq_b",
        "sx_m",
        "sg_m",
        "sdy_m",
    }
)
_FP32_SCALARS = frozenset({"dt_min", "dt_max", "eps"})


def _arg_type(name: str, const: dict, *, stride_type: str = "i64", ptr_overrides: dict[str, str] | None = None) -> str:
    if name in const:
        return "constexpr"
    if ptr_overrides and name in ptr_overrides:
        return ptr_overrides[name]
    if name in _I32_PTRS:
        return "*fp32" if const.get("HAS_SEQ_IDX") is False else "*i32"
    if name in _BF16_ON_DOT1_PTRS:
        return "*bf16" if const.get("DOT_PREC") == 1 else "*fp32"
    if name in _BF16_PTRS:
        return "*fp32" if const.get("DOT_PREC") == 0 else "*bf16"
    if name.endswith("_ptr"):
        return "*fp32"
    if name in _I64_SCALARS:
        return stride_type
    return "fp32" if name in _FP32_SCALARS else "i32"


def test_interpreted_mamba2_ssd_and_norm_match_fp64():
    findings = probe_findings(_INTERP_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


_WGMMA_WAIT_RE = re.compile(r"warp_group_dot_wait[^\n]*pendings\s*=\s*(\d+)")
_SPILL_RE = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")


def _compile_and_check_ptxas(
    fn,
    const: dict,
    opts: dict,
    cc: int,
    *,
    stride_type: str = "i64",
    ptr_overrides: dict[str, str] | None = None,
    extra_ptxas_args: tuple[str, ...] = (),
) -> tuple[list[int], tuple[int, int, int]]:
    sig = {name: _arg_type(name, const, stride_type=stride_type, ptr_overrides=ptr_overrides) for name in fn.arg_names}
    attrs = {
        (i,): [["tt.divisibility", 16]]
        for i, name in enumerate(fn.arg_names)
        if name not in const and sig[name].startswith("*")
    }
    src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
    comp = triton.compile(src, target=GPUTarget("cuda", cc, 32), options=opts)
    pendings = [int(m) for m in _WGMMA_WAIT_RE.findall(comp.asm.get("ttgir", ""))]
    ptxas_bin = get_ptxas().path if not inspect.signature(get_ptxas).parameters else get_ptxas(cc).path
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(comp.asm["ptx"])
        ptx_path = f.name
    out_path = ptx_path + ".cubin"
    try:
        res = subprocess.run(
            [ptxas_bin, "-v", *extra_ptxas_args, f"--gpu-name=sm_{cc}a", ptx_path, "-o", out_path],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        for p in (ptx_path, out_path):
            if os.path.exists(p):
                os.unlink(p)
    m = _SPILL_RE.search(res.stderr)
    assert m is not None, f"{fn.__name__} sm_{cc}a ptxas stderr missing stack/spill summary:\n{res.stderr}"
    return pendings, (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def test_all_mamba2_ssd_kernels_compile_for_sm90_and_sm103():
    base_bf16 = {"HAS_SEQ_IDX": True, "DOT_PREC": 1, "H": 128, "R": 16, "P": 64, "N": 128, "Q": 128}
    base_tf32 = base_bf16 | {"DOT_PREC": 3}
    specs = (
        (mamba2_ssd._chunk_cumsum_fwd_kernel, {"HAS_BIAS": True, "DT_SOFTPLUS": True, "H": 128, "Q": 128, "BQ": 128}, None),
        (mamba2_ssd._chunk_cumsum_bwd_kernel, {"HAS_BIAS": True, "HAS_D": True, "DT_SOFTPLUS": True, "H": 128, "Q": 128, "BQ": 128, "N_Q": 2, "BM_DCB": 64, "N_N": 2, "N_PN": 16, "BPN_PART": 16}, None),
        (mamba2_ssd._chunk_state_fwd_kernel, base_bf16 | {"BP": 64, "BN": 64, "BK": 64}, None),
        (mamba2_ssd._state_passing_fwd_kernel, {"HAS_INIT": False, "HAS_FINAL": False, "HAS_SEQ_IDX": True, "H": 128, "PN": 8192, "Q": 128, "BPN": 512}, {"st_in_ptr": "*bf16"}),
        (mamba2_ssd._state_passing_bwd_kernel, {"HAS_INIT": False, "HAS_DFIN": False, "HAS_SEQ_IDX": True, "H": 128, "PN": 8192, "Q": 128, "BPN": 512, "N_PN": 16}, {"st_in_ptr": "*bf16", "dcs_ptr": "*bf16"}),
        (mamba2_ssd._bmm_cb_fwd_kernel, {"DOT_PREC": 1, "G": 8, "N": 128, "Q": 128, "BM": 64, "BN": 64, "BK": 64}, None),
        (mamba2_ssd._chunk_scan_fwd_kernel, base_bf16 | {"HAS_D": True, "G": 8, "BM": 64, "BP": 64, "BK": 64, "BN": 64}, None),
        (mamba2_ssd._chunk_scan_bwd_dstates_kernel, base_bf16 | {"BP": 64, "BN": 64, "BK": 64}, None),
        (mamba2_ssd._bwd_dcb_kernel, {"HAS_SEQ_IDX": True, "DOT_PREC": 1, "H": 128, "G": 8, "R": 16, "P": 64, "Q": 128, "BM": 64, "BN": 64, "BP": 64, "N_Q": 2}, None),
        (mamba2_ssd._bwd_dc_kernel, base_bf16 | {"G": 8, "BM": 64, "BN": 64, "BK": 64, "BP": 64, "N_N": 2}, None),
        (mamba2_ssd._bwd_db_kernel, base_bf16 | {"G": 8, "BM": 64, "BN": 64, "BK": 64, "BP": 64}, None),
        (mamba2_ssd._bwd_dx_ddt_dda_dd_kernel, base_bf16 | {"HAS_D": True, "G": 8, "BM": 64, "BP": 64, "BK": 64, "BN": 64}, None),
        (mamba2_ssd._grouped_gated_rmsnorm_fwd_kernel, {"HAS_GATE": True, "OUT_FP32": False, "N_GROUPS": 8, "GROUP_SIZE": 1024, "BLOCK": 1024}, {"y_ptr": "*bf16"}),
        (mamba2_ssd._grouped_gated_rmsnorm_bwd_kernel, {"HAS_GATE": True, "COMPUTE_DW": True, "N_GROUPS": 8, "GROUP_SIZE": 1024, "BLOCK": 1024}, {"dy_ptr": "*bf16"}),
    )  # fmt: skip
    assert {fn for fn, _, _ in specs} == set(mamba2_ssd._ALL_TRITON_KERNELS)
    extra_specs = (
        (
            mamba2_ssd._chunk_scan_bwd_dstates_kernel,
            base_bf16 | {"HAS_SEQ_IDX": False, "BP": 64, "BN": 64, "BK": 64},
            None,
            "i64",
            None,
        ),
        (
            mamba2_ssd._chunk_scan_fwd_kernel,
            base_tf32 | {"HAS_D": True, "G": 8, "BM": 64, "BP": 64, "BK": 64, "BN": 64},
            None,
            "i64",
            None,
        ),
        (
            mamba2_ssd._bwd_dcb_kernel,
            {"HAS_SEQ_IDX": True, "DOT_PREC": 3, "H": 128, "G": 8, "R": 16, "P": 64, "Q": 128, "BM": 32, "BN": 32, "BP": 64, "N_Q": 4},
            None,
            "i64",
            None,
        ),
        (
            mamba2_ssd._bwd_dc_kernel,
            base_tf32 | {"G": 8, "BM": 64, "BN": 32, "BK": 64, "BP": 64, "N_N": 4},
            None,
            "i64",
            None,
        ),
        (
            mamba2_ssd._bwd_dcb_kernel,
            {"HAS_SEQ_IDX": False, "DOT_PREC": 0, "H": 8, "G": 2, "R": 4, "P": 64, "Q": 128, "BM": 32, "BN": 32, "BP": 32, "N_Q": 4},
            {"num_warps": 8, "num_stages": 2},
            "i64",
            None,
        ),
        (
            mamba2_ssd._bwd_db_kernel,
            {"HAS_SEQ_IDX": False, "DOT_PREC": 0, "H": 8, "G": 2, "R": 4, "P": 64, "N": 128, "Q": 128, "BM": 32, "BN": 32, "BK": 32, "BP": 32},
            {"num_warps": 4, "num_stages": 2},
            "i32",
            None,
        ),
        (
            mamba2_ssd._grouped_gated_rmsnorm_fwd_kernel,
            {"HAS_GATE": True, "OUT_FP32": True, "N_GROUPS": 8, "GROUP_SIZE": 1024, "BLOCK": 1024},
            None,
            "i64",
            None,
        ),
    )  # fmt: skip
    for fn, const, base_cfg, stride_type, ptr_overrides in (
        *((f, c, None, "i64", po) for f, c, po in specs),
        *extra_specs,
    ):
        for cc in (90, 103):
            opts = mamba2_ssd._resolve_launch_cfg(fn, capability=(cc // 10, cc % 10), base_cfg=base_cfg)
            ptxas_modes = ((), ("--regAllocOptLevel=2",)) if cc == 103 else ((),)
            for extra_args in ptxas_modes:
                pendings, (stack_bytes, spill_st, spill_ld) = _compile_and_check_ptxas(
                    fn,
                    const,
                    opts,
                    cc,
                    stride_type=stride_type,
                    ptr_overrides=ptr_overrides,
                    extra_ptxas_args=extra_args,
                )
                assert (stack_bytes, spill_st, spill_ld) == (0, 0, 0), (
                    f"{fn.__name__} sm_{cc}a {extra_args} spilled with opts={opts}: "
                    f"stack={stack_bytes}B spill_st={spill_st}B spill_ld={spill_ld}B"
                )
                if cc == 90:
                    assert all(p == 0 for p in pendings), (
                        f"{fn.__name__} sm_90 TTGIR has non-zero warp_group_dot_wait pendings={pendings} with opts={opts}"
                    )

    # Negative control: verify the SM90 TTGIR pendings check catches the pipelined wgmma register-A UB on (8, 2).
    scan_const = base_tf32 | {"HAS_D": True, "G": 8, "BM": 64, "BP": 64, "BK": 64, "BN": 64}
    bad_pendings, _ = _compile_and_check_ptxas(
        mamba2_ssd._chunk_scan_fwd_kernel, scan_const, {"num_warps": 8, "num_stages": 2}, 90
    )
    assert any(p > 0 for p in bad_pendings), f"expected non-zero SM90 wgmma pendings at (8,2), got {bad_pendings}"


def test_resolve_launch_cfg_gates_maxnreg_to_sm10x():
    gated = {
        mamba2_ssd._chunk_scan_fwd_kernel: 255,
        mamba2_ssd._chunk_scan_bwd_dstates_kernel: 255,
        mamba2_ssd._bwd_dcb_kernel: 255,
        mamba2_ssd._bwd_db_kernel: 128,
    }
    assert dict(mamba2_ssd._SM10X_MAXNREG) == gated
    for fn in mamba2_ssd._ALL_TRITON_KERNELS:
        shipped = mamba2_ssd._LAUNCH_CFGS[fn]
        for cap in ((8, 0), (9, 0)):
            assert mamba2_ssd._resolve_launch_cfg(fn, capability=cap) == shipped
        assert mamba2_ssd._resolve_launch_cfg(fn, torch.device("cpu")) == shipped
        for cap in ((10, 0), (10, 3)):
            expected = {**shipped, "maxnreg": gated[fn]} if fn in gated else shipped
            assert mamba2_ssd._resolve_launch_cfg(fn, capability=cap) == expected

    # SM90 leaves _LAUNCH_CFGS unchanged (no maxnreg on gated kernels).
    for fn in gated:
        assert "maxnreg" not in mamba2_ssd._resolve_launch_cfg(fn, capability=(9, 0))
    assert mamba2_ssd._resolve_launch_cfg(mamba2_ssd._chunk_scan_fwd_kernel, capability=(9, 0)) == {
        "num_warps": 4,
        "num_stages": 1,
    }
    assert mamba2_ssd._resolve_launch_cfg(mamba2_ssd._chunk_scan_fwd_kernel, capability=(10, 3)) == {
        "num_warps": 4,
        "num_stages": 1,
        "maxnreg": 255,
    }

    # Device-query path and fp32 base_cfg overrides respect compute capability major 10.
    cuda0 = torch.device("cuda", 0)
    fp32_db = {"num_warps": 4, "num_stages": 2}
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
        assert mamba2_ssd._resolve_launch_cfg(mamba2_ssd._chunk_scan_bwd_dstates_kernel, cuda0) == {
            "num_warps": 4,
            "num_stages": 1,
            "maxnreg": 255,
        }
        assert mamba2_ssd._resolve_launch_cfg(mamba2_ssd._bwd_db_kernel, cuda0, base_cfg=fp32_db) == {
            "num_warps": 4,
            "num_stages": 2,
            "maxnreg": 128,
        }
    with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
        assert mamba2_ssd._resolve_launch_cfg(mamba2_ssd._chunk_scan_bwd_dstates_kernel, cuda0) == {
            "num_warps": 4,
            "num_stages": 1,
        }
        assert mamba2_ssd._resolve_launch_cfg(mamba2_ssd._bwd_db_kernel, cuda0, base_cfg=fp32_db) == fp32_db


def test_every_mamba2_launch_site_forwards_device_and_gates_sm10x():
    opt_keys = ("num_warps", "num_stages", "maxnreg", "num_ctas")
    gated = {
        mamba2_ssd._chunk_scan_fwd_kernel: 255,
        mamba2_ssd._chunk_scan_bwd_dstates_kernel: 255,
        mamba2_ssd._bwd_dcb_kernel: 255,
        mamba2_ssd._bwd_db_kernel: 128,
    }
    fp32_overrides = {
        mamba2_ssd._chunk_state_fwd_kernel: {"num_warps": 8, "num_stages": 3},
        mamba2_ssd._chunk_scan_fwd_kernel: {"num_warps": 8, "num_stages": 2},
        mamba2_ssd._chunk_scan_bwd_dstates_kernel: {"num_warps": 8, "num_stages": 3},
        mamba2_ssd._bwd_dcb_kernel: {"num_warps": 8, "num_stages": 2},
        mamba2_ssd._bwd_dc_kernel: {"num_warps": 8, "num_stages": 2},
        mamba2_ssd._bwd_db_kernel: {"num_warps": 4, "num_stages": 2},
        mamba2_ssd._bwd_dx_ddt_dda_dd_kernel: {"num_warps": 8, "num_stages": 2},
    }

    def _run_suite(capability: tuple[int, int]):
        launches: list[tuple[str, object, dict[str, int]]] = []
        passed_devices: list[tuple[object, object]] = []
        phase = ["bf16"]
        orig_resolve = mamba2_ssd._resolve_launch_cfg

        def _make_fake_run(kernel):
            def _fake_run(*_args, **_kwargs):
                launches.append((phase[0], kernel, {k: _kwargs[k] for k in opt_keys if k in _kwargs}))

            return _fake_run

        def _resolve_as_cuda(kernel, device=None, **kw):
            passed_devices.append((kernel, device))
            mapped = torch.device("cuda", 0) if device is not None and device.type == "cpu" else device
            return orig_resolve(kernel, mapped, **kw)

        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda, "get_device_capability", return_value=capability))
            stack.enter_context(patch.object(mamba2_ssd, "_resolve_launch_cfg", side_effect=_resolve_as_cuda))
            for k in mamba2_ssd._ALL_TRITON_KERNELS:
                stack.enter_context(patch.object(k, "run", _make_fake_run(k)))

            seq = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.int32)
            for tag, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
                phase[0] = tag
                for sq in (None, seq):
                    x = torch.randn(1, 16, 8, 8, dtype=dt, requires_grad=True)
                    dt_t = torch.randn(1, 16, 8, dtype=dt, requires_grad=True)
                    A = (-torch.ones(8, dtype=torch.float32)).requires_grad_(True)
                    B_t = torch.randn(1, 16, 2, 8, dtype=dt, requires_grad=True)
                    C_t = torch.randn(1, 16, 2, 8, dtype=dt, requires_grad=True)
                    D = torch.ones(8, dtype=dt, requires_grad=True)
                    bias = torch.zeros(8, dtype=torch.float32, requires_grad=True)
                    init = torch.zeros(1, 8, 8, 8, dtype=torch.float32, requires_grad=True) if sq is None else None
                    out, fin = mamba2_ssd.fused_mamba2_chunk_scan(
                        x,
                        dt_t,
                        A,
                        B_t,
                        C_t,
                        8,
                        D=D,
                        dt_bias=bias,
                        initial_states=init,
                        dt_softplus=True,
                        return_final_states=True,
                        seq_idx=sq,
                    )
                    (out.float().sum() + fin.sum()).backward()

            phase[0] = "norm"
            xn = torch.randn(1, 4, 64, dtype=torch.float32, requires_grad=True)
            gn = torch.randn(1, 4, 64, dtype=torch.bfloat16, requires_grad=True)
            wn = torch.ones(64, dtype=torch.bfloat16, requires_grad=True)
            mamba2_ssd.fused_grouped_gated_rmsnorm(xn, gn, wn, 32, 1e-5).float().sum().backward()

        return launches, passed_devices

    for cap in ((10, 3), (9, 0)):
        launches, passed_devices = _run_suite(cap)
        assert passed_devices and all(dev == torch.device("cpu") for _, dev in passed_devices), (
            f"launch site omitted or altered device on {cap}: {[k.__name__ for k, d in passed_devices if d != torch.device('cpu')]}"
        )
        launched_kernels = {k for _, k, _ in launches}
        assert launched_kernels == set(mamba2_ssd._ALL_TRITON_KERNELS)
        assert sum(1 for _, k, _ in launches if k is mamba2_ssd._bmm_cb_fwd_kernel) == 8
        assert len(launches) == len(passed_devices) == 54

        for tag, k, opts in launches:
            base = fp32_overrides[k] if tag == "fp32" and k in fp32_overrides else mamba2_ssd._LAUNCH_CFGS[k]
            expected = {**base, "maxnreg": gated[k]} if cap[0] == 10 and k in gated else base
            assert opts == expected, f"{k.__name__} ({tag}) on {cap}: got {opts}, expected {expected}"


def test_mamba2_routing_fallback_logging_and_warmup_rng(caplog):
    def _fake(shape, dtype=torch.bfloat16):
        return SimpleNamespace(
            is_cuda=True,
            dtype=dtype,
            shape=shape,
            ndim=len(shape),
            numel=lambda: int(torch.Size(shape).numel()),
            device=torch.device("cpu"),
        )

    x, dt, A, B_t, C_t = (
        _fake((1, 16, 4, 16)),
        _fake((1, 16, 4)),
        _fake((4,), torch.float32),
        _fake((1, 16, 2, 16)),
        _fake((1, 16, 2, 16)),
    )
    assert mamba2_chunk_scan_fallback_reason(x, dt, A, B_t, C_t, 16, None) is None
    assert "chunk_size=12" in mamba2_chunk_scan_fallback_reason(x, dt, A, B_t, C_t, 12, None)
    with patch.dict(os.environ, {"HALO_NEMOTRON_MAMBA_KERNELS": "0"}):
        assert mamba2_chunk_scan_fallback_reason(x, dt, A, B_t, C_t, 16, None) == "HALO_NEMOTRON_MAMBA_KERNELS=0"

    # Non-plain weight falls back cleanly on grouped gated RMSNorm.
    class _SubTensor(torch.Tensor):
        pass

    w_sub = torch.ones(64).as_subclass(_SubTensor)
    assert "non-plain weight" in grouped_gated_rmsnorm_fallback_reason(_fake((2, 64)), None, w_sub, 32)

    # _document_chunk_scan routes fp32 to eager grouped path and warns once on rank 0.
    nemotron_h._warned_fallbacks.clear()
    with patch.object(nemotron_h, "_grouped_chunk_scan", return_value=(torch.zeros(1, 8, 4, 16), None)) as eager_mock:
        fp32_x = _fake((1, 8, 4, 16), torch.float32)
        with caplog.at_level(logging.WARNING, logger=nemotron_h.__name__):
            for _ in range(2):
                nemotron_h._document_chunk_scan(
                    fp32_x, dt, A, B_t, C_t, 16, None, None, None, True, (0.0, float("inf")), False
                )
    assert eager_mock.call_count == 2
    warns = [r.getMessage() for r in caplog.records if "fp32 scan uses eager grouped path" in r.getMessage()]
    assert len(warns) == 1

    # Multi-doc seq_idx with return_final_states raises ValueError on the fused path too.
    sq_multi = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
    with patch.object(nemotron_h, "mamba2_chunk_scan_fallback_reason", return_value=None):
        with pytest.raises(ValueError, match="several documents"):
            nemotron_h._document_chunk_scan(
                x, dt, A, B_t, C_t, 16, None, None, None, True, (0.0, float("inf")), True, seq_idx=sq_multi
            )

    # Direct fused_mamba2_chunk_scan rejects seq_idx + initial_states together.
    with pytest.raises(ValueError, match="seq_idx and initial_states"):
        mamba2_ssd.fused_mamba2_chunk_scan(
            torch.zeros(1, 4, 4, 16),
            torch.zeros(1, 4, 4),
            -torch.ones(4),
            torch.zeros(1, 4, 2, 16),
            torch.zeros(1, 4, 2, 16),
            16,
            initial_states=torch.zeros(1, 4, 16, 16),
            seq_idx=sq_multi,
        )
    assert not hasattr(mamba2_ssd, "can_fuse_mamba2_chunk_scan")
    assert not hasattr(mamba2_ssd, "can_fuse_grouped_gated_rmsnorm")

    # warm_registered_kernels isolates CPU RNG state.
    def _rng_warmup(_model):
        torch.randn(16)
        torch.randint(0, 1000, (8,))

    mod = nn.Linear(4, 4)
    kernel_warmups.register_kernel_warmup(_rng_warmup)
    try:
        torch.manual_seed(1234)
        before = torch.get_rng_state().clone()
        kernel_warmups.warm_registered_kernels(mod)
        assert torch.equal(torch.get_rng_state(), before)
    finally:
        kernel_warmups._warmups.remove(_rng_warmup)


def test_canonicalize_seq_idx_memo_cache():
    mamba2_ssd._seq_idx_cache = None
    seq = torch.tensor([[0, 0, 1, 0, 0, 2]], dtype=torch.int32)
    c1 = mamba2_ssd._canonicalize_seq_idx(seq)
    assert torch.equal(c1, torch.tensor([[0, 0, 1, 2, 2, 3]], dtype=torch.int32))
    # Repeated call on the same unmodified tensor returns the exact cached tensor.
    c2 = mamba2_ssd._canonicalize_seq_idx(seq)
    assert c2 is c1

    # In-place mutation bumps _version and invalidates the cache.
    seq[0, 3] = 1
    c3 = mamba2_ssd._canonicalize_seq_idx(seq)
    assert c3 is not c1
    assert torch.equal(c3, torch.tensor([[0, 0, 1, 1, 2, 3]], dtype=torch.int32))

    # View with different shape does not collide with the cached full tensor.
    c_slice = mamba2_ssd._canonicalize_seq_idx(seq[:, :4])
    assert c_slice.shape == (1, 4)
    assert torch.equal(c_slice, torch.tensor([[0, 0, 1, 1]], dtype=torch.int32))

    # Inference mode bypasses caching so inference tensors never leak into training.
    mamba2_ssd._seq_idx_cache = None
    with torch.inference_mode():
        seq_inf = torch.tensor([[0, 1, 1]], dtype=torch.int32)
        c_inf = mamba2_ssd._canonicalize_seq_idx(seq_inf)
        assert torch.equal(c_inf, torch.tensor([[0, 1, 1]], dtype=torch.int32))
    assert mamba2_ssd._seq_idx_cache is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
