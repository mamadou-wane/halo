"""Modular fused LoRA linear fast paths: 4-contiguous-block stateless Philox4x dropout (128-bit coalesced, zero bool-mask
HBM traffic), in-place ``addmm_`` epilogues, shared-input multi-projection LoRA (2/3-way single-read dropout and fused
``dx`` accumulation), and fused gated-activation (SwiGLU / sigmoid-gate) + LoRA dropout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_BLOCK = 1024
_U32_SCALE = 4294967296.0


def uses_fused_lora() -> bool:
    return env_flag("HALO_FUSED_LORA", True)


@triton.jit
def _philox4x_u32(seed, pid, lane, BLOCK: tl.constexpr):
    return tl.randint4x(seed, (pid * BLOCK + lane).to(tl.uint32), n_rounds=10)


@triton.jit
def _p4x_thresh(p_thresh_f32):
    return tl.full((), p_thresh_f32, tl.float32).to(tl.uint32)


@triton.jit
def _drop_chunk(x_ptr, out_ptr, r, o, n_elems, t, inv_keep, FULL: tl.constexpr):
    if FULL:
        x = tl.load(x_ptr + o)
        tl.store(out_ptr + o, tl.where(r.to(tl.uint32) >= t, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype))
    else:
        m = o < n_elems
        x = tl.load(x_ptr + o, mask=m, other=0.0)
        tl.store(out_ptr + o, tl.where(r.to(tl.uint32) >= t, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype), mask=m)


@triton.jit(do_not_specialize=["n_elems", "p_thresh_f32", "inv_keep", "seed"])
def _philox4x_dropout_fwd_kernel(x_ptr, out_ptr, n_elems, p_thresh_f32, inv_keep, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK)
    t = _p4x_thresh(p_thresh_f32)
    o0 = tl.max_contiguous(tl.multiple_of(base + lane, 8), BLOCK)
    o1 = tl.max_contiguous(tl.multiple_of(base + BLOCK + lane, 8), BLOCK)
    o2 = tl.max_contiguous(tl.multiple_of(base + 2 * BLOCK + lane, 8), BLOCK)
    o3 = tl.max_contiguous(tl.multiple_of(base + 3 * BLOCK + lane, 8), BLOCK)
    if base + 4 * BLOCK <= n_elems:
        _drop_chunk(x_ptr, out_ptr, r0, o0, n_elems, t, inv_keep, True)
        _drop_chunk(x_ptr, out_ptr, r1, o1, n_elems, t, inv_keep, True)
        _drop_chunk(x_ptr, out_ptr, r2, o2, n_elems, t, inv_keep, True)
        _drop_chunk(x_ptr, out_ptr, r3, o3, n_elems, t, inv_keep, True)
    else:
        _drop_chunk(x_ptr, out_ptr, r0, o0, n_elems, t, inv_keep, False)
        _drop_chunk(x_ptr, out_ptr, r1, o1, n_elems, t, inv_keep, False)
        _drop_chunk(x_ptr, out_ptr, r2, o2, n_elems, t, inv_keep, False)
        _drop_chunk(x_ptr, out_ptr, r3, o3, n_elems, t, inv_keep, False)


@triton.jit
def _madd_chunk(dx_ptr, dxl_ptr, r, o, n_elems, t, inv_keep, FULL: tl.constexpr):
    if FULL:
        dx = tl.load(dx_ptr + o)
        dl = tl.load(dxl_ptr + o)
        out = dx.to(tl.float32) + tl.where(r.to(tl.uint32) >= t, dl.to(tl.float32) * inv_keep, 0.0)
        tl.store(dx_ptr + o, out.to(dx.dtype))
    else:
        m = o < n_elems
        dx = tl.load(dx_ptr + o, mask=m, other=0.0)
        dl = tl.load(dxl_ptr + o, mask=m, other=0.0)
        out = dx.to(tl.float32) + tl.where(r.to(tl.uint32) >= t, dl.to(tl.float32) * inv_keep, 0.0)
        tl.store(dx_ptr + o, out.to(dx.dtype), mask=m)


@triton.jit(do_not_specialize=["n_elems", "p_thresh_f32", "inv_keep", "seed"])
def _philox4x_masked_add_kernel(dx_ptr, dxl_ptr, n_elems, p_thresh_f32, inv_keep, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK)
    t = _p4x_thresh(p_thresh_f32)
    o0 = tl.max_contiguous(tl.multiple_of(base + lane, 8), BLOCK)
    o1 = tl.max_contiguous(tl.multiple_of(base + BLOCK + lane, 8), BLOCK)
    o2 = tl.max_contiguous(tl.multiple_of(base + 2 * BLOCK + lane, 8), BLOCK)
    o3 = tl.max_contiguous(tl.multiple_of(base + 3 * BLOCK + lane, 8), BLOCK)
    if base + 4 * BLOCK <= n_elems:
        _madd_chunk(dx_ptr, dxl_ptr, r0, o0, n_elems, t, inv_keep, True)
        _madd_chunk(dx_ptr, dxl_ptr, r1, o1, n_elems, t, inv_keep, True)
        _madd_chunk(dx_ptr, dxl_ptr, r2, o2, n_elems, t, inv_keep, True)
        _madd_chunk(dx_ptr, dxl_ptr, r3, o3, n_elems, t, inv_keep, True)
    else:
        _madd_chunk(dx_ptr, dxl_ptr, r0, o0, n_elems, t, inv_keep, False)
        _madd_chunk(dx_ptr, dxl_ptr, r1, o1, n_elems, t, inv_keep, False)
        _madd_chunk(dx_ptr, dxl_ptr, r2, o2, n_elems, t, inv_keep, False)
        _madd_chunk(dx_ptr, dxl_ptr, r3, o3, n_elems, t, inv_keep, False)


@triton.jit
def _mdrop_chunk(
    x_ptr, y0_ptr, y1_ptr, y2_ptr, ra, rb, rc, o, n_elems, t, inv_keep, N_OUT: tl.constexpr, FULL: tl.constexpr
):
    if FULL:
        x = tl.load(x_ptr + o)
        xs = x.to(tl.float32) * inv_keep
        tl.store(y0_ptr + o, tl.where(ra.to(tl.uint32) >= t, xs, 0.0).to(x.dtype))
        tl.store(y1_ptr + o, tl.where(rb.to(tl.uint32) >= t, xs, 0.0).to(x.dtype))
        if N_OUT == 3:
            tl.store(y2_ptr + o, tl.where(rc.to(tl.uint32) >= t, xs, 0.0).to(x.dtype))
    else:
        m = o < n_elems
        x = tl.load(x_ptr + o, mask=m, other=0.0)
        xs = x.to(tl.float32) * inv_keep
        tl.store(y0_ptr + o, tl.where(ra.to(tl.uint32) >= t, xs, 0.0).to(x.dtype), mask=m)
        tl.store(y1_ptr + o, tl.where(rb.to(tl.uint32) >= t, xs, 0.0).to(x.dtype), mask=m)
        if N_OUT == 3:
            tl.store(y2_ptr + o, tl.where(rc.to(tl.uint32) >= t, xs, 0.0).to(x.dtype), mask=m)


@triton.jit(do_not_specialize=["n_elems", "p_thresh_f32", "inv_keep", "s0", "s1", "s2"])
def _multi_philox4x_dropout_fwd_kernel(
    x_ptr,
    y0_ptr,
    y1_ptr,
    y2_ptr,
    n_elems,
    p_thresh_f32,
    inv_keep,
    s0,
    s1,
    s2,
    N_OUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    t = _p4x_thresh(p_thresh_f32)
    a0, a1, a2, a3 = _philox4x_u32(s0, pid, lane, BLOCK)
    b0, b1, b2, b3 = _philox4x_u32(s1, pid, lane, BLOCK)
    if N_OUT == 3:
        c0, c1, c2, c3 = _philox4x_u32(s2, pid, lane, BLOCK)
    else:
        c0, c1, c2, c3 = 0, 0, 0, 0
    o0 = tl.max_contiguous(tl.multiple_of(base + lane, 8), BLOCK)
    o1 = tl.max_contiguous(tl.multiple_of(base + BLOCK + lane, 8), BLOCK)
    o2 = tl.max_contiguous(tl.multiple_of(base + 2 * BLOCK + lane, 8), BLOCK)
    o3 = tl.max_contiguous(tl.multiple_of(base + 3 * BLOCK + lane, 8), BLOCK)
    if base + 4 * BLOCK <= n_elems:
        _mdrop_chunk(x_ptr, y0_ptr, y1_ptr, y2_ptr, a0, b0, c0, o0, n_elems, t, inv_keep, N_OUT, True)
        _mdrop_chunk(x_ptr, y0_ptr, y1_ptr, y2_ptr, a1, b1, c1, o1, n_elems, t, inv_keep, N_OUT, True)
        _mdrop_chunk(x_ptr, y0_ptr, y1_ptr, y2_ptr, a2, b2, c2, o2, n_elems, t, inv_keep, N_OUT, True)
        _mdrop_chunk(x_ptr, y0_ptr, y1_ptr, y2_ptr, a3, b3, c3, o3, n_elems, t, inv_keep, N_OUT, True)
    else:
        _mdrop_chunk(x_ptr, y0_ptr, y1_ptr, y2_ptr, a0, b0, c0, o0, n_elems, t, inv_keep, N_OUT, False)
        _mdrop_chunk(x_ptr, y0_ptr, y1_ptr, y2_ptr, a1, b1, c1, o1, n_elems, t, inv_keep, N_OUT, False)
        _mdrop_chunk(x_ptr, y0_ptr, y1_ptr, y2_ptr, a2, b2, c2, o2, n_elems, t, inv_keep, N_OUT, False)
        _mdrop_chunk(x_ptr, y0_ptr, y1_ptr, y2_ptr, a3, b3, c3, o3, n_elems, t, inv_keep, N_OUT, False)


@triton.jit
def _mmadd_chunk(
    dx_ptr, l0_ptr, l1_ptr, l2_ptr, ra, rb, rc, o, n_elems, t, inv_keep, N_IN: tl.constexpr, FULL: tl.constexpr
):
    if FULL:
        dx = tl.load(dx_ptr + o)
        acc = dx.to(tl.float32)
        acc += tl.where(ra.to(tl.uint32) >= t, tl.load(l0_ptr + o).to(tl.float32) * inv_keep, 0.0)
        acc += tl.where(rb.to(tl.uint32) >= t, tl.load(l1_ptr + o).to(tl.float32) * inv_keep, 0.0)
        if N_IN == 3:
            acc += tl.where(rc.to(tl.uint32) >= t, tl.load(l2_ptr + o).to(tl.float32) * inv_keep, 0.0)
        tl.store(dx_ptr + o, acc.to(dx.dtype))
    else:
        m = o < n_elems
        dx = tl.load(dx_ptr + o, mask=m, other=0.0)
        acc = dx.to(tl.float32)
        acc += tl.where(ra.to(tl.uint32) >= t, tl.load(l0_ptr + o, mask=m, other=0.0).to(tl.float32) * inv_keep, 0.0)
        acc += tl.where(rb.to(tl.uint32) >= t, tl.load(l1_ptr + o, mask=m, other=0.0).to(tl.float32) * inv_keep, 0.0)
        if N_IN == 3:
            acc += tl.where(
                rc.to(tl.uint32) >= t, tl.load(l2_ptr + o, mask=m, other=0.0).to(tl.float32) * inv_keep, 0.0
            )
        tl.store(dx_ptr + o, acc.to(dx.dtype), mask=m)


@triton.jit(do_not_specialize=["n_elems", "p_thresh_f32", "inv_keep", "s0", "s1", "s2"])
def _multi_philox4x_masked_add_kernel(
    dx_ptr,
    l0_ptr,
    l1_ptr,
    l2_ptr,
    n_elems,
    p_thresh_f32,
    inv_keep,
    s0,
    s1,
    s2,
    N_IN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    t = _p4x_thresh(p_thresh_f32)
    a0, a1, a2, a3 = _philox4x_u32(s0, pid, lane, BLOCK)
    b0, b1, b2, b3 = _philox4x_u32(s1, pid, lane, BLOCK)
    if N_IN == 3:
        c0, c1, c2, c3 = _philox4x_u32(s2, pid, lane, BLOCK)
    else:
        c0, c1, c2, c3 = 0, 0, 0, 0
    o0 = tl.max_contiguous(tl.multiple_of(base + lane, 8), BLOCK)
    o1 = tl.max_contiguous(tl.multiple_of(base + BLOCK + lane, 8), BLOCK)
    o2 = tl.max_contiguous(tl.multiple_of(base + 2 * BLOCK + lane, 8), BLOCK)
    o3 = tl.max_contiguous(tl.multiple_of(base + 3 * BLOCK + lane, 8), BLOCK)
    if base + 4 * BLOCK <= n_elems:
        _mmadd_chunk(dx_ptr, l0_ptr, l1_ptr, l2_ptr, a0, b0, c0, o0, n_elems, t, inv_keep, N_IN, True)
        _mmadd_chunk(dx_ptr, l0_ptr, l1_ptr, l2_ptr, a1, b1, c1, o1, n_elems, t, inv_keep, N_IN, True)
        _mmadd_chunk(dx_ptr, l0_ptr, l1_ptr, l2_ptr, a2, b2, c2, o2, n_elems, t, inv_keep, N_IN, True)
        _mmadd_chunk(dx_ptr, l0_ptr, l1_ptr, l2_ptr, a3, b3, c3, o3, n_elems, t, inv_keep, N_IN, True)
    else:
        _mmadd_chunk(dx_ptr, l0_ptr, l1_ptr, l2_ptr, a0, b0, c0, o0, n_elems, t, inv_keep, N_IN, False)
        _mmadd_chunk(dx_ptr, l0_ptr, l1_ptr, l2_ptr, a1, b1, c1, o1, n_elems, t, inv_keep, N_IN, False)
        _mmadd_chunk(dx_ptr, l0_ptr, l1_ptr, l2_ptr, a2, b2, c2, o2, n_elems, t, inv_keep, N_IN, False)
        _mmadd_chunk(dx_ptr, l0_ptr, l1_ptr, l2_ptr, a3, b3, c3, o3, n_elems, t, inv_keep, N_IN, False)


@triton.jit
def _gact_fwd_chunk(
    a_ptr,
    b_ptr,
    y_ptr,
    yd_ptr,
    r,
    o,
    n_elems,
    t,
    inv_keep,
    IS_SWIGLU: tl.constexpr,
    HAS_DROP: tl.constexpr,
    FULL: tl.constexpr,
):
    if FULL:
        a = tl.load(a_ptr + o)
        b = tl.load(b_ptr + o)
    else:
        m = o < n_elems
        a = tl.load(a_ptr + o, mask=m, other=0.0)
        b = tl.load(b_ptr + o, mask=m, other=0.0)
    af = a.to(tl.float32)
    s = tl.sigmoid(af)
    yb = (((af * s) if IS_SWIGLU else s) * b.to(tl.float32)).to(a.dtype)
    if FULL:
        tl.store(y_ptr + o, yb)
        if HAS_DROP:
            tl.store(yd_ptr + o, tl.where(r.to(tl.uint32) >= t, yb.to(tl.float32) * inv_keep, 0.0).to(a.dtype))
    else:
        tl.store(y_ptr + o, yb, mask=m)
        if HAS_DROP:
            tl.store(yd_ptr + o, tl.where(r.to(tl.uint32) >= t, yb.to(tl.float32) * inv_keep, 0.0).to(a.dtype), mask=m)


@triton.jit(do_not_specialize=["n_elems", "p_thresh_f32", "inv_keep", "seed"])
def _gated_act_philox4x_fwd_kernel(
    a_ptr, b_ptr, y_ptr, yd_ptr, n_elems, p_thresh_f32, inv_keep, seed,
    IS_SWIGLU: tl.constexpr, HAS_DROP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    if HAS_DROP:
        r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK)
        t = _p4x_thresh(p_thresh_f32)
    else:
        r0, r1, r2, r3 = 0, 0, 0, 0
        t = 0
    o0 = tl.max_contiguous(tl.multiple_of(base + lane, 8), BLOCK)
    o1 = tl.max_contiguous(tl.multiple_of(base + BLOCK + lane, 8), BLOCK)
    o2 = tl.max_contiguous(tl.multiple_of(base + 2 * BLOCK + lane, 8), BLOCK)
    o3 = tl.max_contiguous(tl.multiple_of(base + 3 * BLOCK + lane, 8), BLOCK)
    if base + 4 * BLOCK <= n_elems:
        _gact_fwd_chunk(a_ptr, b_ptr, y_ptr, yd_ptr, r0, o0, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, True)
        _gact_fwd_chunk(a_ptr, b_ptr, y_ptr, yd_ptr, r1, o1, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, True)
        _gact_fwd_chunk(a_ptr, b_ptr, y_ptr, yd_ptr, r2, o2, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, True)
        _gact_fwd_chunk(a_ptr, b_ptr, y_ptr, yd_ptr, r3, o3, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, True)
    else:
        _gact_fwd_chunk(a_ptr, b_ptr, y_ptr, yd_ptr, r0, o0, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, False)
        _gact_fwd_chunk(a_ptr, b_ptr, y_ptr, yd_ptr, r1, o1, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, False)
        _gact_fwd_chunk(a_ptr, b_ptr, y_ptr, yd_ptr, r2, o2, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, False)
        _gact_fwd_chunk(a_ptr, b_ptr, y_ptr, yd_ptr, r3, o3, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, False)


@triton.jit
def _gact_bwd_chunk(
    a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r, o, n_elems, t, inv_keep,
    IS_SWIGLU: tl.constexpr, HAS_DROP: tl.constexpr, FULL: tl.constexpr,
):  # fmt: skip
    if FULL:
        a = tl.load(a_ptr + o)
        b = tl.load(b_ptr + o)
        dxb = tl.load(dxb_ptr + o).to(tl.float32)
        dxl = tl.load(dxl_ptr + o).to(tl.float32) if HAS_DROP else 0.0
    else:
        m = o < n_elems
        a = tl.load(a_ptr + o, mask=m, other=0.0)
        b = tl.load(b_ptr + o, mask=m, other=0.0)
        dxb = tl.load(dxb_ptr + o, mask=m, other=0.0).to(tl.float32)
        dxl = tl.load(dxl_ptr + o, mask=m, other=0.0).to(tl.float32) if HAS_DROP else 0.0
    dy = (dxb + tl.where(r.to(tl.uint32) >= t, dxl * inv_keep, 0.0)) if HAS_DROP else dxb
    af = a.to(tl.float32)
    s = tl.sigmoid(af)
    if IS_SWIGLU:
        g = af * s
        dg = s * (1.0 + af * (1.0 - s))
    else:
        g = s
        dg = s * (1.0 - s)
    da = (dy * b.to(tl.float32) * dg).to(a.dtype)
    db = (dy * g).to(b.dtype)
    if FULL:
        tl.store(da_ptr + o, da)
        tl.store(db_ptr + o, db)
    else:
        tl.store(da_ptr + o, da, mask=m)
        tl.store(db_ptr + o, db, mask=m)


@triton.jit(do_not_specialize=["n_elems", "p_thresh_f32", "inv_keep", "seed"])
def _gated_act_philox4x_bwd_kernel(
    a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, n_elems, p_thresh_f32, inv_keep, seed,
    IS_SWIGLU: tl.constexpr, HAS_DROP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    if HAS_DROP:
        r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK)
        t = _p4x_thresh(p_thresh_f32)
    else:
        r0, r1, r2, r3 = 0, 0, 0, 0
        t = 0
    o0 = tl.max_contiguous(tl.multiple_of(base + lane, 8), BLOCK)
    o1 = tl.max_contiguous(tl.multiple_of(base + BLOCK + lane, 8), BLOCK)
    o2 = tl.max_contiguous(tl.multiple_of(base + 2 * BLOCK + lane, 8), BLOCK)
    o3 = tl.max_contiguous(tl.multiple_of(base + 3 * BLOCK + lane, 8), BLOCK)
    if base + 4 * BLOCK <= n_elems:
        _gact_bwd_chunk(
            a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r0, o0, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, True
        )
        _gact_bwd_chunk(
            a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r1, o1, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, True
        )
        _gact_bwd_chunk(
            a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r2, o2, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, True
        )
        _gact_bwd_chunk(
            a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r3, o3, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, True
        )
    else:
        _gact_bwd_chunk(
            a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r0, o0, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, False
        )
        _gact_bwd_chunk(
            a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r1, o1, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, False
        )
        _gact_bwd_chunk(
            a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r2, o2, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, False
        )
        _gact_bwd_chunk(
            a_ptr, b_ptr, dxb_ptr, dxl_ptr, da_ptr, db_ptr, r3, o3, n_elems, t, inv_keep, IS_SWIGLU, HAS_DROP, False
        )


def _philox_dropout_fwd(x2d: torch.Tensor, p: float, seed: int) -> torch.Tensor:
    out = torch.empty_like(x2d)
    n_elems = x2d.numel()
    if n_elems > 0:
        grid = (triton.cdiv(n_elems, 4 * _BLOCK),)
        _philox4x_dropout_fwd_kernel[grid](
            x2d, out, n_elems, float(p * _U32_SCALE), float(1.0 / (1.0 - p)), int(seed), BLOCK=_BLOCK, num_warps=8
        )
    return out


def _philox_masked_add_(dx: torch.Tensor, dxl: torch.Tensor, p: float, seed: int) -> None:
    n_elems = dx.numel()
    if n_elems > 0:
        grid = (triton.cdiv(n_elems, 4 * _BLOCK),)
        _philox4x_masked_add_kernel[grid](
            dx, dxl, n_elems, float(p * _U32_SCALE), float(1.0 / (1.0 - p)), int(seed), BLOCK=_BLOCK, num_warps=8
        )


def _draw_seed() -> int:
    return int(torch.randint(0, 2**31 - 1, (1,)).item())


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base_w, base_b, lora_a, lora_b, scaling: float, dropout_p: float) -> torch.Tensor:
        shape = x.shape
        K, N = shape[-1], base_w.shape[0]
        x2d = x.reshape(-1, K)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = x2d.shape[0]
        if M == 0:
            out = torch.empty((0, N), device=x.device, dtype=x.dtype)
            x_drop, h, seed = x2d, torch.empty((0, lora_a.shape[0]), device=x.device, dtype=x.dtype), 0
        else:
            out = torch.addmm(base_b, x2d, base_w.t()) if base_b is not None else torch.mm(x2d, base_w.t())
            if dropout_p > 0.0:
                seed = _draw_seed()
                x_drop = _philox_dropout_fwd(x2d, dropout_p, seed)
            else:
                seed, x_drop = 0, x2d
            h = torch.mm(x_drop, lora_a.t())
            out.addmm_(h, lora_b.t(), beta=1.0, alpha=float(scaling))
        ctx.save_for_backward(x2d if base_w.requires_grad else None, x_drop, base_w, lora_a, lora_b, h)
        ctx.meta = (shape, float(scaling), float(dropout_p), seed, base_b is not None)
        return out.view(*shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d_orig, x_drop, base_w, lora_a, lora_b, h = ctx.saved_tensors
        shape, scaling, dropout_p, seed, has_bias = ctx.meta
        N, K = base_w.shape
        M = x_drop.shape[0]
        dout = grad_out.reshape(-1, N)
        if not dout.is_contiguous():
            dout = dout.contiguous()
        need_x, need_w, need_b, need_a, need_lb = ctx.needs_input_grad[:5]
        dx = dw = db = da = dlb = None
        if M == 0:
            if need_x:
                dx = torch.empty((0, K), device=x_drop.device, dtype=x_drop.dtype)
            if need_w:
                dw = torch.zeros_like(base_w)
            if has_bias and need_b:
                db = torch.zeros((N,), device=x_drop.device, dtype=x_drop.dtype)
            if need_a:
                da = torch.zeros_like(lora_a)
            if need_lb:
                dlb = torch.zeros_like(lora_b)
        else:
            if need_lb:
                dlb = torch.mm(dout.t(), h * scaling)
            dh = None
            if need_a or need_x:
                dh = torch.mm(dout, lora_b)
                dh.mul_(scaling)
            if need_a:
                da = torch.mm(dh.t(), x_drop)
            if need_x:
                dx = torch.mm(dout, base_w)
                if dropout_p > 0.0:
                    _philox_masked_add_(dx, torch.mm(dh, lora_a), dropout_p, seed)
                else:
                    dx.addmm_(dh, lora_a, beta=1.0, alpha=1.0)
            if need_w:
                dw = torch.mm(dout.t(), x2d_orig)
            if has_bias and need_b:
                db = dout.sum(dim=0)
        return (dx.view(shape) if dx is not None else None), dw, db, da, dlb, None, None


class _FusedLoraMultiLinear(torch.autograd.Function):
    """Shared-input 2- or 3-way fused LoRA (+ optional trailing plain linear): single read of ``x`` for multi-seed
    Philox dropout and in-place ``addmm_`` + multi-seed masked-add for ``dx`` (zero autograd ``add`` kernels)."""

    @staticmethod
    def forward(ctx, x, n_lora: int, has_extra: bool, dropout_p: float, scalings: tuple[float, ...], *tensors):
        # tensors: per LoRA i in range(n_lora): (bw_i, bb_i, la_i, lb_i), then optional (extra_w, extra_b).
        shape = x.shape
        K = shape[-1]
        x2d = x.reshape(-1, K)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = x2d.shape[0]
        bws = [tensors[4 * i] for i in range(n_lora)]
        bbs = [tensors[4 * i + 1] for i in range(n_lora)]
        las = [tensors[4 * i + 2] for i in range(n_lora)]
        lbs = [tensors[4 * i + 3] for i in range(n_lora)]
        ew, eb = (tensors[4 * n_lora], tensors[4 * n_lora + 1]) if has_extra else (None, None)

        outs: list[torch.Tensor] = []
        hs: list[torch.Tensor] = []
        if M == 0:
            x_drops = [x2d] * n_lora
            seeds = [0] * n_lora
            for i in range(n_lora):
                outs.append(torch.empty((0, bws[i].shape[0]), device=x.device, dtype=x.dtype))
                hs.append(torch.empty((0, las[i].shape[0]), device=x.device, dtype=x.dtype))
            if has_extra:
                outs.append(torch.empty((0, ew.shape[0]), device=x.device, dtype=x.dtype))
        else:
            if dropout_p > 0.0:
                seeds = [_draw_seed() for _ in range(n_lora)]
                x_drops = [torch.empty_like(x2d) for _ in range(n_lora)]
                n_elems = x2d.numel()
                grid = (triton.cdiv(n_elems, 4 * _BLOCK),)
                _multi_philox4x_dropout_fwd_kernel[grid](
                    x2d,
                    x_drops[0],
                    x_drops[1],
                    x_drops[2] if n_lora == 3 else x_drops[1],
                    n_elems,
                    float(p_thresh := dropout_p * _U32_SCALE),
                    float(1.0 / (1.0 - dropout_p)),
                    seeds[0],
                    seeds[1],
                    seeds[2] if n_lora == 3 else 0,
                    N_OUT=n_lora,
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
                del p_thresh
            else:
                seeds, x_drops = [0] * n_lora, [x2d] * n_lora
            for i in range(n_lora):
                out = torch.addmm(bbs[i], x2d, bws[i].t()) if bbs[i] is not None else torch.mm(x2d, bws[i].t())
                h = torch.mm(x_drops[i], las[i].t())
                out.addmm_(h, lbs[i].t(), beta=1.0, alpha=float(scalings[i]))
                outs.append(out)
                hs.append(h)
            if has_extra:
                outs.append(torch.addmm(eb, x2d, ew.t()) if eb is not None else torch.mm(x2d, ew.t()))

        need_orig = any(w.requires_grad for w in bws) or (has_extra and ew.requires_grad)
        saved: list[torch.Tensor | None] = [x2d if need_orig else None]
        saved.extend(x_drops)
        saved.extend(hs)
        saved.extend(bws)
        saved.extend(las)
        saved.extend(lbs)
        if has_extra:
            saved.append(ew)
        ctx.save_for_backward(*saved)
        ctx.meta = (
            shape,
            n_lora,
            has_extra,
            float(dropout_p),
            scalings,
            tuple(seeds),
            tuple(b is not None for b in bbs),
            eb is not None,
        )
        return tuple(o.view(*shape[:-1], o.shape[-1]) for o in outs)

    @staticmethod
    def backward(ctx, *grad_outs):
        shape, n_lora, has_extra, dropout_p, scalings, seeds, has_bbs, has_eb = ctx.meta
        saved = ctx.saved_tensors
        x2d_orig = saved[0]
        x_drops = saved[1 : 1 + n_lora]
        hs = saved[1 + n_lora : 1 + 2 * n_lora]
        bws = saved[1 + 2 * n_lora : 1 + 3 * n_lora]
        las = saved[1 + 3 * n_lora : 1 + 4 * n_lora]
        lbs = saved[1 + 4 * n_lora : 1 + 5 * n_lora]
        ew = saved[1 + 5 * n_lora] if has_extra else None

        K = bws[0].shape[1]
        M = x_drops[0].shape[0]
        needs = ctx.needs_input_grad
        need_x = needs[0]
        t_needs = needs[5:]  # starts after (x, n_lora, has_extra, dropout_p, scalings)
        dx: torch.Tensor | None = None
        t_grads: list[torch.Tensor | None] = [None] * len(t_needs)

        if M == 0:
            if need_x:
                dx = torch.empty((0, K), device=x_drops[0].device, dtype=x_drops[0].dtype)
            for i in range(n_lora):
                if t_needs[4 * i]:
                    t_grads[4 * i] = torch.zeros_like(bws[i])
                if has_bbs[i] and t_needs[4 * i + 1]:
                    t_grads[4 * i + 1] = torch.zeros((bws[i].shape[0],), device=bws[i].device, dtype=bws[i].dtype)
                if t_needs[4 * i + 2]:
                    t_grads[4 * i + 2] = torch.zeros_like(las[i])
                if t_needs[4 * i + 3]:
                    t_grads[4 * i + 3] = torch.zeros_like(lbs[i])
            if has_extra:
                if t_needs[4 * n_lora]:
                    t_grads[4 * n_lora] = torch.zeros_like(ew)
                if has_eb and t_needs[4 * n_lora + 1]:
                    t_grads[4 * n_lora + 1] = torch.zeros((ew.shape[0],), device=ew.device, dtype=ew.dtype)
        else:
            dxls: list[torch.Tensor] = []
            for i in range(n_lora):
                go = grad_outs[i]
                if go is None:
                    if dropout_p > 0.0 and need_x:
                        dxls.append(torch.zeros((M, K), device=x_drops[0].device, dtype=x_drops[0].dtype))
                    continue
                dout = go.reshape(-1, bws[i].shape[0])
                if not dout.is_contiguous():
                    dout = dout.contiguous()
                n_bw, n_bb, n_la, n_lb = t_needs[4 * i : 4 * i + 4]
                if n_lb:
                    t_grads[4 * i + 3] = torch.mm(dout.t(), hs[i] * scalings[i])
                dh = None
                if n_la or need_x:
                    dh = torch.mm(dout, lbs[i])
                    dh.mul_(scalings[i])
                if n_la:
                    t_grads[4 * i + 2] = torch.mm(dh.t(), x_drops[i])
                if need_x:
                    if dx is None:
                        dx = torch.mm(dout, bws[i])
                    else:
                        dx.addmm_(dout, bws[i], beta=1.0, alpha=1.0)
                    if dropout_p > 0.0:
                        dxls.append(torch.mm(dh, las[i]))
                    else:
                        dx.addmm_(dh, las[i], beta=1.0, alpha=1.0)
                if n_bw:
                    t_grads[4 * i] = torch.mm(dout.t(), x2d_orig)
                if has_bbs[i] and n_bb:
                    t_grads[4 * i + 1] = dout.sum(dim=0)
            if has_extra and grad_outs[n_lora] is not None:
                dout_e = grad_outs[n_lora].reshape(-1, ew.shape[0])
                if not dout_e.is_contiguous():
                    dout_e = dout_e.contiguous()
                if need_x:
                    if dx is None:
                        dx = torch.mm(dout_e, ew)
                    else:
                        dx.addmm_(dout_e, ew, beta=1.0, alpha=1.0)
                if t_needs[4 * n_lora]:
                    t_grads[4 * n_lora] = torch.mm(dout_e.t(), x2d_orig)
                if has_eb and t_needs[4 * n_lora + 1]:
                    t_grads[4 * n_lora + 1] = dout_e.sum(dim=0)
            if need_x and dropout_p > 0.0 and dx is not None:
                n_elems = dx.numel()
                grid = (triton.cdiv(n_elems, 4 * _BLOCK),)
                _multi_philox4x_masked_add_kernel[grid](
                    dx,
                    dxls[0],
                    dxls[1],
                    dxls[2] if n_lora == 3 else dxls[1],
                    n_elems,
                    float(dropout_p * _U32_SCALE),
                    float(1.0 / (1.0 - dropout_p)),
                    seeds[0],
                    seeds[1],
                    seeds[2] if n_lora == 3 else 0,
                    N_IN=n_lora,
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
        return (dx.view(shape) if dx is not None else None), None, None, None, None, *t_grads


class _FusedGatedLoraLinear(torch.autograd.Function):
    """Fused ``((silu(a) if is_swiglu else sigmoid(a)) * b) -> LoRA linear``: computes activation + Philox dropout in
    one pass and folds backward masked-add into activation backward without ever materializing ``d_act``."""

    @staticmethod
    def forward(ctx, a, b, base_w, base_b, lora_a, lora_b, scaling: float, dropout_p: float, is_swiglu: bool):
        shape = a.shape
        K, N = shape[-1], base_w.shape[0]
        a2d = a.reshape(-1, K)
        b2d = b.reshape(-1, K)
        if not a2d.is_contiguous():
            a2d = a2d.contiguous()
        if not b2d.is_contiguous():
            b2d = b2d.contiguous()
        M = a2d.shape[0]
        if M == 0:
            out = torch.empty((0, N), device=a.device, dtype=a.dtype)
            y, y_drop, h, seed = a2d, a2d, torch.empty((0, lora_a.shape[0]), device=a.device, dtype=a.dtype), 0
        else:
            has_drop = dropout_p > 0.0
            seed = _draw_seed() if has_drop else 0
            y = torch.empty_like(a2d)
            y_drop = torch.empty_like(a2d) if has_drop else y
            n_elems = a2d.numel()
            grid = (triton.cdiv(n_elems, 4 * _BLOCK),)
            _gated_act_philox4x_fwd_kernel[grid](
                a2d,
                b2d,
                y,
                y_drop,
                n_elems,
                float(dropout_p * _U32_SCALE) if has_drop else 0.0,
                float(1.0 / (1.0 - dropout_p)) if has_drop else 1.0,
                seed,
                IS_SWIGLU=is_swiglu,
                HAS_DROP=has_drop,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            out = torch.addmm(base_b, y, base_w.t()) if base_b is not None else torch.mm(y, base_w.t())
            h = torch.mm(y_drop, lora_a.t())
            out.addmm_(h, lora_b.t(), beta=1.0, alpha=float(scaling))
        ctx.save_for_backward(a2d, b2d, y if base_w.requires_grad else None, y_drop, base_w, lora_a, lora_b, h)
        ctx.meta = (shape, float(scaling), float(dropout_p), seed, base_b is not None, bool(is_swiglu))
        return out.view(*shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a2d, b2d, y_orig, y_drop, base_w, lora_a, lora_b, h = ctx.saved_tensors
        shape, scaling, dropout_p, seed, has_bias, is_swiglu = ctx.meta
        N, K = base_w.shape
        M = a2d.shape[0]
        dout = grad_out.reshape(-1, N)
        if not dout.is_contiguous():
            dout = dout.contiguous()
        need_a_in, need_b_in, need_w, need_bb, need_la, need_lb = ctx.needs_input_grad[:6]
        da_in = db_in = dw = dbb = dla = dlb = None
        if M == 0:
            if need_a_in:
                da_in = torch.empty((0, K), device=a2d.device, dtype=a2d.dtype)
            if need_b_in:
                db_in = torch.empty((0, K), device=b2d.device, dtype=b2d.dtype)
            if need_w:
                dw = torch.zeros_like(base_w)
            if has_bias and need_bb:
                dbb = torch.zeros((N,), device=a2d.device, dtype=a2d.dtype)
            if need_la:
                dla = torch.zeros_like(lora_a)
            if need_lb:
                dlb = torch.zeros_like(lora_b)
        else:
            if need_lb:
                dlb = torch.mm(dout.t(), h * scaling)
            dh = None
            if need_la or need_a_in or need_b_in:
                dh = torch.mm(dout, lora_b)
                dh.mul_(scaling)
            if need_la:
                dla = torch.mm(dh.t(), y_drop)
            if need_a_in or need_b_in:
                has_drop = dropout_p > 0.0
                dxb = torch.mm(dout, base_w)
                if has_drop:
                    dxl = torch.mm(dh, lora_a)
                else:
                    dxb.addmm_(dh, lora_a, beta=1.0, alpha=1.0)
                    dxl = dxb
                da_in = torch.empty_like(a2d)
                db_in = torch.empty_like(b2d)
                n_elems = a2d.numel()
                grid = (triton.cdiv(n_elems, 4 * _BLOCK),)
                _gated_act_philox4x_bwd_kernel[grid](
                    a2d,
                    b2d,
                    dxb,
                    dxl,
                    da_in,
                    db_in,
                    n_elems,
                    float(dropout_p * _U32_SCALE) if has_drop else 0.0,
                    float(1.0 / (1.0 - dropout_p)) if has_drop else 1.0,
                    seed,
                    IS_SWIGLU=is_swiglu,
                    HAS_DROP=has_drop,
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
            if need_w:
                dw = torch.mm(dout.t(), y_orig)
            if has_bias and need_bb:
                dbb = dout.sum(dim=0)
        return (
            da_in.view(shape) if (need_a_in and da_in is not None) else None,
            db_in.view(shape) if (need_b_in and db_in is not None) else None,
            dw,
            dbb,
            dla,
            dlb,
            None,
            None,
            None,
        )


def fused_lora_linear(
    x: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
) -> torch.Tensor:
    return _FusedLoraLinear.apply(x, base_w, base_b, lora_a, lora_b, float(scaling), float(dropout_p))


def fused_lora_multi_linear(
    x: torch.Tensor,
    projs: tuple[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float], ...],
    dropout_p: float,
    *,
    extra: tuple[torch.Tensor, torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run 2 or 3 shared-input LoRA projections (plus an optional plain linear) in one autograd step."""
    flat: list[torch.Tensor | None] = []
    scalings: list[float] = []
    for bw, bb, la, lb, sc in projs:
        flat.extend((bw, bb, la, lb))
        scalings.append(float(sc))
    if extra is not None:
        flat.extend(extra)
    return _FusedLoraMultiLinear.apply(x, len(projs), extra is not None, float(dropout_p), tuple(scalings), *flat)


def fused_gated_lora_linear(
    a: torch.Tensor,
    b: torch.Tensor,
    base_w: torch.Tensor,
    base_b: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
    *,
    is_swiglu: bool,
) -> torch.Tensor:
    return _FusedGatedLoraLinear.apply(
        a, b, base_w, base_b, lora_a, lora_b, float(scaling), float(dropout_p), is_swiglu
    )


def warm_fused_lora_kernels(*, device: torch.device, dtype: torch.dtype) -> None:
    """Precompile every 1D Philox4x LoRA binary (shape-invariant across all M, K, N, R)."""
    if not uses_fused_lora() or device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return
    x = torch.randn((4, 16), device=device, dtype=dtype, requires_grad=True)
    b = torch.randn((4, 16), device=device, dtype=dtype, requires_grad=True)
    bw = torch.randn((16, 16), device=device, dtype=dtype)
    la = torch.randn((8, 16), device=device, dtype=dtype, requires_grad=True)
    lb = torch.zeros((16, 8), device=device, dtype=dtype, requires_grad=True)
    fused_lora_linear(x, bw, None, la, lb, 2.0, 0.05).sum().backward()
    for n_way in (2, 3):
        outs = fused_lora_multi_linear(x, tuple((bw, None, la, lb, 2.0) for _ in range(n_way)), 0.05)
        sum(o.sum() for o in outs).backward()
    for is_swi in (True, False):
        for p in (0.0, 0.05):
            fused_gated_lora_linear(x, b, bw, None, la, lb, 2.0, p, is_swiglu=is_swi).sum().backward()
