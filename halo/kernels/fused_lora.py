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
def _o(base, lane, c: tl.constexpr, BLOCK: tl.constexpr):
    return tl.max_contiguous(tl.multiple_of(base + c * BLOCK + lane, 8), BLOCK)


@triton.jit
def _drop_c(
    x_ptr, out_ptr, r, base, lane, tail, t, inv_keep, c: tl.constexpr, BLOCK: tl.constexpr, FULL: tl.constexpr
):
    o = _o(base, lane, c, BLOCK)
    if FULL:
        x = tl.load(x_ptr + o)
        tl.store(out_ptr + o, tl.where(r.to(tl.uint32) >= t, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype))
    else:
        m = (c * BLOCK + lane) < tail
        x = tl.load(x_ptr + o, mask=m, other=0.0)
        tl.store(out_ptr + o, tl.where(r.to(tl.uint32) >= t, x.to(tl.float32) * inv_keep, 0.0).to(x.dtype), mask=m)


@triton.jit
def _madd_c(
    dx_ptr, dl_ptr, r, base, lane, tail, t, inv_keep, c: tl.constexpr, BLOCK: tl.constexpr, FULL: tl.constexpr
):
    o = _o(base, lane, c, BLOCK)
    if FULL:
        dx, dl = tl.load(dx_ptr + o), tl.load(dl_ptr + o)
        out = dx.to(tl.float32) + tl.where(r.to(tl.uint32) >= t, dl.to(tl.float32) * inv_keep, 0.0)
        tl.store(dx_ptr + o, out.to(dx.dtype))
    else:
        m = (c * BLOCK + lane) < tail
        dx, dl = tl.load(dx_ptr + o, mask=m, other=0.0), tl.load(dl_ptr + o, mask=m, other=0.0)
        out = dx.to(tl.float32) + tl.where(r.to(tl.uint32) >= t, dl.to(tl.float32) * inv_keep, 0.0)
        tl.store(dx_ptr + o, out.to(dx.dtype), mask=m)


@triton.jit
def _mdrop_c(x_ptr, y0, y1, y2, ra, rb, rc, base, lane, tail, t, ik, c: tl.constexpr, N: tl.constexpr, B: tl.constexpr, F: tl.constexpr):  # fmt: skip
    o = _o(base, lane, c, B)
    if F:
        x = tl.load(x_ptr + o)
        xs = x.to(tl.float32) * ik
        tl.store(y0 + o, tl.where(ra.to(tl.uint32) >= t, xs, 0.0).to(x.dtype))
        tl.store(y1 + o, tl.where(rb.to(tl.uint32) >= t, xs, 0.0).to(x.dtype))
        if N == 3:
            tl.store(y2 + o, tl.where(rc.to(tl.uint32) >= t, xs, 0.0).to(x.dtype))
    else:
        m = (c * B + lane) < tail
        x = tl.load(x_ptr + o, mask=m, other=0.0)
        xs = x.to(tl.float32) * ik
        tl.store(y0 + o, tl.where(ra.to(tl.uint32) >= t, xs, 0.0).to(x.dtype), mask=m)
        tl.store(y1 + o, tl.where(rb.to(tl.uint32) >= t, xs, 0.0).to(x.dtype), mask=m)
        if N == 3:
            tl.store(y2 + o, tl.where(rc.to(tl.uint32) >= t, xs, 0.0).to(x.dtype), mask=m)


@triton.jit
def _mmadd_c(dx_p, l0, l1, l2, ra, rb, rc, base, lane, tail, t, ik, c: tl.constexpr, N: tl.constexpr, B: tl.constexpr, F: tl.constexpr):  # fmt: skip
    o = _o(base, lane, c, B)
    if F:
        dx = tl.load(dx_p + o)
        acc = dx.to(tl.float32)
        acc += tl.where(ra.to(tl.uint32) >= t, tl.load(l0 + o).to(tl.float32) * ik, 0.0)
        acc += tl.where(rb.to(tl.uint32) >= t, tl.load(l1 + o).to(tl.float32) * ik, 0.0)
        if N == 3:
            acc += tl.where(rc.to(tl.uint32) >= t, tl.load(l2 + o).to(tl.float32) * ik, 0.0)
        tl.store(dx_p + o, acc.to(dx.dtype))
    else:
        m = (c * B + lane) < tail
        dx = tl.load(dx_p + o, mask=m, other=0.0)
        acc = dx.to(tl.float32)
        acc += tl.where(ra.to(tl.uint32) >= t, tl.load(l0 + o, mask=m, other=0.0).to(tl.float32) * ik, 0.0)
        acc += tl.where(rb.to(tl.uint32) >= t, tl.load(l1 + o, mask=m, other=0.0).to(tl.float32) * ik, 0.0)
        if N == 3:
            acc += tl.where(rc.to(tl.uint32) >= t, tl.load(l2 + o, mask=m, other=0.0).to(tl.float32) * ik, 0.0)
        tl.store(dx_p + o, acc.to(dx.dtype), mask=m)


@triton.jit
def _gact_f_c(ap, bp, yp, ydp, r, base, lane, tail, t, ik, c: tl.constexpr, SWI: tl.constexpr, DRP: tl.constexpr, B: tl.constexpr, F: tl.constexpr):  # fmt: skip
    o = _o(base, lane, c, B)
    if F:
        a, b = tl.load(ap + o), tl.load(bp + o)
    else:
        m = (c * B + lane) < tail
        a, b = tl.load(ap + o, mask=m, other=0.0), tl.load(bp + o, mask=m, other=0.0)
    af = a.to(tl.float32)
    s = tl.sigmoid(af)
    yb = (((af * s) if SWI else s) * b.to(tl.float32)).to(a.dtype)
    if F:
        tl.store(yp + o, yb)
        if DRP:
            tl.store(ydp + o, tl.where(r.to(tl.uint32) >= t, yb.to(tl.float32) * ik, 0.0).to(a.dtype))
    else:
        tl.store(yp + o, yb, mask=m)
        if DRP:
            tl.store(ydp + o, tl.where(r.to(tl.uint32) >= t, yb.to(tl.float32) * ik, 0.0).to(a.dtype), mask=m)


@triton.jit
def _gact_b_c(ap, bp, dxbp, dxlp, dap, dbp, r, base, lane, tail, t, ik, c: tl.constexpr, SWI: tl.constexpr, DRP: tl.constexpr, B: tl.constexpr, F: tl.constexpr):  # fmt: skip
    o = _o(base, lane, c, B)
    if F:
        a, b = tl.load(ap + o), tl.load(bp + o)
        dxb = tl.load(dxbp + o).to(tl.float32)
        dxl = tl.load(dxlp + o).to(tl.float32) if DRP else 0.0
    else:
        m = (c * B + lane) < tail
        a, b = tl.load(ap + o, mask=m, other=0.0), tl.load(bp + o, mask=m, other=0.0)
        dxb = tl.load(dxbp + o, mask=m, other=0.0).to(tl.float32)
        dxl = tl.load(dxlp + o, mask=m, other=0.0).to(tl.float32) if DRP else 0.0
    dy = (dxb + tl.where(r.to(tl.uint32) >= t, dxl * ik, 0.0)) if DRP else dxb
    af = a.to(tl.float32)
    s = tl.sigmoid(af)
    g = (af * s) if SWI else s
    dg = s * (1.0 + af * (1.0 - s)) if SWI else s * (1.0 - s)
    da, db = (dy * b.to(tl.float32) * dg).to(a.dtype), (dy * g).to(b.dtype)
    if F:
        tl.store(dap + o, da)
        tl.store(dbp + o, db)
    else:
        tl.store(dap + o, da, mask=m)
        tl.store(dbp + o, db, mask=m)


@triton.jit(do_not_specialize=["n_full", "tail", "p_thresh_f32", "inv_keep", "seed"])
def _philox4x_dropout_fwd_kernel(x_ptr, out_ptr, n_full, tail, p_thresh_f32, inv_keep, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK)
    t = _p4x_thresh(p_thresh_f32)
    if pid < n_full:
        _drop_c(x_ptr, out_ptr, r0, base, lane, tail, t, inv_keep, 0, BLOCK, True)
        _drop_c(x_ptr, out_ptr, r1, base, lane, tail, t, inv_keep, 1, BLOCK, True)
        _drop_c(x_ptr, out_ptr, r2, base, lane, tail, t, inv_keep, 2, BLOCK, True)
        _drop_c(x_ptr, out_ptr, r3, base, lane, tail, t, inv_keep, 3, BLOCK, True)
    else:
        _drop_c(x_ptr, out_ptr, r0, base, lane, tail, t, inv_keep, 0, BLOCK, False)
        _drop_c(x_ptr, out_ptr, r1, base, lane, tail, t, inv_keep, 1, BLOCK, False)
        _drop_c(x_ptr, out_ptr, r2, base, lane, tail, t, inv_keep, 2, BLOCK, False)
        _drop_c(x_ptr, out_ptr, r3, base, lane, tail, t, inv_keep, 3, BLOCK, False)


@triton.jit(do_not_specialize=["n_full", "tail", "p_thresh_f32", "inv_keep", "seed"])
def _philox4x_masked_add_kernel(dx_ptr, dxl_ptr, n_full, tail, p_thresh_f32, inv_keep, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK)
    t = _p4x_thresh(p_thresh_f32)
    if pid < n_full:
        _madd_c(dx_ptr, dxl_ptr, r0, base, lane, tail, t, inv_keep, 0, BLOCK, True)
        _madd_c(dx_ptr, dxl_ptr, r1, base, lane, tail, t, inv_keep, 1, BLOCK, True)
        _madd_c(dx_ptr, dxl_ptr, r2, base, lane, tail, t, inv_keep, 2, BLOCK, True)
        _madd_c(dx_ptr, dxl_ptr, r3, base, lane, tail, t, inv_keep, 3, BLOCK, True)
    else:
        _madd_c(dx_ptr, dxl_ptr, r0, base, lane, tail, t, inv_keep, 0, BLOCK, False)
        _madd_c(dx_ptr, dxl_ptr, r1, base, lane, tail, t, inv_keep, 1, BLOCK, False)
        _madd_c(dx_ptr, dxl_ptr, r2, base, lane, tail, t, inv_keep, 2, BLOCK, False)
        _madd_c(dx_ptr, dxl_ptr, r3, base, lane, tail, t, inv_keep, 3, BLOCK, False)


@triton.jit(do_not_specialize=["n_full", "tail", "p_thresh_f32", "inv_keep", "s0", "s1", "s2"])
def _multi_philox4x_dropout_fwd_kernel(x_ptr, y0, y1, y2, n_full, tail, p_thresh_f32, inv_keep, s0, s1, s2, N_OUT: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    lane, base, t = tl.arange(0, BLOCK), pid * (4 * BLOCK), _p4x_thresh(p_thresh_f32)
    a0, a1, a2, a3 = _philox4x_u32(s0, pid, lane, BLOCK)
    b0, b1, b2, b3 = _philox4x_u32(s1, pid, lane, BLOCK)
    c0, c1, c2, c3 = _philox4x_u32(s2, pid, lane, BLOCK) if N_OUT == 3 else (0, 0, 0, 0)
    if pid < n_full:
        _mdrop_c(x_ptr, y0, y1, y2, a0, b0, c0, base, lane, tail, t, inv_keep, 0, N_OUT, BLOCK, True)
        _mdrop_c(x_ptr, y0, y1, y2, a1, b1, c1, base, lane, tail, t, inv_keep, 1, N_OUT, BLOCK, True)
        _mdrop_c(x_ptr, y0, y1, y2, a2, b2, c2, base, lane, tail, t, inv_keep, 2, N_OUT, BLOCK, True)
        _mdrop_c(x_ptr, y0, y1, y2, a3, b3, c3, base, lane, tail, t, inv_keep, 3, N_OUT, BLOCK, True)
    else:
        _mdrop_c(x_ptr, y0, y1, y2, a0, b0, c0, base, lane, tail, t, inv_keep, 0, N_OUT, BLOCK, False)
        _mdrop_c(x_ptr, y0, y1, y2, a1, b1, c1, base, lane, tail, t, inv_keep, 1, N_OUT, BLOCK, False)
        _mdrop_c(x_ptr, y0, y1, y2, a2, b2, c2, base, lane, tail, t, inv_keep, 2, N_OUT, BLOCK, False)
        _mdrop_c(x_ptr, y0, y1, y2, a3, b3, c3, base, lane, tail, t, inv_keep, 3, N_OUT, BLOCK, False)


@triton.jit(do_not_specialize=["n_full", "tail", "p_thresh_f32", "inv_keep", "s0", "s1", "s2"])
def _multi_philox4x_masked_add_kernel(dx_ptr, l0, l1, l2, n_full, tail, p_thresh_f32, inv_keep, s0, s1, s2, N_IN: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    lane, base, t = tl.arange(0, BLOCK), pid * (4 * BLOCK), _p4x_thresh(p_thresh_f32)
    a0, a1, a2, a3 = _philox4x_u32(s0, pid, lane, BLOCK)
    b0, b1, b2, b3 = _philox4x_u32(s1, pid, lane, BLOCK)
    c0, c1, c2, c3 = _philox4x_u32(s2, pid, lane, BLOCK) if N_IN == 3 else (0, 0, 0, 0)
    if pid < n_full:
        _mmadd_c(dx_ptr, l0, l1, l2, a0, b0, c0, base, lane, tail, t, inv_keep, 0, N_IN, BLOCK, True)
        _mmadd_c(dx_ptr, l0, l1, l2, a1, b1, c1, base, lane, tail, t, inv_keep, 1, N_IN, BLOCK, True)
        _mmadd_c(dx_ptr, l0, l1, l2, a2, b2, c2, base, lane, tail, t, inv_keep, 2, N_IN, BLOCK, True)
        _mmadd_c(dx_ptr, l0, l1, l2, a3, b3, c3, base, lane, tail, t, inv_keep, 3, N_IN, BLOCK, True)
    else:
        _mmadd_c(dx_ptr, l0, l1, l2, a0, b0, c0, base, lane, tail, t, inv_keep, 0, N_IN, BLOCK, False)
        _mmadd_c(dx_ptr, l0, l1, l2, a1, b1, c1, base, lane, tail, t, inv_keep, 1, N_IN, BLOCK, False)
        _mmadd_c(dx_ptr, l0, l1, l2, a2, b2, c2, base, lane, tail, t, inv_keep, 2, N_IN, BLOCK, False)
        _mmadd_c(dx_ptr, l0, l1, l2, a3, b3, c3, base, lane, tail, t, inv_keep, 3, N_IN, BLOCK, False)


@triton.jit(do_not_specialize=["n_full", "tail", "p_thresh_f32", "inv_keep", "seed"])
def _gated_act_philox4x_fwd_kernel(ap, bp, yp, ydp, n_full, tail, p_thresh_f32, inv_keep, seed, IS_SWIGLU: tl.constexpr, HAS_DROP: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    lane, base = tl.arange(0, BLOCK), pid * (4 * BLOCK)
    r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK) if HAS_DROP else (0, 0, 0, 0)
    t = _p4x_thresh(p_thresh_f32) if HAS_DROP else 0
    if pid < n_full:
        _gact_f_c(ap, bp, yp, ydp, r0, base, lane, tail, t, inv_keep, 0, IS_SWIGLU, HAS_DROP, BLOCK, True)
        _gact_f_c(ap, bp, yp, ydp, r1, base, lane, tail, t, inv_keep, 1, IS_SWIGLU, HAS_DROP, BLOCK, True)
        _gact_f_c(ap, bp, yp, ydp, r2, base, lane, tail, t, inv_keep, 2, IS_SWIGLU, HAS_DROP, BLOCK, True)
        _gact_f_c(ap, bp, yp, ydp, r3, base, lane, tail, t, inv_keep, 3, IS_SWIGLU, HAS_DROP, BLOCK, True)
    else:
        _gact_f_c(ap, bp, yp, ydp, r0, base, lane, tail, t, inv_keep, 0, IS_SWIGLU, HAS_DROP, BLOCK, False)
        _gact_f_c(ap, bp, yp, ydp, r1, base, lane, tail, t, inv_keep, 1, IS_SWIGLU, HAS_DROP, BLOCK, False)
        _gact_f_c(ap, bp, yp, ydp, r2, base, lane, tail, t, inv_keep, 2, IS_SWIGLU, HAS_DROP, BLOCK, False)
        _gact_f_c(ap, bp, yp, ydp, r3, base, lane, tail, t, inv_keep, 3, IS_SWIGLU, HAS_DROP, BLOCK, False)


@triton.jit(do_not_specialize=["n_full", "tail", "p_thresh_f32", "inv_keep", "seed"])
def _gated_act_philox4x_bwd_kernel(ap, bp, dxbp, dxlp, dap, dbp, n_full, tail, p_thresh_f32, inv_keep, seed, IS_SWIGLU: tl.constexpr, HAS_DROP: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    lane, base = tl.arange(0, BLOCK), pid * (4 * BLOCK)
    r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK) if HAS_DROP else (0, 0, 0, 0)
    t = _p4x_thresh(p_thresh_f32) if HAS_DROP else 0
    if pid < n_full:
        _gact_b_c(ap, bp, dxbp, dxlp, dap, dbp, r0, base, lane, tail, t, inv_keep, 0, IS_SWIGLU, HAS_DROP, BLOCK, True)
        _gact_b_c(ap, bp, dxbp, dxlp, dap, dbp, r1, base, lane, tail, t, inv_keep, 1, IS_SWIGLU, HAS_DROP, BLOCK, True)
        _gact_b_c(ap, bp, dxbp, dxlp, dap, dbp, r2, base, lane, tail, t, inv_keep, 2, IS_SWIGLU, HAS_DROP, BLOCK, True)
        _gact_b_c(ap, bp, dxbp, dxlp, dap, dbp, r3, base, lane, tail, t, inv_keep, 3, IS_SWIGLU, HAS_DROP, BLOCK, True)
    else:
        _gact_b_c(
            ap, bp, dxbp, dxlp, dap, dbp, r0, base, lane, tail, t, inv_keep, 0, IS_SWIGLU, HAS_DROP, BLOCK, False
        )
        _gact_b_c(
            ap, bp, dxbp, dxlp, dap, dbp, r1, base, lane, tail, t, inv_keep, 1, IS_SWIGLU, HAS_DROP, BLOCK, False
        )
        _gact_b_c(
            ap, bp, dxbp, dxlp, dap, dbp, r2, base, lane, tail, t, inv_keep, 2, IS_SWIGLU, HAS_DROP, BLOCK, False
        )
        _gact_b_c(
            ap, bp, dxbp, dxlp, dap, dbp, r3, base, lane, tail, t, inv_keep, 3, IS_SWIGLU, HAS_DROP, BLOCK, False
        )


def _split4(n_elems: int) -> tuple[tuple[int], int, int]:
    span = 4 * _BLOCK
    n_full = n_elems // span
    return (triton.cdiv(n_elems, span),), n_full, n_elems - n_full * span


def _p_args(p: float) -> tuple[float, float]:
    return (float(p * _U32_SCALE), float(1.0 / (1.0 - p))) if p > 0.0 else (0.0, 1.0)


def _draw_seed() -> int:
    return int(torch.randint(0, 2**31 - 1, (1,)).item())


def _contig2d(t: torch.Tensor, last_dim: int) -> torch.Tensor:
    t2 = t.reshape(-1, last_dim)
    return t2 if t2.is_contiguous() else t2.contiguous()


def _mm_lora(x2d, x_drop, bw, bb, la, lb, scaling: float) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.addmm(bb, x2d, bw.t()) if bb is not None else torch.mm(x2d, bw.t())
    h = torch.mm(x_drop, la.t())
    out.addmm_(h, lb.t(), beta=1.0, alpha=scaling)
    return out, h


def _lora_bwd_parts(dout, x_drop, h, lb, scaling: float, need_la: bool, need_lb: bool, need_in: bool):
    dlb = torch.mm(dout.t(), h * scaling) if need_lb else None
    dh = None
    if need_la or need_in:
        dh = torch.mm(dout, lb)
        dh.mul_(scaling)
    dla = torch.mm(dh.t(), x_drop) if need_la else None
    return dh, dla, dlb


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base_w, base_b, lora_a, lora_b, scaling: float, dropout_p: float) -> torch.Tensor:
        shape = x.shape
        x2d = _contig2d(x, shape[-1])
        N, M = base_w.shape[0], x2d.shape[0]
        if M == 0:
            out = torch.empty((0, N), device=x.device, dtype=x.dtype)
            x_drop, h, seed = x2d, torch.empty((0, lora_a.shape[0]), device=x.device, dtype=x.dtype), 0
        else:
            if dropout_p > 0.0:
                seed, x_drop = _draw_seed(), torch.empty_like(x2d)
                grid, nf, tail = _split4(x2d.numel())
                _philox4x_dropout_fwd_kernel[grid](
                    x2d, x_drop, nf, tail, *_p_args(dropout_p), seed, BLOCK=_BLOCK, num_warps=8
                )
            else:
                seed, x_drop = 0, x2d
            out, h = _mm_lora(x2d, x_drop, base_w, base_b, lora_a, lora_b, float(scaling))
        ctx.save_for_backward(x2d if base_w.requires_grad else None, x_drop, base_w, lora_a, lora_b, h)
        ctx.meta = (shape, float(scaling), float(dropout_p), seed, base_b is not None)
        return out.view(*shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d_orig, x_drop, base_w, lora_a, lora_b, h = ctx.saved_tensors
        shape, scaling, dropout_p, seed, has_bias = ctx.meta
        N, K = base_w.shape
        M = x_drop.shape[0]
        need_x, need_w, need_b, need_a, need_lb = ctx.needs_input_grad[:5]
        dx = dw = db = da = dlb = None
        if M == 0:
            dx = torch.empty((0, K), device=x_drop.device, dtype=x_drop.dtype) if need_x else None
            dw = torch.zeros_like(base_w) if need_w else None
            db = torch.zeros((N,), device=x_drop.device, dtype=x_drop.dtype) if (has_bias and need_b) else None
            da = torch.zeros_like(lora_a) if need_a else None
            dlb = torch.zeros_like(lora_b) if need_lb else None
        else:
            dout = _contig2d(grad_out, N)
            dh, da, dlb = _lora_bwd_parts(dout, x_drop, h, lora_b, scaling, need_a, need_lb, need_x)
            if need_x:
                dx = torch.mm(dout, base_w)
                if dropout_p > 0.0:
                    grid, nf, tail = _split4(dx.numel())
                    _philox4x_masked_add_kernel[grid](
                        dx, torch.mm(dh, lora_a), nf, tail, *_p_args(dropout_p), seed, BLOCK=_BLOCK, num_warps=8
                    )
                else:
                    dx.addmm_(dh, lora_a, beta=1.0, alpha=1.0)
            dw = torch.mm(dout.t(), x2d_orig) if need_w else None
            db = dout.sum(dim=0) if (has_bias and need_b) else None
        return (dx.view(shape) if dx is not None else None), dw, db, da, dlb, None, None


class _FusedLoraMultiLinear(torch.autograd.Function):
    """Shared-input 2- or 3-way fused LoRA (+ optional trailing plain linear): single read of ``x`` for multi-seed
    Philox dropout and in-place ``addmm_`` + multi-seed masked-add for ``dx`` (zero autograd ``add`` kernels)."""

    @staticmethod
    def forward(ctx, x, n_lora: int, has_extra: bool, dropout_p: float, scalings: tuple[float, ...], *tensors):
        shape = x.shape
        x2d = _contig2d(x, shape[-1])
        M = x2d.shape[0]
        bws = [tensors[4 * i] for i in range(n_lora)]
        bbs = [tensors[4 * i + 1] for i in range(n_lora)]
        las = [tensors[4 * i + 2] for i in range(n_lora)]
        lbs = [tensors[4 * i + 3] for i in range(n_lora)]
        ew, eb = (tensors[4 * n_lora], tensors[4 * n_lora + 1]) if has_extra else (None, None)

        outs, hs = [], []
        if M == 0:
            x_drops, seeds = [x2d] * n_lora, [0] * n_lora
            for i in range(n_lora):
                outs.append(torch.empty((0, bws[i].shape[0]), device=x.device, dtype=x.dtype))
                hs.append(torch.empty((0, las[i].shape[0]), device=x.device, dtype=x.dtype))
            if has_extra:
                outs.append(torch.empty((0, ew.shape[0]), device=x.device, dtype=x.dtype))
        else:
            if dropout_p > 0.0:
                seeds = [_draw_seed() for _ in range(n_lora)]
                x_drops = [torch.empty_like(x2d) for _ in range(n_lora)]
                grid, nf, tail = _split4(x2d.numel())
                _multi_philox4x_dropout_fwd_kernel[grid](
                    x2d, x_drops[0], x_drops[1], x_drops[2] if n_lora == 3 else x_drops[1],
                    nf, tail, *_p_args(dropout_p), seeds[0], seeds[1], seeds[2] if n_lora == 3 else 0,
                    N_OUT=n_lora, BLOCK=_BLOCK, num_warps=8,
                )  # fmt: skip
            else:
                seeds, x_drops = [0] * n_lora, [x2d] * n_lora
            for i in range(n_lora):
                out, h = _mm_lora(x2d, x_drops[i], bws[i], bbs[i], las[i], lbs[i], float(scalings[i]))
                outs.append(out)
                hs.append(h)
            if has_extra:
                outs.append(torch.addmm(eb, x2d, ew.t()) if eb is not None else torch.mm(x2d, ew.t()))

        need_orig = any(w.requires_grad for w in bws) or (has_extra and ew.requires_grad)
        saved = [x2d if need_orig else None, *x_drops, *hs, *bws, *las, *lbs] + ([ew] if has_extra else [])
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
        s = ctx.saved_tensors
        x2d_orig = s[0]
        x_drops, hs = s[1 : 1 + n_lora], s[1 + n_lora : 1 + 2 * n_lora]
        bws, las, lbs = (
            s[1 + 2 * n_lora : 1 + 3 * n_lora],
            s[1 + 3 * n_lora : 1 + 4 * n_lora],
            s[1 + 4 * n_lora : 1 + 5 * n_lora],
        )
        ew = s[1 + 5 * n_lora] if has_extra else None

        K, M = bws[0].shape[1], x_drops[0].shape[0]
        need_x, t_needs = ctx.needs_input_grad[0], ctx.needs_input_grad[5:]
        dx: torch.Tensor | None = None
        t_grads: list[torch.Tensor | None] = [None] * len(t_needs)

        if M == 0:
            dx = torch.empty((0, K), device=x_drops[0].device, dtype=x_drops[0].dtype) if need_x else None
            for i in range(n_lora):
                t_grads[4 * i] = torch.zeros_like(bws[i]) if t_needs[4 * i] else None
                t_grads[4 * i + 1] = (
                    torch.zeros((bws[i].shape[0],), device=bws[i].device, dtype=bws[i].dtype)
                    if (has_bbs[i] and t_needs[4 * i + 1])
                    else None
                )
                t_grads[4 * i + 2] = torch.zeros_like(las[i]) if t_needs[4 * i + 2] else None
                t_grads[4 * i + 3] = torch.zeros_like(lbs[i]) if t_needs[4 * i + 3] else None
            if has_extra:
                t_grads[4 * n_lora] = torch.zeros_like(ew) if t_needs[4 * n_lora] else None
                t_grads[4 * n_lora + 1] = (
                    torch.zeros((ew.shape[0],), device=ew.device, dtype=ew.dtype)
                    if (has_eb and t_needs[4 * n_lora + 1])
                    else None
                )
        else:
            dxls: list[torch.Tensor] = []
            for i in range(n_lora):
                if grad_outs[i] is None:
                    if dropout_p > 0.0 and need_x:
                        dxls.append(torch.zeros((M, K), device=x_drops[0].device, dtype=x_drops[0].dtype))
                    continue
                dout = _contig2d(grad_outs[i], bws[i].shape[0])
                n_bw, n_bb, n_la, n_lb = t_needs[4 * i : 4 * i + 4]
                dh, t_grads[4 * i + 2], t_grads[4 * i + 3] = _lora_bwd_parts(
                    dout, x_drops[i], hs[i], lbs[i], scalings[i], n_la, n_lb, need_x
                )
                if need_x:
                    dx = torch.mm(dout, bws[i]) if dx is None else dx.addmm_(dout, bws[i], beta=1.0, alpha=1.0)
                    if dropout_p > 0.0:
                        dxls.append(torch.mm(dh, las[i]))
                    else:
                        dx.addmm_(dh, las[i], beta=1.0, alpha=1.0)
                if n_bw:
                    t_grads[4 * i] = torch.mm(dout.t(), x2d_orig)
                if has_bbs[i] and n_bb:
                    t_grads[4 * i + 1] = dout.sum(dim=0)
            if has_extra and grad_outs[n_lora] is not None:
                dout_e = _contig2d(grad_outs[n_lora], ew.shape[0])
                if need_x:
                    dx = torch.mm(dout_e, ew) if dx is None else dx.addmm_(dout_e, ew, beta=1.0, alpha=1.0)
                if t_needs[4 * n_lora]:
                    t_grads[4 * n_lora] = torch.mm(dout_e.t(), x2d_orig)
                if has_eb and t_needs[4 * n_lora + 1]:
                    t_grads[4 * n_lora + 1] = dout_e.sum(dim=0)
            if need_x and dropout_p > 0.0 and dx is not None:
                grid, nf, tail = _split4(dx.numel())
                _multi_philox4x_masked_add_kernel[grid](
                    dx, dxls[0], dxls[1], dxls[2] if n_lora == 3 else dxls[1],
                    nf, tail, *_p_args(dropout_p), seeds[0], seeds[1], seeds[2] if n_lora == 3 else 0,
                    N_IN=n_lora, BLOCK=_BLOCK, num_warps=8,
                )  # fmt: skip
        return (dx.view(shape) if dx is not None else None), None, None, None, None, *t_grads


class _FusedGatedLoraLinear(torch.autograd.Function):
    """Fused ``((silu(a) if is_swiglu else sigmoid(a)) * b) -> LoRA linear``: computes activation + Philox dropout in
    one pass and folds backward masked-add into activation backward without ever materializing ``d_act``."""

    @staticmethod
    def forward(ctx, a, b, base_w, base_b, lora_a, lora_b, scaling: float, dropout_p: float, is_swiglu: bool):
        shape = a.shape
        a2d, b2d = _contig2d(a, shape[-1]), _contig2d(b, shape[-1])
        N, M = base_w.shape[0], a2d.shape[0]
        if M == 0:
            out = torch.empty((0, N), device=a.device, dtype=a.dtype)
            y, y_drop, h, seed = a2d, a2d, torch.empty((0, lora_a.shape[0]), device=a.device, dtype=a.dtype), 0
        else:
            has_drop = dropout_p > 0.0
            seed = _draw_seed() if has_drop else 0
            y = torch.empty_like(a2d)
            y_drop = torch.empty_like(a2d) if has_drop else y
            grid, nf, tail = _split4(a2d.numel())
            _gated_act_philox4x_fwd_kernel[grid](
                a2d, b2d, y, y_drop, nf, tail, *_p_args(dropout_p), seed,
                IS_SWIGLU=is_swiglu, HAS_DROP=has_drop, BLOCK=_BLOCK, num_warps=8,
            )  # fmt: skip
            out, h = _mm_lora(y, y_drop, base_w, base_b, lora_a, lora_b, float(scaling))
        ctx.save_for_backward(a2d, b2d, y if base_w.requires_grad else None, y_drop, base_w, lora_a, lora_b, h)
        ctx.meta = (shape, float(scaling), float(dropout_p), seed, base_b is not None, bool(is_swiglu))
        return out.view(*shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a2d, b2d, y_orig, y_drop, base_w, lora_a, lora_b, h = ctx.saved_tensors
        shape, scaling, dropout_p, seed, has_bias, is_swiglu = ctx.meta
        N, K = base_w.shape
        M = a2d.shape[0]
        need_a_in, need_b_in, need_w, need_bb, need_la, need_lb = ctx.needs_input_grad[:6]
        da_in = db_in = dw = dbb = dla = dlb = None
        if M == 0:
            da_in = torch.empty((0, K), device=a2d.device, dtype=a2d.dtype) if need_a_in else None
            db_in = torch.empty((0, K), device=b2d.device, dtype=b2d.dtype) if need_b_in else None
            dw = torch.zeros_like(base_w) if need_w else None
            dbb = torch.zeros((N,), device=a2d.device, dtype=a2d.dtype) if (has_bias and need_bb) else None
            dla = torch.zeros_like(lora_a) if need_la else None
            dlb = torch.zeros_like(lora_b) if need_lb else None
        else:
            dout = _contig2d(grad_out, N)
            need_ab = need_a_in or need_b_in
            dh, dla, dlb = _lora_bwd_parts(dout, y_drop, h, lora_b, scaling, need_la, need_lb, need_ab)
            if need_ab:
                has_drop = dropout_p > 0.0
                dxb = torch.mm(dout, base_w)
                dxl = torch.mm(dh, lora_a) if has_drop else dxb.addmm_(dh, lora_a, beta=1.0, alpha=1.0)
                da_in, db_in = torch.empty_like(a2d), torch.empty_like(b2d)
                grid, nf, tail = _split4(a2d.numel())
                _gated_act_philox4x_bwd_kernel[grid](
                    a2d, b2d, dxb, dxl, da_in, db_in, nf, tail, *_p_args(dropout_p), seed,
                    IS_SWIGLU=is_swiglu, HAS_DROP=has_drop, BLOCK=_BLOCK, num_warps=8,
                )  # fmt: skip
            dw = torch.mm(dout.t(), y_orig) if need_w else None
            dbb = dout.sum(dim=0) if (has_bias and need_bb) else None
        return (
            da_in.view(shape) if (need_a_in and da_in is not None) else None,
            db_in.view(shape) if (need_b_in and db_in is not None) else None,
            dw, dbb, dla, dlb, None, None, None,
        )  # fmt: skip


def fused_lora_linear(x, base_w, base_b, lora_a, lora_b, scaling: float, dropout_p: float) -> torch.Tensor:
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
    a, b, base_w, base_b, lora_a, lora_b, scaling: float, dropout_p: float, *, is_swiglu: bool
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
