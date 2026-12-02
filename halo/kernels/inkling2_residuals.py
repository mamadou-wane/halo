"""Fused Triton kernels for Inkling 2 attention residuals and Inkling-2-Mini message gates:
two-stage (token, block)-parallel RMSNorm + block-attention residual (with zero-copy query-first
output and k-looped backward) and row-strided dual-RMSNorm concat + tanh mix for MessageGate."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.triton_launch import CachedTritonLauncher

# Column tile widths (exact divisors of Mini's 2304 and Small's 4608, powers of two for tl.arange).
_REDUCE_BD = 512
_STREAM_BD = 256
# Row chunk size for the atomic-free d_query matmul (skipped when query is frozen, e.g. LoRA).
_QUERY_GRAD_ROWS = 4096
# Fused softmax/backward-prep tile bounds (covers Inkling-2-Mini K<=5 and Inkling-2-Small K<=9).
_PREP_MAX_K = 16
_PREP_ROWS = 16
_LAUNCH_WARPS_4 = {"num_warps": 4}


def _col_block(hidden: int, cap: int = _REDUCE_BD) -> int:
    return min(cap, triton.next_power_of_2(hidden))


def _row_strided_view(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, row_stride)`` without copying when the last dim is contiguous and leading dims step with one
    uniform row stride (e.g. ``messages[:, :, i, :]`` from ``[B, T, 4, H]`` has ``row_stride = 4 * H``)."""
    width = tensor.shape[-1]
    n_rows = tensor.numel() // width
    if tensor.is_contiguous():
        return tensor.view(n_rows, width), width
    if tensor.ndim >= 2 and tensor.stride(-1) == 1:
        row_stride = tensor.stride(-2)
        if row_stride >= 0:
            expected = row_stride
            uniform = True
            for dim in range(tensor.ndim - 2, -1, -1):
                if tensor.shape[dim] > 1 and tensor.stride(dim) != expected:
                    uniform = False
                    break
                expected *= tensor.shape[dim]
            if uniform:
                return tensor, row_stride
    contiguous = tensor.contiguous()
    return contiguous.view(n_rows, width), width


@triton.jit(do_not_specialize=["n_tokens", "k_prev"])
def _attn_res_fwd_stats_kernel(
    blk_ptr,
    part_ptr,
    q_ptr,
    inv_rms_ptr,
    logits_ptr,
    n_tokens,
    k_prev,
    hidden,
    eps,
    alpha,
    Q: tl.constexpr,
    BD: tl.constexpr,
):
    """Per-(token, block) reduction computing inv_rms r_k and scaled logits alpha * r_k * (s_k . q_j)."""
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    k_total = k_prev + 1
    is_blk = k < k_prev
    blk_base = blk_ptr + (n * k_prev + k) * hidden
    part_base = part_ptr + n * hidden
    out_logit = logits_ptr + (n * k_total + k) * Q

    m_acc = tl.zeros((BD,), dtype=tl.float32)

    if Q == 1:
        u0 = tl.zeros((BD,), dtype=tl.float32)
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            m_acc += s * s
            q0 = tl.load(q_ptr + ds, mask=d_mask, other=0.0).to(tl.float32)
            u0 += s * q0
        r = tl.rsqrt(tl.sum(m_acc, axis=0) / hidden + eps)
        tl.store(inv_rms_ptr + n * k_total + k, r)
        tl.store(out_logit + 0, alpha * r * tl.sum(u0, axis=0))
    elif Q == 3:
        u0 = tl.zeros((BD,), dtype=tl.float32)
        u1 = tl.zeros((BD,), dtype=tl.float32)
        u2 = tl.zeros((BD,), dtype=tl.float32)
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            m_acc += s * s
            u0 += s * tl.load(q_ptr + 0 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            u1 += s * tl.load(q_ptr + 1 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            u2 += s * tl.load(q_ptr + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(m_acc, axis=0) / hidden + eps)
        ar = alpha * r
        tl.store(inv_rms_ptr + n * k_total + k, r)
        tl.store(out_logit + 0, ar * tl.sum(u0, axis=0))
        tl.store(out_logit + 1, ar * tl.sum(u1, axis=0))
        tl.store(out_logit + 2, ar * tl.sum(u2, axis=0))
    elif Q == 4:
        u0 = tl.zeros((BD,), dtype=tl.float32)
        u1 = tl.zeros((BD,), dtype=tl.float32)
        u2 = tl.zeros((BD,), dtype=tl.float32)
        u3 = tl.zeros((BD,), dtype=tl.float32)
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            m_acc += s * s
            u0 += s * tl.load(q_ptr + 0 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            u1 += s * tl.load(q_ptr + 1 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            u2 += s * tl.load(q_ptr + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            u3 += s * tl.load(q_ptr + 3 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(m_acc, axis=0) / hidden + eps)
        ar = alpha * r
        tl.store(inv_rms_ptr + n * k_total + k, r)
        tl.store(out_logit + 0, ar * tl.sum(u0, axis=0))
        tl.store(out_logit + 1, ar * tl.sum(u1, axis=0))
        tl.store(out_logit + 2, ar * tl.sum(u2, axis=0))
        tl.store(out_logit + 3, ar * tl.sum(u3, axis=0))
    else:
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            m_acc += s * s
        r = tl.rsqrt(tl.sum(m_acc, axis=0) / hidden + eps)
        ar = alpha * r
        tl.store(inv_rms_ptr + n * k_total + k, r)
        for j in range(Q):
            uj = tl.zeros((BD,), dtype=tl.float32)
            for start in range(0, hidden, BD):
                ds = start + tl.arange(0, BD)
                d_mask = ds < hidden
                if is_blk:
                    s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
                else:
                    s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
                uj += s * tl.load(q_ptr + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(out_logit + j, ar * tl.sum(uj, axis=0))


@triton.jit(do_not_specialize=["n_tokens", "k_prev"])
def _attn_res_fwd_combine_kernel(
    blk_ptr,
    part_ptr,
    wr_ptr,
    out_ptr,
    n_tokens,
    k_prev,
    hidden,
    Q: tl.constexpr,
    QUERY_FIRST: tl.constexpr,
    BD: tl.constexpr,
):
    """Streaming 2D-tiled weighted combine writing ``[Q, N, H]`` when ``QUERY_FIRST`` else ``[N, Q, H]``."""
    n = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1) * BD
    ds = col0 + tl.arange(0, BD)
    d_mask = ds < hidden
    k_total = k_prev + 1
    blk_base = blk_ptr + n * k_prev * hidden + ds
    part_base = part_ptr + n * hidden + ds
    wr_base = wr_ptr + n * k_total * Q
    if QUERY_FIRST:
        out_base = out_ptr + n * hidden + ds
        out_q_stride = n_tokens.to(tl.int64) * hidden
    else:
        out_base = out_ptr + n * Q * hidden + ds
        out_q_stride = hidden

    if Q == 1:
        y0 = tl.zeros((BD,), dtype=tl.float32)
        for k in range(k_prev):
            s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
            y0 += tl.load(wr_base + k) * s
        sp = tl.load(part_base, mask=d_mask, other=0.0).to(tl.float32)
        y0 += tl.load(wr_base + k_prev) * sp
        tl.store(out_base, y0, mask=d_mask)
    elif Q == 3:
        y0 = tl.zeros((BD,), dtype=tl.float32)
        y1 = tl.zeros((BD,), dtype=tl.float32)
        y2 = tl.zeros((BD,), dtype=tl.float32)
        for k in range(k_prev):
            s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
            w_off = wr_base + k * 3
            y0 += tl.load(w_off + 0) * s
            y1 += tl.load(w_off + 1) * s
            y2 += tl.load(w_off + 2) * s
        sp = tl.load(part_base, mask=d_mask, other=0.0).to(tl.float32)
        w_off = wr_base + k_prev * 3
        y0 += tl.load(w_off + 0) * sp
        y1 += tl.load(w_off + 1) * sp
        y2 += tl.load(w_off + 2) * sp
        tl.store(out_base + 0 * out_q_stride, y0, mask=d_mask)
        tl.store(out_base + 1 * out_q_stride, y1, mask=d_mask)
        tl.store(out_base + 2 * out_q_stride, y2, mask=d_mask)
    elif Q == 4:
        y0 = tl.zeros((BD,), dtype=tl.float32)
        y1 = tl.zeros((BD,), dtype=tl.float32)
        y2 = tl.zeros((BD,), dtype=tl.float32)
        y3 = tl.zeros((BD,), dtype=tl.float32)
        for k in range(k_prev):
            s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
            w_off = wr_base + k * 4
            y0 += tl.load(w_off + 0) * s
            y1 += tl.load(w_off + 1) * s
            y2 += tl.load(w_off + 2) * s
            y3 += tl.load(w_off + 3) * s
        sp = tl.load(part_base, mask=d_mask, other=0.0).to(tl.float32)
        w_off = wr_base + k_prev * 4
        y0 += tl.load(w_off + 0) * sp
        y1 += tl.load(w_off + 1) * sp
        y2 += tl.load(w_off + 2) * sp
        y3 += tl.load(w_off + 3) * sp
        tl.store(out_base + 0 * out_q_stride, y0, mask=d_mask)
        tl.store(out_base + 1 * out_q_stride, y1, mask=d_mask)
        tl.store(out_base + 2 * out_q_stride, y2, mask=d_mask)
        tl.store(out_base + 3 * out_q_stride, y3, mask=d_mask)
    else:
        for j in range(Q):
            yj = tl.zeros((BD,), dtype=tl.float32)
            for k in range(k_prev):
                s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
                yj += tl.load(wr_base + k * Q + j) * s
            sp = tl.load(part_base, mask=d_mask, other=0.0).to(tl.float32)
            yj += tl.load(wr_base + k_prev * Q + j) * sp
            tl.store(out_base + j * out_q_stride, yj, mask=d_mask)


@triton.jit(do_not_specialize=["n_tokens", "k_prev"])
def _attn_res_bwd_gw_kernel(
    blk_ptr,
    part_ptr,
    inv_rms_ptr,
    dout_ptr,
    gw_ptr,
    n_tokens,
    k_prev,
    hidden,
    Q: tl.constexpr,
    QUERY_FIRST: tl.constexpr,
    BD: tl.constexpr,
):
    """Per-(token, block) reduction computing gw[n, k, j] = r_k * (s_k . dout_j)."""
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    k_total = k_prev + 1
    is_blk = k < k_prev
    blk_base = blk_ptr + (n * k_prev + k) * hidden
    part_base = part_ptr + n * hidden
    if QUERY_FIRST:
        dout_base = dout_ptr + n * hidden
        dout_q_stride = n_tokens.to(tl.int64) * hidden
    else:
        dout_base = dout_ptr + n * Q * hidden
        dout_q_stride = hidden
    r = tl.load(inv_rms_ptr + n * k_total + k)
    out_gw = gw_ptr + (n * k_total + k) * Q

    if Q == 1:
        g0 = tl.zeros((BD,), dtype=tl.float32)
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            g0 += s * tl.load(dout_base + ds, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(out_gw + 0, r * tl.sum(g0, axis=0))
    elif Q == 3:
        g0 = tl.zeros((BD,), dtype=tl.float32)
        g1 = tl.zeros((BD,), dtype=tl.float32)
        g2 = tl.zeros((BD,), dtype=tl.float32)
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            g0 += s * tl.load(dout_base + 0 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            g1 += s * tl.load(dout_base + 1 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            g2 += s * tl.load(dout_base + 2 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(out_gw + 0, r * tl.sum(g0, axis=0))
        tl.store(out_gw + 1, r * tl.sum(g1, axis=0))
        tl.store(out_gw + 2, r * tl.sum(g2, axis=0))
    elif Q == 4:
        g0 = tl.zeros((BD,), dtype=tl.float32)
        g1 = tl.zeros((BD,), dtype=tl.float32)
        g2 = tl.zeros((BD,), dtype=tl.float32)
        g3 = tl.zeros((BD,), dtype=tl.float32)
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            g0 += s * tl.load(dout_base + 0 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            g1 += s * tl.load(dout_base + 1 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            g2 += s * tl.load(dout_base + 2 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            g3 += s * tl.load(dout_base + 3 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(out_gw + 0, r * tl.sum(g0, axis=0))
        tl.store(out_gw + 1, r * tl.sum(g1, axis=0))
        tl.store(out_gw + 2, r * tl.sum(g2, axis=0))
        tl.store(out_gw + 3, r * tl.sum(g3, axis=0))
    else:
        for j in range(Q):
            gj = tl.zeros((BD,), dtype=tl.float32)
            for start in range(0, hidden, BD):
                ds = start + tl.arange(0, BD)
                d_mask = ds < hidden
                if is_blk:
                    s = tl.load(blk_base + ds, mask=d_mask, other=0.0).to(tl.float32)
                else:
                    s = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
                gj += s * tl.load(dout_base + j * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(out_gw + j, r * tl.sum(gj, axis=0))


@triton.jit(do_not_specialize=["n_tokens", "k_prev"])
def _attn_res_bwd_grad_kernel(
    blk_ptr,
    part_ptr,
    q_ptr,
    dout_ptr,
    rw_ptr,
    ragz_ptr,
    cr2_ptr,
    dblk_ptr,
    dpart_ptr,
    n_tokens,
    k_prev,
    hidden,
    Q: tl.constexpr,
    QUERY_FIRST: tl.constexpr,
    BD: tl.constexpr,
):
    """Streaming 2D-tiled input-gradient kernel looping over blocks ``k`` so ``dout`` and ``q`` load once per token."""
    n = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1) * BD
    ds = col0 + tl.arange(0, BD)
    d_mask = ds < hidden
    k_total = k_prev + 1
    nk0 = n * k_total
    blk_base = blk_ptr + n * k_prev * hidden + ds
    dblk_base = dblk_ptr + n * k_prev * hidden + ds
    part_off = n * hidden + ds
    if QUERY_FIRST:
        dout_base = dout_ptr + n * hidden + ds
        dout_q_stride = n_tokens.to(tl.int64) * hidden
    else:
        dout_base = dout_ptr + n * Q * hidden + ds
        dout_q_stride = hidden

    if Q == 1:
        dy0 = tl.load(dout_base, mask=d_mask, other=0.0).to(tl.float32)
        q0 = tl.load(q_ptr + ds, mask=d_mask, other=0.0).to(tl.float32)
        for k in range(k_prev):
            nk = nk0 + k
            s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
            gs = tl.load(rw_ptr + nk) * dy0 + tl.load(ragz_ptr + nk) * q0 - tl.load(cr2_ptr + nk) * s
            tl.store(dblk_base + k * hidden, gs.to(dblk_ptr.dtype.element_ty), mask=d_mask)
        nk = nk0 + k_prev
        sp = tl.load(part_ptr + part_off, mask=d_mask, other=0.0).to(tl.float32)
        gsp = tl.load(rw_ptr + nk) * dy0 + tl.load(ragz_ptr + nk) * q0 - tl.load(cr2_ptr + nk) * sp
        tl.store(dpart_ptr + part_off, gsp.to(dpart_ptr.dtype.element_ty), mask=d_mask)
    elif Q == 3:
        dy0 = tl.load(dout_base + 0 * dout_q_stride, mask=d_mask, other=0.0).to(tl.float32)
        dy1 = tl.load(dout_base + 1 * dout_q_stride, mask=d_mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dout_base + 2 * dout_q_stride, mask=d_mask, other=0.0).to(tl.float32)
        q0 = tl.load(q_ptr + 0 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        q1 = tl.load(q_ptr + 1 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        for k in range(k_prev):
            nk = nk0 + k
            s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
            rw = rw_ptr + nk * 3
            rg = ragz_ptr + nk * 3
            gs = (
                tl.load(rw + 0) * dy0
                + tl.load(rg + 0) * q0
                + tl.load(rw + 1) * dy1
                + tl.load(rg + 1) * q1
                + tl.load(rw + 2) * dy2
                + tl.load(rg + 2) * q2
                - tl.load(cr2_ptr + nk) * s
            )
            tl.store(dblk_base + k * hidden, gs.to(dblk_ptr.dtype.element_ty), mask=d_mask)
        nk = nk0 + k_prev
        sp = tl.load(part_ptr + part_off, mask=d_mask, other=0.0).to(tl.float32)
        rw = rw_ptr + nk * 3
        rg = ragz_ptr + nk * 3
        gsp = (
            tl.load(rw + 0) * dy0
            + tl.load(rg + 0) * q0
            + tl.load(rw + 1) * dy1
            + tl.load(rg + 1) * q1
            + tl.load(rw + 2) * dy2
            + tl.load(rg + 2) * q2
            - tl.load(cr2_ptr + nk) * sp
        )
        tl.store(dpart_ptr + part_off, gsp.to(dpart_ptr.dtype.element_ty), mask=d_mask)
    elif Q == 4:
        dy0 = tl.load(dout_base + 0 * dout_q_stride, mask=d_mask, other=0.0).to(tl.float32)
        dy1 = tl.load(dout_base + 1 * dout_q_stride, mask=d_mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dout_base + 2 * dout_q_stride, mask=d_mask, other=0.0).to(tl.float32)
        dy3 = tl.load(dout_base + 3 * dout_q_stride, mask=d_mask, other=0.0).to(tl.float32)
        q0 = tl.load(q_ptr + 0 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        q1 = tl.load(q_ptr + 1 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        q3 = tl.load(q_ptr + 3 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        for k in range(k_prev):
            nk = nk0 + k
            s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
            rw = rw_ptr + nk * 4
            rg = ragz_ptr + nk * 4
            gs = (
                tl.load(rw + 0) * dy0
                + tl.load(rg + 0) * q0
                + tl.load(rw + 1) * dy1
                + tl.load(rg + 1) * q1
                + tl.load(rw + 2) * dy2
                + tl.load(rg + 2) * q2
                + tl.load(rw + 3) * dy3
                + tl.load(rg + 3) * q3
                - tl.load(cr2_ptr + nk) * s
            )
            tl.store(dblk_base + k * hidden, gs.to(dblk_ptr.dtype.element_ty), mask=d_mask)
        nk = nk0 + k_prev
        sp = tl.load(part_ptr + part_off, mask=d_mask, other=0.0).to(tl.float32)
        rw = rw_ptr + nk * 4
        rg = ragz_ptr + nk * 4
        gsp = (
            tl.load(rw + 0) * dy0
            + tl.load(rg + 0) * q0
            + tl.load(rw + 1) * dy1
            + tl.load(rg + 1) * q1
            + tl.load(rw + 2) * dy2
            + tl.load(rg + 2) * q2
            + tl.load(rw + 3) * dy3
            + tl.load(rg + 3) * q3
            - tl.load(cr2_ptr + nk) * sp
        )
        tl.store(dpart_ptr + part_off, gsp.to(dpart_ptr.dtype.element_ty), mask=d_mask)
    else:
        for k in range(k_total):
            nk = nk0 + k
            is_blk = k < k_prev
            if is_blk:
                s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_ptr + part_off, mask=d_mask, other=0.0).to(tl.float32)
            gs = -(tl.load(cr2_ptr + nk) * s)
            rw = rw_ptr + nk * Q
            rg = ragz_ptr + nk * Q
            for j in range(Q):
                dy_j = tl.load(dout_base + j * dout_q_stride, mask=d_mask, other=0.0).to(tl.float32)
                q_j = tl.load(q_ptr + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
                gs += tl.load(rw + j) * dy_j + tl.load(rg + j) * q_j
            if is_blk:
                tl.store(dblk_base + k * hidden, gs.to(dblk_ptr.dtype.element_ty), mask=d_mask)
            else:
                tl.store(dpart_ptr + part_off, gs.to(dpart_ptr.dtype.element_ty), mask=d_mask)


@triton.jit(do_not_specialize=["n_tokens", "k_prev"])
def _attn_res_fwd_softmax_wr_kernel(
    logits_ptr,
    inv_rms_ptr,
    weights_ptr,
    wr_ptr,
    n_tokens,
    k_prev,
    Q: tl.constexpr,
    BK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Fused softmax over ``k_total <= BK`` blocks and ``wr = weights * inv_rms`` in one launch."""
    k_total = k_prev + 1
    ns = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    ks = tl.arange(0, BK)
    n_in = ns < n_tokens
    nk_in = n_in[:, None] & (ks < k_total)[None, :]
    nk_off = ns[:, None] * k_total + ks[None, :]
    r = tl.load(inv_rms_ptr + nk_off, mask=nk_in, other=0.0)
    for j in tl.static_range(Q):
        off = nk_off * Q + j
        z = tl.load(logits_ptr + off, mask=nk_in, other=-float("inf"))
        z_max = tl.where(n_in, tl.max(z, axis=1), 0.0)
        e = tl.where(nk_in, tl.exp(tl.where(nk_in, z - z_max[:, None], -float("inf"))), 0.0)
        denom = tl.where(n_in, tl.sum(e, axis=1), 1.0)
        w = e / denom[:, None]
        tl.store(weights_ptr + off, w, mask=nk_in)
        tl.store(wr_ptr + off, w * r, mask=nk_in)


@triton.jit(do_not_specialize=["n_tokens", "k_prev"])
def _attn_res_bwd_prep_kernel(
    logits_ptr,
    weights_ptr,
    inv_rms_ptr,
    gw_ptr,
    cr2_ptr,
    rw_ptr,
    ragz_ptr,
    n_tokens,
    k_prev,
    inv_hidden,
    alpha,
    Q: tl.constexpr,
    BK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Fused backward coefficient prep replacing 14 PyTorch elementwise/reduction launches with one kernel."""
    k_total = k_prev + 1
    ns = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    ks = tl.arange(0, BK)
    nk_in = (ns < n_tokens)[:, None] & (ks < k_total)[None, :]
    nk_off = ns[:, None] * k_total + ks[None, :]
    r = tl.load(inv_rms_ptr + nk_off, mask=nk_in, other=0.0)
    r_alpha = r * alpha
    cr_acc = tl.zeros((ROWS, BK), dtype=tl.float32)
    for j in tl.static_range(Q):
        off = nk_off * Q + j
        w = tl.load(weights_ptr + off, mask=nk_in, other=0.0)
        g = tl.load(gw_ptr + off, mask=nk_in, other=0.0)
        z = tl.load(logits_ptr + off, mask=nk_in, other=0.0)
        wg = w * g
        mu = tl.sum(wg, axis=1)
        gz = w * (g - mu[:, None])
        cr_acc += wg + gz * z
        tl.store(rw_ptr + off, r * w, mask=nk_in)
        tl.store(ragz_ptr + off, r_alpha * gz, mask=nk_in)
    tl.store(cr2_ptr + nk_off, (cr_acc * inv_hidden) * (r * r), mask=nk_in)


_launch_attn_res_fwd_stats = CachedTritonLauncher(_attn_res_fwd_stats_kernel)
_launch_attn_res_fwd_softmax_wr = CachedTritonLauncher(_attn_res_fwd_softmax_wr_kernel)
_launch_attn_res_fwd_combine = CachedTritonLauncher(_attn_res_fwd_combine_kernel)
_launch_attn_res_bwd_gw = CachedTritonLauncher(_attn_res_bwd_gw_kernel)
_launch_attn_res_bwd_prep = CachedTritonLauncher(_attn_res_bwd_prep_kernel)
_launch_attn_res_bwd_grad = CachedTritonLauncher(_attn_res_bwd_grad_kernel)


class _FusedAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
        query_first: bool,
    ) -> torch.Tensor:
        lead_shape = partial_block_states.shape[:-1]
        k_prev = block_states.shape[-2]
        hidden = partial_block_states.shape[-1]
        q_count = queries.shape[0]
        n_tokens = partial_block_states.numel() // hidden
        k_total = k_prev + 1
        use_q_first = query_first and q_count > 1

        blk = block_states.contiguous().view(n_tokens, k_prev, hidden)
        part = partial_block_states.contiguous().view(n_tokens, hidden)
        q_c = queries.contiguous()

        out_shape = (q_count, n_tokens, hidden) if use_q_first else (n_tokens, q_count, hidden)
        out = torch.empty(out_shape, device=part.device, dtype=torch.float32)
        inv_rms = torch.empty((n_tokens, k_total), device=part.device, dtype=torch.float32)
        logits = torch.empty((n_tokens, k_total, q_count), device=part.device, dtype=torch.float32)

        if n_tokens > 0:
            dev_idx = part.device.index or 0
            bd_reduce = _col_block(hidden, _REDUCE_BD)
            _launch_attn_res_fwd_stats(
                dev_idx,
                (n_tokens, k_total),
                (blk.dtype, part.dtype, q_c.dtype, hidden, q_count, bd_reduce),
                (
                    blk,
                    part,
                    q_c,
                    inv_rms,
                    logits,
                    n_tokens,
                    k_prev,
                    hidden,
                    eps,
                    1.0 / math.sqrt(hidden),
                    q_count,
                    bd_reduce,
                ),
                _LAUNCH_WARPS_4,
            )
            if k_total <= _PREP_MAX_K and q_count <= 4:
                weights = torch.empty_like(logits)
                wr = torch.empty_like(logits)
                _launch_attn_res_fwd_softmax_wr(
                    dev_idx,
                    (triton.cdiv(n_tokens, _PREP_ROWS),),
                    (q_count,),
                    (logits, inv_rms, weights, wr, n_tokens, k_prev, q_count, _PREP_MAX_K, _PREP_ROWS),
                    _LAUNCH_WARPS_4,
                )
            else:
                weights = torch.softmax(logits, dim=-2)
                wr = (weights * inv_rms.unsqueeze(-1)).contiguous()
            bd_stream = _col_block(hidden, _STREAM_BD)
            _launch_attn_res_fwd_combine(
                dev_idx,
                (n_tokens, triton.cdiv(hidden, bd_stream)),
                (blk.dtype, part.dtype, hidden, q_count, use_q_first, bd_stream),
                (blk, part, wr, out, n_tokens, k_prev, hidden, q_count, use_q_first, bd_stream),
                _LAUNCH_WARPS_4,
            )
        else:
            weights = torch.empty_like(logits)

        ctx.save_for_backward(blk, part, q_c, inv_rms, logits, weights)
        ctx.lead_shape = lead_shape
        ctx.query_dtype = queries.dtype
        ctx.use_q_first = use_q_first
        if query_first:
            return out.view(q_count, *lead_shape, hidden)
        return out.view(*lead_shape, q_count, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blk, part, q_c, inv_rms, logits, weights = ctx.saved_tensors
        n_tokens, k_prev, hidden = blk.shape
        q_count = q_c.shape[0]
        k_total = k_prev + 1
        need_dq = ctx.needs_input_grad[2]
        use_q_first = ctx.use_q_first

        dout_shape = (q_count, n_tokens, hidden) if use_q_first else (n_tokens, q_count, hidden)
        dout = grad_out.float().contiguous().view(dout_shape)
        dblk = torch.empty_like(blk)
        dpart = torch.empty_like(part)
        d_query = None

        if n_tokens > 0:
            dev_idx = part.device.index or 0
            bd_reduce = _col_block(hidden, _REDUCE_BD)
            gw = torch.empty((n_tokens, k_total, q_count), device=part.device, dtype=torch.float32)
            _launch_attn_res_bwd_gw(
                dev_idx,
                (n_tokens, k_total),
                (blk.dtype, part.dtype, hidden, q_count, use_q_first, bd_reduce),
                (blk, part, inv_rms, dout, gw, n_tokens, k_prev, hidden, q_count, use_q_first, bd_reduce),
                _LAUNCH_WARPS_4,
            )
            alpha = 1.0 / math.sqrt(hidden)
            if k_total <= _PREP_MAX_K and q_count <= 4:
                cr2 = torch.empty((n_tokens, k_total), device=part.device, dtype=torch.float32)
                rw = torch.empty_like(gw)
                ragz = torch.empty_like(gw)
                _launch_attn_res_bwd_prep(
                    dev_idx,
                    (triton.cdiv(n_tokens, _PREP_ROWS),),
                    (q_count,),
                    (
                        logits,
                        weights,
                        inv_rms,
                        gw,
                        cr2,
                        rw,
                        ragz,
                        n_tokens,
                        k_prev,
                        1.0 / hidden,
                        alpha,
                        q_count,
                        _PREP_MAX_K,
                        _PREP_ROWS,
                    ),
                    _LAUNCH_WARPS_4,
                )
            else:
                mu = (weights * gw).sum(dim=-2, keepdim=True)
                gz = weights * (gw - mu)
                cr2 = (((weights * gw + gz * logits).sum(dim=-1) / hidden) * (inv_rms * inv_rms)).contiguous()
                rw = (inv_rms.unsqueeze(-1) * weights).contiguous()
                ragz = ((inv_rms * alpha).unsqueeze(-1) * gz).contiguous()

            bd_stream = _col_block(hidden, _STREAM_BD)
            _launch_attn_res_bwd_grad(
                dev_idx,
                (n_tokens, triton.cdiv(hidden, bd_stream)),
                (blk.dtype, part.dtype, q_c.dtype, hidden, q_count, use_q_first, bd_stream),
                (
                    blk,
                    part,
                    q_c,
                    dout,
                    rw,
                    ragz,
                    cr2,
                    dblk,
                    dpart,
                    n_tokens,
                    k_prev,
                    hidden,
                    q_count,
                    use_q_first,
                    bd_stream,
                ),
                _LAUNCH_WARPS_4,
            )

            if need_dq:
                d_query_fp32 = torch.zeros((q_count, hidden), device=part.device, dtype=torch.float32)
                for start in range(0, n_tokens, _QUERY_GRAD_ROWS):
                    end = min(start + _QUERY_GRAD_ROWS, n_tokens)
                    coeff = ragz[start:end]
                    if k_prev > 0:
                        c_blk = coeff[:, :-1, :].reshape(-1, q_count).transpose(0, 1)
                        d_query_fp32.addmm_(c_blk, blk[start:end].reshape(-1, hidden).float())
                    d_query_fp32.addmm_(coeff[:, -1, :].transpose(0, 1), part[start:end].float())
                d_query = d_query_fp32.to(ctx.query_dtype)
        elif need_dq:
            d_query = torch.zeros((q_count, hidden), device=part.device, dtype=ctx.query_dtype)

        return (
            dblk.view(*ctx.lead_shape, k_prev, hidden),
            dpart.view(*ctx.lead_shape, hidden),
            d_query,
            None,
            None,
        )


def fused_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
    *,
    query_first: bool = False,
) -> torch.Tensor:
    """Fused unweighted RMSNorm + block-attention residual in fp32: ``[Q, ..., D]`` when ``query_first`` else
    ``[..., Q, D]``."""
    return _FusedAttentionResidual.apply(block_states, partial_block_states, queries, float(eps), query_first)


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_rmsnorm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rh_ptr,
    rm_ptr,
    n_tokens,
    hidden,
    h_stride,
    m_stride,
    eps,
    BD: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    h_base = n * h_stride
    m_base = n * m_stride
    out_base = n * 2 * hidden

    sh = tl.zeros((BD,), dtype=tl.float32)
    sm = tl.zeros((BD,), dtype=tl.float32)
    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        mask = ds < hidden
        h = tl.load(h_ptr + h_base + ds, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + m_base + ds, mask=mask, other=0.0).to(tl.float32)
        sh += h * h
        sm += m * m

    rh = tl.rsqrt(tl.sum(sh, axis=0) / hidden + eps)
    rm = tl.rsqrt(tl.sum(sm, axis=0) / hidden + eps)
    tl.store(rh_ptr + n, rh)
    tl.store(rm_ptr + n, rm)

    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        mask = ds < hidden
        h = tl.load(h_ptr + h_base + ds, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + m_base + ds, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_base + ds, (h * rh).to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptr + out_base + hidden + ds, (m * rm).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_rmsnorm_cat_bwd_kernel(
    h_ptr,
    m_ptr,
    rh_ptr,
    rm_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    n_tokens,
    hidden,
    h_stride,
    m_stride,
    BD: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    h_base = n * h_stride
    m_base = n * m_stride
    d_base = n * hidden
    out_base = n * 2 * hidden
    rh = tl.load(rh_ptr + n)
    rm = tl.load(rm_ptr + n)

    dot_h = tl.zeros((BD,), dtype=tl.float32)
    dot_m = tl.zeros((BD,), dtype=tl.float32)
    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        mask = ds < hidden
        h = tl.load(h_ptr + h_base + ds, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + m_base + ds, mask=mask, other=0.0).to(tl.float32)
        gh = tl.load(dout_ptr + out_base + ds, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(dout_ptr + out_base + hidden + ds, mask=mask, other=0.0).to(tl.float32)
        dot_h += gh * h
        dot_m += gm * m

    ch = rh * rh * rh * tl.sum(dot_h, axis=0) / hidden
    cm = rm * rm * rm * tl.sum(dot_m, axis=0) / hidden
    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        mask = ds < hidden
        h = tl.load(h_ptr + h_base + ds, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + m_base + ds, mask=mask, other=0.0).to(tl.float32)
        gh = tl.load(dout_ptr + out_base + ds, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(dout_ptr + out_base + hidden + ds, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + d_base + ds, (gh * rh - h * ch).to(dh_ptr.dtype.element_ty), mask=mask)
        tl.store(dm_ptr + d_base + ds, (gm * rm - m * cm).to(dm_ptr.dtype.element_ty), mask=mask)


_launch_dual_rmsnorm_cat_fwd = CachedTritonLauncher(_dual_rmsnorm_cat_fwd_kernel)
_launch_dual_rmsnorm_cat_bwd = CachedTritonLauncher(_dual_rmsnorm_cat_bwd_kernel)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        lead_shape = hidden_states.shape[:-1]
        hidden = hidden_states.shape[-1]
        n_tokens = hidden_states.numel() // hidden

        h_view, h_stride = _row_strided_view(hidden_states)
        m_view, m_stride = _row_strided_view(message)
        out = torch.empty((n_tokens, 2 * hidden), device=h_view.device, dtype=out_dtype)
        rh = torch.empty((n_tokens,), device=h_view.device, dtype=torch.float32)
        rm = torch.empty((n_tokens,), device=h_view.device, dtype=torch.float32)

        if n_tokens > 0:
            bd = _col_block(hidden)
            _launch_dual_rmsnorm_cat_fwd(
                h_view.device.index or 0,
                (n_tokens,),
                (h_view.dtype, m_view.dtype, out_dtype, hidden, h_stride, m_stride, bd),
                (h_view, m_view, out, rh, rm, n_tokens, hidden, h_stride, m_stride, eps, bd),
                _LAUNCH_WARPS_4,
            )

        ctx.save_for_backward(h_view, m_view, rh, rm)
        ctx.meta = (lead_shape, n_tokens, hidden, h_stride, m_stride)
        return out.view(*lead_shape, 2 * hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h_view, m_view, rh, rm = ctx.saved_tensors
        lead_shape, n_tokens, hidden, h_stride, m_stride = ctx.meta
        dout = grad_out.contiguous().view(n_tokens, 2 * hidden)
        dh = torch.empty((n_tokens, hidden), device=h_view.device, dtype=h_view.dtype)
        dm = torch.empty((n_tokens, hidden), device=m_view.device, dtype=m_view.dtype)
        if n_tokens > 0:
            bd = _col_block(hidden)
            _launch_dual_rmsnorm_cat_bwd(
                h_view.device.index or 0,
                (n_tokens,),
                (h_view.dtype, m_view.dtype, dout.dtype, hidden, h_stride, m_stride, bd),
                (h_view, m_view, rh, rm, dout, dh, dm, n_tokens, hidden, h_stride, m_stride, bd),
                _LAUNCH_WARPS_4,
            )
        return dh.view(*lead_shape, hidden), dm.view(*lead_shape, hidden), None, None


def fused_dual_rmsnorm_cat(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused ``cat([rmsnorm(hidden_states), rmsnorm(message)], dim=-1).to(out_dtype)``."""
    return _FusedDualRMSNormCat.apply(hidden_states, message, float(eps), out_dtype)


@triton.jit(do_not_specialize=["n_rows"])
def _message_mix_fwd_kernel(
    h_ptr,
    msg_ptr,
    fl_ptr,
    ml_ptr,
    out_ptr,
    n_rows,
    width,
    h_stride,
    m_stride,
    fl_stride,
    ml_stride,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
        f = tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
        m = tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
        tl.store(out_ptr + row * width + cols, (1.0 - f) * h + m * msg, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _message_mix_bwd_kernel(
    h_ptr,
    msg_ptr,
    fl_ptr,
    ml_ptr,
    dout_ptr,
    dh_ptr,
    dmsg_ptr,
    dfl_ptr,
    dml_ptr,
    n_rows,
    width,
    h_stride,
    m_stride,
    fl_stride,
    ml_stride,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        out_off = row * width + cols
        h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
        f = tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
        m = tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
        dy = tl.load(dout_ptr + out_off, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + out_off, (dy * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
        tl.store(dmsg_ptr + out_off, (dy * m).to(dmsg_ptr.dtype.element_ty), mask=mask)
        tl.store(dfl_ptr + out_off, (-dy * h * (1.0 - f * f)).to(dfl_ptr.dtype.element_ty), mask=mask)
        tl.store(dml_ptr + out_off, (dy * msg * (1.0 - m * m)).to(dml_ptr.dtype.element_ty), mask=mask)


_launch_message_mix_fwd = CachedTritonLauncher(_message_mix_fwd_kernel)
_launch_message_mix_bwd = CachedTritonLauncher(_message_mix_bwd_kernel)


class _FusedMessageMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logit: torch.Tensor,
        message_logit: torch.Tensor,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        width = shape[-1]
        n_rows = hidden_states.numel() // width
        h_v, h_stride = _row_strided_view(hidden_states)
        m_v, m_stride = _row_strided_view(message)
        fl_v, fl_stride = _row_strided_view(forget_logit)
        ml_v, ml_stride = _row_strided_view(message_logit)
        out = torch.empty((n_rows, width), device=h_v.device, dtype=torch.float32)
        if n_rows > 0:
            block, rows = 512, 4
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block))
            _launch_message_mix_fwd(
                h_v.device.index or 0,
                grid,
                (h_v.dtype, m_v.dtype, fl_v.dtype, ml_v.dtype, width, h_stride, m_stride, fl_stride, ml_stride),
                (h_v, m_v, fl_v, ml_v, out, n_rows, width, h_stride, m_stride, fl_stride, ml_stride, block, rows),
            )
        ctx.save_for_backward(h_v, m_v, fl_v, ml_v)
        ctx.meta = (shape, n_rows, width, h_stride, m_stride, fl_stride, ml_stride)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h_v, m_v, fl_v, ml_v = ctx.saved_tensors
        shape, n_rows, width, h_stride, m_stride, fl_stride, ml_stride = ctx.meta
        dy = grad_out.float().contiguous().view(n_rows, width)
        dh = torch.empty((n_rows, width), device=h_v.device, dtype=h_v.dtype)
        dmsg = torch.empty((n_rows, width), device=m_v.device, dtype=m_v.dtype)
        dfl = torch.empty((n_rows, width), device=fl_v.device, dtype=fl_v.dtype)
        dml = torch.empty((n_rows, width), device=ml_v.device, dtype=ml_v.dtype)
        if n_rows > 0:
            block, rows = 512, 4
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block))
            _launch_message_mix_bwd(
                h_v.device.index or 0,
                grid,
                (h_v.dtype, m_v.dtype, fl_v.dtype, ml_v.dtype, width, h_stride, m_stride, fl_stride, ml_stride),
                (
                    h_v,
                    m_v,
                    fl_v,
                    ml_v,
                    dy,
                    dh,
                    dmsg,
                    dfl,
                    dml,
                    n_rows,
                    width,
                    h_stride,
                    m_stride,
                    fl_stride,
                    ml_stride,
                    block,
                    rows,
                ),
            )
        return dh.view(shape), dmsg.view(shape), dfl.view(shape), dml.view(shape)


def fused_message_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logit: torch.Tensor,
    message_logit: torch.Tensor,
) -> torch.Tensor:
    """Fused ``(1 - tanh(forget_logit)) * hidden_states + tanh(message_logit) * message`` in fp32."""
    return _FusedMessageMix.apply(hidden_states, message, forget_logit, message_logit)


def warm_attention_residual_kernels(
    device: torch.device,
    blk_dtype: torch.dtype,
    part_dtype: torch.dtype,
    q_dtype: torch.dtype,
    q_count: int,
    hidden: int,
    query_first: bool = False,
) -> None:
    """Compile the six attention-residual kernels (stats, softmax+wr, combine, backward gw, backward prep, and backward
    grad) for ``hidden`` and ``q_count``."""
    blk = torch.zeros(1, 4, 2, hidden, device=device, dtype=blk_dtype, requires_grad=True)
    part = torch.zeros(1, 4, hidden, device=device, dtype=part_dtype, requires_grad=True)
    q = torch.zeros(q_count, hidden, device=device, dtype=q_dtype, requires_grad=True)
    out = fused_attention_residual(blk, part, q, 1e-6, query_first=query_first)
    torch.autograd.grad(out, (blk, part, q), torch.ones_like(out))


def warm_message_gate_kernels(
    device: torch.device, down_dtype: torch.dtype, fg_dtype: torch.dtype, mg_dtype: torch.dtype, hidden: int
) -> None:
    """Compile the dual-RMSNorm concat and tanh-mix kernels for ``hidden``, forward and backward."""
    h = torch.zeros(1, 4, hidden, device=device, dtype=torch.float32, requires_grad=True)
    m_buf = torch.zeros(1, 4, 4, hidden, device=device, dtype=torch.float32, requires_grad=True)
    m = m_buf[:, :, 0, :]
    cat = fused_dual_rmsnorm_cat(h, m, 1e-6, down_dtype)
    torch.autograd.grad(cat, (h, m_buf), torch.ones_like(cat))
    fl = torch.zeros(1, 4, hidden, device=device, dtype=fg_dtype, requires_grad=True)
    ml = torch.zeros(1, 4, hidden, device=device, dtype=mg_dtype, requires_grad=True)
    mix = fused_message_mix(h, m, fl, ml)
    torch.autograd.grad(mix, (h, m_buf, fl, ml), torch.ones_like(mix))
