"""Fused Triton kernels for Inkling 2 attention residuals and Inkling-2-Mini message gates:
one-kernel forward and one-kernel backward RMSNorm + block-attention residual (with zero-copy
query-first output and register-resident block softmax/prep) and row-strided dual-RMSNorm concat
+ tanh mix for MessageGate."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import CachedTritonLauncher

# Column tile width (exact divisor of Mini's 2304 and Small's 4608, power of two for tl.arange).
_REDUCE_BD = 512
# Row chunk size for the atomic-free d_query matmul (skipped when query is frozen, e.g. LoRA).
_QUERY_GRAD_ROWS = 4096
# Register block-count tile (covers Inkling-2-Mini K<=5 and Inkling-2-Small K<=9).
_MAX_K = 16
# Message-mix column tile and rows per program.
_MIX_BLOCK = 512
_MIX_ROWS = 4
_MIX_NORM_SINGLE_MAX = 4096
_MIX_NORM_LOOP_BD = 1024


def _col_block(hidden: int) -> int:
    return min(_REDUCE_BD, triton.next_power_of_2(hidden))


def _row_strided_view(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(tensor, row_stride)`` without copying when the last dim is contiguous and leading dims step with one
    uniform row stride (e.g. ``messages[:, :, i, :]`` from ``[B, T, 4, H]`` has ``row_stride = 4 * H``)."""
    width = tensor.shape[-1]
    if tensor.is_contiguous():
        return tensor.view(-1, width), width
    if tensor.stride(-1) == 1:
        expected = row_stride = tensor.stride(-2)
        for dim in range(tensor.ndim - 2, -1, -1):
            if tensor.shape[dim] > 1 and tensor.stride(dim) != expected:
                break
            expected *= tensor.shape[dim]
        else:
            return tensor, row_stride
    return tensor.contiguous().view(-1, width), width


@triton.jit
def _pick(vec, ks, k):
    return tl.sum(tl.where(ks == k, vec, 0.0), axis=0)


@triton.jit
def _softmax_wr(z, r, k_mask):
    z_max = tl.max(z, axis=0)
    e = tl.where(k_mask, tl.exp(tl.where(k_mask, z - z_max, -float("inf"))), 0.0)
    w = e / tl.sum(e, axis=0)
    return w, w * r


@triton.jit
def _bwd_prep_q(w, z, g, r, r_alpha):
    wg = w * g
    mu = tl.sum(wg, axis=0)
    gz = w * (g - mu)
    return wg + gz * z, r * w, r_alpha * gz


@triton.jit(do_not_specialize=["n_tokens", "k_prev"])
def _attn_res_fwd_kernel(
    blk_ptr, part_ptr, q_ptr, inv_rms_ptr, logits_ptr, weights_ptr, out_ptr,
    n_tokens, k_prev, hidden, eps, alpha,
    Q: tl.constexpr, QUERY_FIRST: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """One-kernel forward: per-block inv_rms & logits, register softmax over ``k_total <= BK``, and weighted combine."""
    n = tl.program_id(0).to(tl.int64)
    k_total = k_prev + 1
    blk_n = blk_ptr + n * k_prev * hidden
    part_n = part_ptr + n * hidden
    nk0 = n * k_total
    ks = tl.arange(0, BK)
    k_mask = ks < k_total

    r_vec = tl.zeros((BK,), dtype=tl.float32)
    z0 = tl.full((BK,), -float("inf"), dtype=tl.float32)
    z1 = tl.full((BK,), -float("inf"), dtype=tl.float32)
    z2 = tl.full((BK,), -float("inf"), dtype=tl.float32)
    z3 = tl.full((BK,), -float("inf"), dtype=tl.float32)

    for k in range(k_total):
        is_blk = k < k_prev
        s_base = blk_n + k * hidden
        m_acc = tl.zeros((BD,), dtype=tl.float32)
        u0 = tl.zeros((BD,), dtype=tl.float32)
        u1 = tl.zeros((BD,), dtype=tl.float32)
        u2 = tl.zeros((BD,), dtype=tl.float32)
        u3 = tl.zeros((BD,), dtype=tl.float32)
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(s_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_n + ds, mask=d_mask, other=0.0).to(tl.float32)
            m_acc += s * s
            u0 += s * tl.load(q_ptr + ds, mask=d_mask, other=0.0).to(tl.float32)
            if Q > 1:
                u1 += s * tl.load(q_ptr + hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            if Q > 2:
                u2 += s * tl.load(q_ptr + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            if Q > 3:
                u3 += s * tl.load(q_ptr + 3 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(m_acc, axis=0) / hidden + eps)
        ar = alpha * r
        km = ks == k
        r_vec = tl.where(km, r, r_vec)
        z0 = tl.where(km, ar * tl.sum(u0, axis=0), z0)
        if Q > 1:
            z1 = tl.where(km, ar * tl.sum(u1, axis=0), z1)
        if Q > 2:
            z2 = tl.where(km, ar * tl.sum(u2, axis=0), z2)
        if Q > 3:
            z3 = tl.where(km, ar * tl.sum(u3, axis=0), z3)

    nk_off = nk0 + ks
    tl.store(inv_rms_ptr + nk_off, r_vec, mask=k_mask)
    w0, wr0 = _softmax_wr(z0, r_vec, k_mask)
    tl.store(logits_ptr + nk_off * Q, z0, mask=k_mask)
    tl.store(weights_ptr + nk_off * Q, w0, mask=k_mask)
    wr1 = wr0
    wr2 = wr0
    wr3 = wr0
    if Q > 1:
        w1, wr1 = _softmax_wr(z1, r_vec, k_mask)
        tl.store(logits_ptr + nk_off * Q + 1, z1, mask=k_mask)
        tl.store(weights_ptr + nk_off * Q + 1, w1, mask=k_mask)
    if Q > 2:
        w2, wr2 = _softmax_wr(z2, r_vec, k_mask)
        tl.store(logits_ptr + nk_off * Q + 2, z2, mask=k_mask)
        tl.store(weights_ptr + nk_off * Q + 2, w2, mask=k_mask)
    if Q > 3:
        w3, wr3 = _softmax_wr(z3, r_vec, k_mask)
        tl.store(logits_ptr + nk_off * Q + 3, z3, mask=k_mask)
        tl.store(weights_ptr + nk_off * Q + 3, w3, mask=k_mask)

    if QUERY_FIRST:
        out_n = out_ptr + n * hidden
        out_q_stride = n_tokens.to(tl.int64) * hidden
    else:
        out_n = out_ptr + n * Q * hidden
        out_q_stride = hidden

    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        d_mask = ds < hidden
        y0 = tl.zeros((BD,), dtype=tl.float32)
        y1 = tl.zeros((BD,), dtype=tl.float32)
        y2 = tl.zeros((BD,), dtype=tl.float32)
        y3 = tl.zeros((BD,), dtype=tl.float32)
        for k in range(k_prev):
            s = tl.load(blk_n + k * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            y0 += _pick(wr0, ks, k) * s
            if Q > 1:
                y1 += _pick(wr1, ks, k) * s
            if Q > 2:
                y2 += _pick(wr2, ks, k) * s
            if Q > 3:
                y3 += _pick(wr3, ks, k) * s
        sp = tl.load(part_n + ds, mask=d_mask, other=0.0).to(tl.float32)
        y0 += _pick(wr0, ks, k_prev) * sp
        tl.store(out_n + ds, y0, mask=d_mask)
        if Q > 1:
            y1 += _pick(wr1, ks, k_prev) * sp
            tl.store(out_n + out_q_stride + ds, y1, mask=d_mask)
        if Q > 2:
            y2 += _pick(wr2, ks, k_prev) * sp
            tl.store(out_n + 2 * out_q_stride + ds, y2, mask=d_mask)
        if Q > 3:
            y3 += _pick(wr3, ks, k_prev) * sp
            tl.store(out_n + 3 * out_q_stride + ds, y3, mask=d_mask)


@triton.jit
def _grad_state(
    s, dy0, dy1, dy2, dy3, q0, q1, q2, q3, rw0, rw1, rw2, rw3, rg0, rg1, rg2, rg3, cr2, ks, k, Q: tl.constexpr
):
    gs = _pick(rw0, ks, k) * dy0 + _pick(rg0, ks, k) * q0
    if Q > 1:
        gs = gs + _pick(rw1, ks, k) * dy1 + _pick(rg1, ks, k) * q1
    if Q > 2:
        gs = gs + _pick(rw2, ks, k) * dy2 + _pick(rg2, ks, k) * q2
    if Q > 3:
        gs = gs + _pick(rw3, ks, k) * dy3 + _pick(rg3, ks, k) * q3
    return gs - _pick(cr2, ks, k) * s


@triton.jit(do_not_specialize=["n_tokens", "k_prev", "need_dq"])
def _attn_res_bwd_kernel(
    blk_ptr, part_ptr, q_ptr, inv_rms_ptr, logits_ptr, weights_ptr, dout_ptr, ragz_ptr, dblk_ptr, dpart_ptr,
    n_tokens, k_prev, hidden, inv_hidden, alpha, need_dq,
    Q: tl.constexpr, QUERY_FIRST: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """One-kernel backward: per-block ``gw``, register coefficient prep, and input gradients ``dblk``/``dpart``."""
    n = tl.program_id(0).to(tl.int64)
    k_total = k_prev + 1
    blk_n = blk_ptr + n * k_prev * hidden
    dblk_n = dblk_ptr + n * k_prev * hidden
    part_n = part_ptr + n * hidden
    dpart_n = dpart_ptr + n * hidden
    nk0 = n * k_total
    ks = tl.arange(0, BK)
    k_mask = ks < k_total
    nk_off = nk0 + ks
    if QUERY_FIRST:
        dout_n = dout_ptr + n * hidden
        dout_q_stride = n_tokens.to(tl.int64) * hidden
    else:
        dout_n = dout_ptr + n * Q * hidden
        dout_q_stride = hidden

    r_vec = tl.load(inv_rms_ptr + nk_off, mask=k_mask, other=0.0)
    gw0 = tl.zeros((BK,), dtype=tl.float32)
    gw1 = tl.zeros((BK,), dtype=tl.float32)
    gw2 = tl.zeros((BK,), dtype=tl.float32)
    gw3 = tl.zeros((BK,), dtype=tl.float32)

    for k in range(k_total):
        is_blk = k < k_prev
        s_base = blk_n + k * hidden
        g0 = tl.zeros((BD,), dtype=tl.float32)
        g1 = tl.zeros((BD,), dtype=tl.float32)
        g2 = tl.zeros((BD,), dtype=tl.float32)
        g3 = tl.zeros((BD,), dtype=tl.float32)
        for start in range(0, hidden, BD):
            ds = start + tl.arange(0, BD)
            d_mask = ds < hidden
            if is_blk:
                s = tl.load(s_base + ds, mask=d_mask, other=0.0).to(tl.float32)
            else:
                s = tl.load(part_n + ds, mask=d_mask, other=0.0).to(tl.float32)
            g0 += s * tl.load(dout_n + ds, mask=d_mask, other=0.0).to(tl.float32)
            if Q > 1:
                g1 += s * tl.load(dout_n + dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            if Q > 2:
                g2 += s * tl.load(dout_n + 2 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            if Q > 3:
                g3 += s * tl.load(dout_n + 3 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
        rk = _pick(r_vec, ks, k)
        km = ks == k
        gw0 = tl.where(km, rk * tl.sum(g0, axis=0), gw0)
        if Q > 1:
            gw1 = tl.where(km, rk * tl.sum(g1, axis=0), gw1)
        if Q > 2:
            gw2 = tl.where(km, rk * tl.sum(g2, axis=0), gw2)
        if Q > 3:
            gw3 = tl.where(km, rk * tl.sum(g3, axis=0), gw3)

    r_alpha = r_vec * alpha
    w0 = tl.load(weights_ptr + nk_off * Q, mask=k_mask, other=0.0)
    z0 = tl.load(logits_ptr + nk_off * Q, mask=k_mask, other=0.0)
    cr_acc, rw0, rg0 = _bwd_prep_q(w0, z0, gw0, r_vec, r_alpha)
    if need_dq:
        tl.store(ragz_ptr + nk_off * Q, rg0, mask=k_mask)
    rw1, rg1 = rw0, rg0
    rw2, rg2 = rw0, rg0
    rw3, rg3 = rw0, rg0
    if Q > 1:
        w1 = tl.load(weights_ptr + nk_off * Q + 1, mask=k_mask, other=0.0)
        z1 = tl.load(logits_ptr + nk_off * Q + 1, mask=k_mask, other=0.0)
        cr1, rw1, rg1 = _bwd_prep_q(w1, z1, gw1, r_vec, r_alpha)
        cr_acc += cr1
        if need_dq:
            tl.store(ragz_ptr + nk_off * Q + 1, rg1, mask=k_mask)
    if Q > 2:
        w2 = tl.load(weights_ptr + nk_off * Q + 2, mask=k_mask, other=0.0)
        z2 = tl.load(logits_ptr + nk_off * Q + 2, mask=k_mask, other=0.0)
        cr2, rw2, rg2 = _bwd_prep_q(w2, z2, gw2, r_vec, r_alpha)
        cr_acc += cr2
        if need_dq:
            tl.store(ragz_ptr + nk_off * Q + 2, rg2, mask=k_mask)
    if Q > 3:
        w3 = tl.load(weights_ptr + nk_off * Q + 3, mask=k_mask, other=0.0)
        z3 = tl.load(logits_ptr + nk_off * Q + 3, mask=k_mask, other=0.0)
        cr3, rw3, rg3 = _bwd_prep_q(w3, z3, gw3, r_vec, r_alpha)
        cr_acc += cr3
        if need_dq:
            tl.store(ragz_ptr + nk_off * Q + 3, rg3, mask=k_mask)
    cr2_vec = (cr_acc * inv_hidden) * (r_vec * r_vec)

    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        d_mask = ds < hidden
        dy0 = tl.load(dout_n + ds, mask=d_mask, other=0.0).to(tl.float32)
        q0 = tl.load(q_ptr + ds, mask=d_mask, other=0.0).to(tl.float32)
        dy1 = dy0
        dy2 = dy0
        dy3 = dy0
        q1 = q0
        q2 = q0
        q3 = q0
        if Q > 1:
            dy1 = tl.load(dout_n + dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            q1 = tl.load(q_ptr + hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        if Q > 2:
            dy2 = tl.load(dout_n + 2 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        if Q > 3:
            dy3 = tl.load(dout_n + 3 * dout_q_stride + ds, mask=d_mask, other=0.0).to(tl.float32)
            q3 = tl.load(q_ptr + 3 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        for k in range(k_prev):
            s = tl.load(blk_n + k * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            gs = _grad_state(
                s, dy0, dy1, dy2, dy3, q0, q1, q2, q3, rw0, rw1, rw2, rw3, rg0, rg1, rg2, rg3, cr2_vec, ks, k, Q
            )
            tl.store(dblk_n + k * hidden + ds, gs.to(dblk_ptr.dtype.element_ty), mask=d_mask)
        sp = tl.load(part_n + ds, mask=d_mask, other=0.0).to(tl.float32)
        gsp = _grad_state(
            sp, dy0, dy1, dy2, dy3, q0, q1, q2, q3, rw0, rw1, rw2, rw3, rg0, rg1, rg2, rg3, cr2_vec, ks, k_prev, Q
        )
        tl.store(dpart_n + ds, gsp.to(dpart_ptr.dtype.element_ty), mask=d_mask)


_launch_attn_res_fwd = CachedTritonLauncher(_attn_res_fwd_kernel)
_launch_attn_res_bwd = CachedTritonLauncher(_attn_res_bwd_kernel)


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
        weights = torch.empty_like(logits)

        if n_tokens > 0:
            bd = _col_block(hidden)
            alpha = 1.0 / math.sqrt(hidden)
            key = (blk.dtype, part.dtype, q_c.dtype, hidden, q_count, use_q_first, bd)
            args = (blk, part, q_c, inv_rms, logits, weights, out, n_tokens, k_prev, hidden, eps, alpha)
            _launch_attn_res_fwd(part.device.index or 0, (n_tokens,), key, (*args, q_count, use_q_first, bd, _MAX_K))

        ctx.save_for_backward(blk, part, q_c, inv_rms, logits, weights)
        ctx.meta = (lead_shape, queries.dtype, use_q_first)
        return out.view(q_count, *lead_shape, hidden) if query_first else out.view(*lead_shape, q_count, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blk, part, q_c, inv_rms, logits, weights = ctx.saved_tensors
        n_tokens, k_prev, hidden = blk.shape
        q_count = q_c.shape[0]
        need_dq = ctx.needs_input_grad[2]
        lead_shape, query_dtype, use_q_first = ctx.meta

        dout_shape = (q_count, n_tokens, hidden) if use_q_first else (n_tokens, q_count, hidden)
        dout = grad_out.float().contiguous().view(dout_shape)
        dblk = torch.empty_like(blk)
        dpart = torch.empty_like(part)
        d_query = None

        if n_tokens > 0:
            bd = _col_block(hidden)
            ragz = torch.empty_like(logits) if need_dq else inv_rms
            key = (blk.dtype, part.dtype, q_c.dtype, hidden, q_count, use_q_first, bd)
            scalars = (n_tokens, k_prev, hidden, 1.0 / hidden, 1.0 / math.sqrt(hidden), int(need_dq))
            args = (blk, part, q_c, inv_rms, logits, weights, dout, ragz, dblk, dpart, *scalars)
            _launch_attn_res_bwd(part.device.index or 0, (n_tokens,), key, (*args, q_count, use_q_first, bd, _MAX_K))
            if need_dq:
                d_query_fp32 = torch.zeros((q_count, hidden), device=part.device, dtype=torch.float32)
                for start in range(0, n_tokens, _QUERY_GRAD_ROWS):
                    end = min(start + _QUERY_GRAD_ROWS, n_tokens)
                    coeff = ragz[start:end]
                    if k_prev > 0:
                        c_blk = coeff[:, :-1, :].reshape(-1, q_count).transpose(0, 1)
                        d_query_fp32.addmm_(c_blk, blk[start:end].reshape(-1, hidden).float())
                    d_query_fp32.addmm_(coeff[:, -1, :].transpose(0, 1), part[start:end].float())
                d_query = d_query_fp32.to(query_dtype)
        elif need_dq:
            d_query = torch.zeros((q_count, hidden), device=part.device, dtype=query_dtype)

        return dblk.view(*lead_shape, k_prev, hidden), dpart.view(*lead_shape, hidden), d_query, None, None


def fused_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
    *,
    query_first: bool = False,
) -> torch.Tensor:
    """Fused unweighted RMSNorm + block attention in fp32: ``[Q, ..., D]`` if ``query_first`` else ``[..., Q, D]``."""
    if queries.shape[0] > 4:
        raise ValueError(f"fused_attention_residual takes at most 4 queries, got {queries.shape[0]}")
    if block_states.shape[-2] >= _MAX_K:
        raise ValueError(
            f"fused_attention_residual takes at most {_MAX_K - 1} prior blocks, got {block_states.shape[-2]}"
        )
    return _FusedAttentionResidual.apply(block_states, partial_block_states, queries, float(eps), query_first)


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_rmsnorm_cat_fwd_kernel(
    h_ptr, m_ptr, out_ptr, rh_ptr, rm_ptr, n_tokens, hidden, h_stride, m_stride, eps, BD: tl.constexpr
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
    h_ptr, m_ptr, rh_ptr, rm_ptr, dout_ptr, dh_ptr, dm_ptr, n_tokens, hidden, h_stride, m_stride, BD: tl.constexpr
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


@triton.jit
def _fast_tanh(x):
    """Single-instruction hardware SFU ``tanh.approx.f32`` (SM75+): NaN-free with <5e-7 error and no near-zero cancellation."""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit(do_not_specialize=["n_rows"])
def _message_mix_fwd_kernel(
    h_ptr, msg_ptr, fl_ptr, ml_ptr, out_ptr, n_rows, width, h_stride, m_stride, fl_stride, ml_stride,
    BLOCK: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
        f = _fast_tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
        m = _fast_tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
        tl.store(out_ptr + row * width + cols, (1.0 - f) * h + m * msg, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _message_mix_bwd_kernel(
    h_ptr, msg_ptr, fl_ptr, ml_ptr, dout_ptr, dh_ptr, dmsg_ptr, dfl_ptr, dml_ptr,
    n_rows, width, h_stride, m_stride, fl_stride, ml_stride, BLOCK: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        out_off = row * width + cols
        h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
        f = _fast_tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
        m = _fast_tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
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
        strides = (h_stride, m_stride, fl_stride, ml_stride)
        key = (h_v.dtype, m_v.dtype, fl_v.dtype, ml_v.dtype, width, *strides)
        grid = (triton.cdiv(n_rows, _MIX_ROWS), triton.cdiv(width, _MIX_BLOCK))
        out = torch.empty((n_rows, width), device=h_v.device, dtype=torch.float32)
        if n_rows > 0:
            args = (h_v, m_v, fl_v, ml_v, out, n_rows, width, *strides, _MIX_BLOCK, _MIX_ROWS)
            _launch_message_mix_fwd(h_v.device.index or 0, grid, key, args)
        ctx.save_for_backward(h_v, m_v, fl_v, ml_v)
        ctx.meta = (shape, n_rows, width, strides, key, grid)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h_v, m_v, fl_v, ml_v = ctx.saved_tensors
        shape, n_rows, width, strides, key, grid = ctx.meta
        dy = grad_out.float().contiguous().view(n_rows, width)
        dh = torch.empty((n_rows, width), device=h_v.device, dtype=h_v.dtype)
        dmsg = torch.empty((n_rows, width), device=m_v.device, dtype=m_v.dtype)
        dfl = torch.empty((n_rows, width), device=fl_v.device, dtype=fl_v.dtype)
        dml = torch.empty((n_rows, width), device=ml_v.device, dtype=ml_v.dtype)
        if n_rows > 0:
            args = (h_v, m_v, fl_v, ml_v, dy, dh, dmsg, dfl, dml, n_rows, width, *strides, _MIX_BLOCK, _MIX_ROWS)
            _launch_message_mix_bwd(h_v.device.index or 0, grid, key, args)
        return dh.view(shape), dmsg.view(shape), dfl.view(shape), dml.view(shape)


def fused_message_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logit: torch.Tensor,
    message_logit: torch.Tensor,
) -> torch.Tensor:
    """Fused ``(1 - tanh(forget_logit)) * hidden_states + tanh(message_logit) * message`` in fp32."""
    return _FusedMessageMix.apply(hidden_states, message, forget_logit, message_logit)


@triton.jit(do_not_specialize=["n_rows"])
def _message_mix_rmsnorm_single_fwd_kernel(
    h_ptr, msg_ptr, fl_ptr, ml_ptr, w_ptr, out_ptr, r_ptr,
    n_rows, width, h_stride, m_stride, fl_stride, ml_stride, eps, BD: tl.constexpr,
):  # fmt: skip
    """Single-pass ``rmsnorm((1 - tanh(fl)) * h + tanh(ml) * msg, w).to(out_dtype)`` keeping mix in registers."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    mask = cols < width
    h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
    f = _fast_tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
    m = _fast_tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mix = (1.0 - f) * h + m * msg
    r = tl.rsqrt(tl.sum(mix * mix, axis=0) / width + eps)
    tl.store(r_ptr + row, r)
    tl.store(out_ptr + row * width + cols, (mix * r * w).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _message_mix_rmsnorm_single_bwd_kernel(
    h_ptr, msg_ptr, fl_ptr, ml_ptr, w_ptr, r_ptr, dy_ptr,
    dh_ptr, dmsg_ptr, dfl_ptr, dml_ptr,
    n_rows, width, h_stride, m_stride, fl_stride, ml_stride, BD: tl.constexpr,
):  # fmt: skip
    """Single-pass backward for fused message mix + weighted RMSNorm + output cast."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    mask = cols < width
    out_off = row * width + cols
    h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
    msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
    f = _fast_tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
    m = _fast_tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + out_off, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row)
    mix = (1.0 - f) * h + m * msg
    g = dy * w
    coeff = r * r * r * tl.sum(g * mix, axis=0) / width
    dmix = g * r - mix * coeff
    tl.store(dh_ptr + out_off, (dmix * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dmsg_ptr + out_off, (dmix * m).to(dmsg_ptr.dtype.element_ty), mask=mask)
    tl.store(dfl_ptr + out_off, (-dmix * h * (1.0 - f * f)).to(dfl_ptr.dtype.element_ty), mask=mask)
    tl.store(dml_ptr + out_off, (dmix * msg * (1.0 - m * m)).to(dml_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _message_mix_rmsnorm_loop_fwd_kernel(
    h_ptr, msg_ptr, fl_ptr, ml_ptr, w_ptr, out_ptr, r_ptr,
    n_rows, width, h_stride, m_stride, fl_stride, ml_stride, eps, BD: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BD,), dtype=tl.float32)
    for start in range(0, width, BD):
        cols = start + tl.arange(0, BD)
        mask = cols < width
        h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
        f = _fast_tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
        m = _fast_tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
        mix = (1.0 - f) * h + m * msg
        acc += mix * mix
    r = tl.rsqrt(tl.sum(acc, axis=0) / width + eps)
    tl.store(r_ptr + row, r)
    for start in range(0, width, BD):
        cols = start + tl.arange(0, BD)
        mask = cols < width
        h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
        f = _fast_tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
        m = _fast_tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mix = (1.0 - f) * h + m * msg
        tl.store(out_ptr + row * width + cols, (mix * r * w).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _message_mix_rmsnorm_loop_bwd_kernel(
    h_ptr, msg_ptr, fl_ptr, ml_ptr, w_ptr, r_ptr, dy_ptr,
    dh_ptr, dmsg_ptr, dfl_ptr, dml_ptr,
    n_rows, width, h_stride, m_stride, fl_stride, ml_stride, BD: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    r = tl.load(r_ptr + row)
    dot = tl.zeros((BD,), dtype=tl.float32)
    for start in range(0, width, BD):
        cols = start + tl.arange(0, BD)
        mask = cols < width
        h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
        f = _fast_tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
        m = _fast_tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        mix = (1.0 - f) * h + m * msg
        dot += dy * w * mix
    coeff = r * r * r * tl.sum(dot, axis=0) / width
    for start in range(0, width, BD):
        cols = start + tl.arange(0, BD)
        mask = cols < width
        out_off = row * width + cols
        h = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + row * m_stride + cols, mask=mask, other=0.0).to(tl.float32)
        f = _fast_tanh(tl.load(fl_ptr + row * fl_stride + cols, mask=mask, other=0.0).to(tl.float32))
        m = _fast_tanh(tl.load(ml_ptr + row * ml_stride + cols, mask=mask, other=0.0).to(tl.float32))
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + out_off, mask=mask, other=0.0).to(tl.float32)
        mix = (1.0 - f) * h + m * msg
        dmix = dy * w * r - mix * coeff
        tl.store(dh_ptr + out_off, (dmix * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
        tl.store(dmsg_ptr + out_off, (dmix * m).to(dmsg_ptr.dtype.element_ty), mask=mask)
        tl.store(dfl_ptr + out_off, (-dmix * h * (1.0 - f * f)).to(dfl_ptr.dtype.element_ty), mask=mask)
        tl.store(dml_ptr + out_off, (dmix * msg * (1.0 - m * m)).to(dml_ptr.dtype.element_ty), mask=mask)


_launch_mix_norm_single_fwd = CachedTritonLauncher(_message_mix_rmsnorm_single_fwd_kernel)
_launch_mix_norm_single_bwd = CachedTritonLauncher(_message_mix_rmsnorm_single_bwd_kernel)
_launch_mix_norm_loop_fwd = CachedTritonLauncher(_message_mix_rmsnorm_loop_fwd_kernel)
_launch_mix_norm_loop_bwd = CachedTritonLauncher(_message_mix_rmsnorm_loop_bwd_kernel)


class _FusedMessageMixRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logit: torch.Tensor,
        message_logit: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        width = shape[-1]
        n_rows = hidden_states.numel() // width
        h_v, h_stride = _row_strided_view(hidden_states)
        m_v, m_stride = _row_strided_view(message)
        fl_v, fl_stride = _row_strided_view(forget_logit)
        ml_v, ml_stride = _row_strided_view(message_logit)
        w_c = norm_weight.contiguous()
        strides = (h_stride, m_stride, fl_stride, ml_stride)
        out = torch.empty((n_rows, width), device=h_v.device, dtype=out_dtype)
        r = torch.empty((n_rows,), device=h_v.device, dtype=torch.float32)
        if n_rows > 0:
            if width <= _MIX_NORM_SINGLE_MAX:
                bd = max(64, triton.next_power_of_2(width))
                warps = 8 if bd >= 2048 else 4
                key = (h_v.dtype, m_v.dtype, fl_v.dtype, ml_v.dtype, w_c.dtype, out_dtype, width, *strides, bd, warps)
                args = (h_v, m_v, fl_v, ml_v, w_c, out, r, n_rows, width, *strides, eps, bd)
                _launch_mix_norm_single_fwd(h_v.device.index or 0, (n_rows,), key, args, {"num_warps": warps})
            else:
                key = (h_v.dtype, m_v.dtype, fl_v.dtype, ml_v.dtype, w_c.dtype, out_dtype, width, *strides)
                args = (h_v, m_v, fl_v, ml_v, w_c, out, r, n_rows, width, *strides, eps, _MIX_NORM_LOOP_BD)
                _launch_mix_norm_loop_fwd(h_v.device.index or 0, (n_rows,), key, args, {"num_warps": 8})
        ctx.save_for_backward(h_v, m_v, fl_v, ml_v, w_c, r)
        ctx.meta = (shape, n_rows, width, strides)
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h_v, m_v, fl_v, ml_v, w_c, r = ctx.saved_tensors
        shape, n_rows, width, strides = ctx.meta
        dy = grad_out.contiguous().view(n_rows, width)
        dh = torch.empty((n_rows, width), device=h_v.device, dtype=h_v.dtype)
        dmsg = torch.empty((n_rows, width), device=m_v.device, dtype=m_v.dtype)
        dfl = torch.empty((n_rows, width), device=fl_v.device, dtype=fl_v.dtype)
        dml = torch.empty((n_rows, width), device=ml_v.device, dtype=ml_v.dtype)
        if n_rows > 0:
            if width <= _MIX_NORM_SINGLE_MAX:
                bd = max(64, triton.next_power_of_2(width))
                warps = 8 if bd >= 2048 else 4
                key = (h_v.dtype, m_v.dtype, fl_v.dtype, ml_v.dtype, w_c.dtype, dy.dtype, width, *strides, bd, warps)
                args = (h_v, m_v, fl_v, ml_v, w_c, r, dy, dh, dmsg, dfl, dml, n_rows, width, *strides, bd)
                _launch_mix_norm_single_bwd(h_v.device.index or 0, (n_rows,), key, args, {"num_warps": warps})
            else:
                key = (h_v.dtype, m_v.dtype, fl_v.dtype, ml_v.dtype, w_c.dtype, dy.dtype, width, *strides)
                args = (
                    h_v,
                    m_v,
                    fl_v,
                    ml_v,
                    w_c,
                    r,
                    dy,
                    dh,
                    dmsg,
                    dfl,
                    dml,
                    n_rows,
                    width,
                    *strides,
                    _MIX_NORM_LOOP_BD,
                )
                _launch_mix_norm_loop_bwd(h_v.device.index or 0, (n_rows,), key, args, {"num_warps": 8})
        dw = None
        if ctx.needs_input_grad[4]:
            dw_fp32 = torch.zeros((width,), device=h_v.device, dtype=torch.float32)
            # Recompute mix per chunk only when norm_weight is trainable (skipped under LoRA).
            h_off, m_off, fl_off, ml_off = (t.storage_offset() for t in (h_v, m_v, fl_v, ml_v))
            for start in range(0, n_rows, _QUERY_GRAD_ROWS):
                end = min(start + _QUERY_GRAD_ROWS, n_rows)
                rows = end - start
                h_c = h_v.as_strided((rows, width), (strides[0], 1), h_off + start * strides[0]).float()
                m_c = m_v.as_strided((rows, width), (strides[1], 1), m_off + start * strides[1]).float()
                fl_c = fl_v.as_strided((rows, width), (strides[2], 1), fl_off + start * strides[2]).float()
                ml_c = ml_v.as_strided((rows, width), (strides[3], 1), ml_off + start * strides[3]).float()
                mix_c = (1.0 - torch.tanh(fl_c)) * h_c + torch.tanh(ml_c) * m_c
                dw_fp32 += (dy[start:end].float() * mix_c * r[start:end, None]).sum(dim=0)
            dw = dw_fp32.to(w_c.dtype)
        return dh.view(shape), dmsg.view(shape), dfl.view(shape), dml.view(shape), dw, None, None


def fused_message_mix_rmsnorm(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logit: torch.Tensor,
    message_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused ``rmsnorm((1 - tanh(fl)) * h + tanh(ml) * msg, norm_weight).to(out_dtype)`` in one pass."""
    return _FusedMessageMixRMSNorm.apply(
        hidden_states, message, forget_logit, message_logit, norm_weight, float(eps), out_dtype
    )


def warm_message_mix_rmsnorm_kernels(
    device: torch.device,
    h_dtype: torch.dtype,
    m_dtype: torch.dtype,
    fg_dtype: torch.dtype,
    mg_dtype: torch.dtype,
    norm_dtype: torch.dtype,
    out_dtype: torch.dtype,
    hidden: int,
) -> None:
    """Compile the fused message-mix + weighted RMSNorm kernels for both unpacked and 2H-packed logits."""
    h = torch.zeros(1, 4, hidden, device=device, dtype=h_dtype, requires_grad=True)
    m_buf = torch.zeros(1, 4, 4, hidden, device=device, dtype=m_dtype, requires_grad=True)
    m = m_buf[:, :, 0, :]
    w = torch.ones(hidden, device=device, dtype=norm_dtype)
    fl = torch.zeros(1, 4, hidden, device=device, dtype=fg_dtype, requires_grad=True)
    ml = torch.zeros(1, 4, hidden, device=device, dtype=mg_dtype, requires_grad=True)
    out = fused_message_mix_rmsnorm(h, m, fl, ml, w, 1e-6, out_dtype)
    torch.autograd.grad(out, (h, m_buf, fl, ml), torch.ones_like(out))
    if fg_dtype is mg_dtype:
        packed = torch.zeros(1, 4, 2 * hidden, device=device, dtype=fg_dtype, requires_grad=True)
        out2 = fused_message_mix_rmsnorm(h, m, packed[..., :hidden], packed[..., hidden:], w, 1e-6, out_dtype)
        torch.autograd.grad(out2, (h, m_buf, packed), torch.ones_like(out2))


def warm_attention_residual_kernels(
    device: torch.device,
    blk_dtype: torch.dtype,
    part_dtype: torch.dtype,
    q_dtype: torch.dtype,
    q_count: int,
    hidden: int,
    query_first: bool = False,
) -> None:
    """Compile the attention-residual kernels for ``hidden`` and ``q_count``, forward and backward."""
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
