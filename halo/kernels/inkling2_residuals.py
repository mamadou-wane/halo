"""Fused Triton kernels for Inkling 2 attention residuals and Inkling-2-Mini message gates:
two-stage (token, block)-parallel RMSNorm + block-attention residual (serving both block and
message residuals) and the dual-RMSNorm concat + tanh mix of ``Inkling2LoopMessageGate``."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# Column tile widths (exact divisors of Mini's 2304 and Small's 4608, powers of two for tl.arange).
_REDUCE_BD = 512
_STREAM_BD = 256
# Row chunk size for the atomic-free d_query matmul (skipped when query is frozen, e.g. LoRA).
_QUERY_GRAD_ROWS = 4096


def _col_block(hidden: int, cap: int = _REDUCE_BD) -> int:
    return min(cap, triton.next_power_of_2(hidden))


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
    """Per-(token, block) reduction computing inv_rms r_k and scaled logits alpha * r_k * (s_k . q_j).

    Accumulates across hidden chunks in registers before a single final reduction per vector,
    avoiding inner-loop barriers and keeping register usage minimal.
    """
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
    BD: tl.constexpr,
):
    """Streaming 2D-tiled weighted combine: y[n, j, d] = sum_k wr[n, k, j] * s[n, k, d]."""
    n = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1) * BD
    ds = col0 + tl.arange(0, BD)
    d_mask = ds < hidden
    k_total = k_prev + 1
    blk_base = blk_ptr + n * k_prev * hidden + ds
    part_base = part_ptr + n * hidden + ds
    wr_base = wr_ptr + n * k_total * Q
    out_base = out_ptr + n * Q * hidden + ds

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
        tl.store(out_base + 0 * hidden, y0, mask=d_mask)
        tl.store(out_base + 1 * hidden, y1, mask=d_mask)
        tl.store(out_base + 2 * hidden, y2, mask=d_mask)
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
        tl.store(out_base + 0 * hidden, y0, mask=d_mask)
        tl.store(out_base + 1 * hidden, y1, mask=d_mask)
        tl.store(out_base + 2 * hidden, y2, mask=d_mask)
        tl.store(out_base + 3 * hidden, y3, mask=d_mask)
    else:
        for j in range(Q):
            yj = tl.zeros((BD,), dtype=tl.float32)
            for k in range(k_prev):
                s = tl.load(blk_base + k * hidden, mask=d_mask, other=0.0).to(tl.float32)
                yj += tl.load(wr_base + k * Q + j) * s
            sp = tl.load(part_base, mask=d_mask, other=0.0).to(tl.float32)
            yj += tl.load(wr_base + k_prev * Q + j) * sp
            tl.store(out_base + j * hidden, yj, mask=d_mask)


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
    BD: tl.constexpr,
):
    """Per-(token, block) reduction computing gw[n, k, j] = r_k * (s_k . dout_j)."""
    n = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    k_total = k_prev + 1
    is_blk = k < k_prev
    blk_base = blk_ptr + (n * k_prev + k) * hidden
    part_base = part_ptr + n * hidden
    dout_base = dout_ptr + n * Q * hidden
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
            g0 += s * tl.load(dout_base + 0 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            g1 += s * tl.load(dout_base + 1 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            g2 += s * tl.load(dout_base + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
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
            g0 += s * tl.load(dout_base + 0 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            g1 += s * tl.load(dout_base + 1 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            g2 += s * tl.load(dout_base + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            g3 += s * tl.load(dout_base + 3 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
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
                gj += s * tl.load(dout_base + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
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
    BD: tl.constexpr,
):
    """Streaming 2D-tiled input-gradient kernel: gs = sum_j (rw_j * dy_j + ragz_j * q_j) - cr2 * s."""
    nk = tl.program_id(0).to(tl.int64)
    k_total = k_prev + 1
    n = nk // k_total
    k = nk % k_total
    col0 = tl.program_id(1) * BD
    ds = col0 + tl.arange(0, BD)
    d_mask = ds < hidden
    is_blk = k < k_prev

    if is_blk:
        s = tl.load(blk_ptr + (n * k_prev + k) * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
    else:
        s = tl.load(part_ptr + n * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)

    cr2 = tl.load(cr2_ptr + nk)
    gs = -(cr2 * s)
    dout_base = dout_ptr + n * Q * hidden + ds
    rw_base = rw_ptr + nk * Q
    ragz_base = ragz_ptr + nk * Q

    if Q == 1:
        dy0 = tl.load(dout_base, mask=d_mask, other=0.0).to(tl.float32)
        q0 = tl.load(q_ptr + ds, mask=d_mask, other=0.0).to(tl.float32)
        gs += tl.load(rw_base) * dy0 + tl.load(ragz_base) * q0
    elif Q == 3:
        gs += (
            tl.load(rw_base + 0) * tl.load(dout_base + 0 * hidden, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(ragz_base + 0) * tl.load(q_ptr + 0 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(rw_base + 1) * tl.load(dout_base + 1 * hidden, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(ragz_base + 1) * tl.load(q_ptr + 1 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(rw_base + 2) * tl.load(dout_base + 2 * hidden, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(ragz_base + 2) * tl.load(q_ptr + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        )
    elif Q == 4:
        gs += (
            tl.load(rw_base + 0) * tl.load(dout_base + 0 * hidden, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(ragz_base + 0) * tl.load(q_ptr + 0 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(rw_base + 1) * tl.load(dout_base + 1 * hidden, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(ragz_base + 1) * tl.load(q_ptr + 1 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(rw_base + 2) * tl.load(dout_base + 2 * hidden, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(ragz_base + 2) * tl.load(q_ptr + 2 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(rw_base + 3) * tl.load(dout_base + 3 * hidden, mask=d_mask, other=0.0).to(tl.float32)
            + tl.load(ragz_base + 3) * tl.load(q_ptr + 3 * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
        )
    else:
        for j in range(Q):
            dy_j = tl.load(dout_base + j * hidden, mask=d_mask, other=0.0).to(tl.float32)
            q_j = tl.load(q_ptr + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            gs += tl.load(rw_base + j) * dy_j + tl.load(ragz_base + j) * q_j

    if is_blk:
        tl.store(dblk_ptr + (n * k_prev + k) * hidden + ds, gs.to(dblk_ptr.dtype.element_ty), mask=d_mask)
    else:
        tl.store(dpart_ptr + n * hidden + ds, gs.to(dpart_ptr.dtype.element_ty), mask=d_mask)


class _FusedAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        lead_shape = partial_block_states.shape[:-1]
        k_prev = block_states.shape[-2]
        hidden = partial_block_states.shape[-1]
        q_count = queries.shape[0]
        n_tokens = partial_block_states.numel() // hidden
        k_total = k_prev + 1

        blk = block_states.contiguous().view(n_tokens, k_prev, hidden)
        part = partial_block_states.contiguous().view(n_tokens, hidden)
        q_fp32 = queries.float().contiguous()

        out = torch.empty((n_tokens, q_count, hidden), device=part.device, dtype=torch.float32)
        inv_rms = torch.empty((n_tokens, k_total), device=part.device, dtype=torch.float32)
        logits = torch.empty((n_tokens, k_total, q_count), device=part.device, dtype=torch.float32)

        if n_tokens > 0:
            _attn_res_fwd_stats_kernel[(n_tokens, k_total)](
                blk,
                part,
                q_fp32,
                inv_rms,
                logits,
                n_tokens,
                k_prev,
                hidden,
                eps,
                1.0 / math.sqrt(hidden),
                Q=q_count,
                BD=_col_block(hidden, _REDUCE_BD),
                num_warps=4,
            )
            weights = torch.softmax(logits, dim=-2)
            wr = (weights * inv_rms.unsqueeze(-1)).contiguous()
            bd_stream = _col_block(hidden, _STREAM_BD)
            _attn_res_fwd_combine_kernel[(n_tokens, triton.cdiv(hidden, bd_stream))](
                blk, part, wr, out, n_tokens, k_prev, hidden, Q=q_count, BD=bd_stream, num_warps=4
            )
        else:
            weights = torch.empty_like(logits)

        ctx.save_for_backward(blk, part, q_fp32, inv_rms, logits, weights)
        ctx.lead_shape = lead_shape
        ctx.query_dtype = queries.dtype
        return out.view(*lead_shape, q_count, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blk, part, q_fp32, inv_rms, logits, weights = ctx.saved_tensors
        n_tokens, k_prev, hidden = blk.shape
        q_count = q_fp32.shape[0]
        k_total = k_prev + 1
        need_dq = ctx.needs_input_grad[2]

        dout = grad_out.float().contiguous().view(n_tokens, q_count, hidden)
        dblk = torch.empty_like(blk)
        dpart = torch.empty_like(part)
        d_query = None

        if n_tokens > 0:
            gw = torch.empty((n_tokens, k_total, q_count), device=part.device, dtype=torch.float32)
            _attn_res_bwd_gw_kernel[(n_tokens, k_total)](
                blk,
                part,
                inv_rms,
                dout,
                gw,
                n_tokens,
                k_prev,
                hidden,
                Q=q_count,
                BD=_col_block(hidden, _REDUCE_BD),
                num_warps=4,
            )
            alpha = 1.0 / math.sqrt(hidden)
            mu = (weights * gw).sum(dim=-2, keepdim=True)
            gz = weights * (gw - mu)
            cr2 = (((weights * gw + gz * logits).sum(dim=-1) / hidden) * (inv_rms * inv_rms)).contiguous()
            rw = (inv_rms.unsqueeze(-1) * weights).contiguous()
            ragz = ((inv_rms * alpha).unsqueeze(-1) * gz).contiguous()

            bd_stream = _col_block(hidden, _STREAM_BD)
            _attn_res_bwd_grad_kernel[(n_tokens * k_total, triton.cdiv(hidden, bd_stream))](
                blk,
                part,
                q_fp32,
                dout,
                rw,
                ragz,
                cr2,
                dblk,
                dpart,
                n_tokens,
                k_prev,
                hidden,
                Q=q_count,
                BD=bd_stream,
                num_warps=4,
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
        )


def fused_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused unweighted RMSNorm + block-attention residual returning ``[..., Q, D]`` in fp32."""
    return _FusedAttentionResidual.apply(block_states, partial_block_states, queries, float(eps))


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_rmsnorm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rh_ptr,
    rm_ptr,
    n_tokens,
    hidden,
    eps,
    BD: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    in_base = n * hidden
    out_base = n * 2 * hidden

    sh = tl.zeros((BD,), dtype=tl.float32)
    sm = tl.zeros((BD,), dtype=tl.float32)
    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        mask = ds < hidden
        h = tl.load(h_ptr + in_base + ds, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + in_base + ds, mask=mask, other=0.0).to(tl.float32)
        sh += h * h
        sm += m * m

    rh = tl.rsqrt(tl.sum(sh, axis=0) / hidden + eps)
    rm = tl.rsqrt(tl.sum(sm, axis=0) / hidden + eps)
    tl.store(rh_ptr + n, rh)
    tl.store(rm_ptr + n, rm)

    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        mask = ds < hidden
        h = tl.load(h_ptr + in_base + ds, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + in_base + ds, mask=mask, other=0.0).to(tl.float32)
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
    BD: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    in_base = n * hidden
    out_base = n * 2 * hidden
    rh = tl.load(rh_ptr + n)
    rm = tl.load(rm_ptr + n)

    dot_h = tl.zeros((BD,), dtype=tl.float32)
    dot_m = tl.zeros((BD,), dtype=tl.float32)
    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        mask = ds < hidden
        h = tl.load(h_ptr + in_base + ds, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + in_base + ds, mask=mask, other=0.0).to(tl.float32)
        gh = tl.load(dout_ptr + out_base + ds, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(dout_ptr + out_base + hidden + ds, mask=mask, other=0.0).to(tl.float32)
        dot_h += gh * h
        dot_m += gm * m

    ch = rh * rh * rh * tl.sum(dot_h, axis=0) / hidden
    cm = rm * rm * rm * tl.sum(dot_m, axis=0) / hidden
    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        mask = ds < hidden
        h = tl.load(h_ptr + in_base + ds, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + in_base + ds, mask=mask, other=0.0).to(tl.float32)
        gh = tl.load(dout_ptr + out_base + ds, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(dout_ptr + out_base + hidden + ds, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + in_base + ds, (gh * rh - h * ch).to(dh_ptr.dtype.element_ty), mask=mask)
        tl.store(dm_ptr + in_base + ds, (gm * rm - m * cm).to(dm_ptr.dtype.element_ty), mask=mask)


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

        h2d = hidden_states.contiguous().view(n_tokens, hidden)
        m2d = message.contiguous().view(n_tokens, hidden)
        out = torch.empty((n_tokens, 2 * hidden), device=h2d.device, dtype=out_dtype)
        rh = torch.empty((n_tokens,), device=h2d.device, dtype=torch.float32)
        rm = torch.empty((n_tokens,), device=h2d.device, dtype=torch.float32)

        if n_tokens > 0:
            _dual_rmsnorm_cat_fwd_kernel[(n_tokens,)](
                h2d, m2d, out, rh, rm, n_tokens, hidden, eps, BD=_col_block(hidden), num_warps=4
            )

        ctx.save_for_backward(h2d, m2d, rh, rm)
        ctx.lead_shape = lead_shape
        return out.view(*lead_shape, 2 * hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h2d, m2d, rh, rm = ctx.saved_tensors
        n_tokens, hidden = h2d.shape
        dout = grad_out.contiguous().view(n_tokens, 2 * hidden)
        dh = torch.empty_like(h2d)
        dm = torch.empty_like(m2d)
        if n_tokens > 0:
            _dual_rmsnorm_cat_bwd_kernel[(n_tokens,)](
                h2d, m2d, rh, rm, dout, dh, dm, n_tokens, hidden, BD=_col_block(hidden), num_warps=4
            )
        return dh.view(*ctx.lead_shape, hidden), dm.view(*ctx.lead_shape, hidden), None, None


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
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        off = row * width + cols
        h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + off, mask=mask, other=0.0).to(tl.float32)
        f = tanh(tl.load(fl_ptr + off, mask=mask, other=0.0).to(tl.float32))
        m = tanh(tl.load(ml_ptr + off, mask=mask, other=0.0).to(tl.float32))
        tl.store(out_ptr + off, (1.0 - f) * h + m * msg, mask=mask)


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
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        off = row * width + cols
        h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
        msg = tl.load(msg_ptr + off, mask=mask, other=0.0).to(tl.float32)
        f = tanh(tl.load(fl_ptr + off, mask=mask, other=0.0).to(tl.float32))
        m = tanh(tl.load(ml_ptr + off, mask=mask, other=0.0).to(tl.float32))
        dy = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + off, (dy * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
        tl.store(dmsg_ptr + off, (dy * m).to(dmsg_ptr.dtype.element_ty), mask=mask)
        tl.store(dfl_ptr + off, (-dy * h * (1.0 - f * f)).to(dfl_ptr.dtype.element_ty), mask=mask)
        tl.store(dml_ptr + off, (dy * msg * (1.0 - m * m)).to(dml_ptr.dtype.element_ty), mask=mask)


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
        h2d = hidden_states.contiguous().view(n_rows, width)
        msg2d = message.contiguous().view(n_rows, width)
        fl2d = forget_logit.contiguous().view(n_rows, width)
        ml2d = message_logit.contiguous().view(n_rows, width)
        out = torch.empty((n_rows, width), device=h2d.device, dtype=torch.float32)
        if n_rows > 0:
            block, rows = 512, 4
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block))
            _message_mix_fwd_kernel[grid](h2d, msg2d, fl2d, ml2d, out, n_rows, width, BLOCK=block, ROWS=rows)
        ctx.save_for_backward(h2d, msg2d, fl2d, ml2d)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h2d, msg2d, fl2d, ml2d = ctx.saved_tensors
        n_rows, width = h2d.shape
        dy = grad_out.float().contiguous().view(n_rows, width)
        dh = torch.empty_like(h2d)
        dmsg = torch.empty_like(msg2d)
        dfl = torch.empty_like(fl2d)
        dml = torch.empty_like(ml2d)
        if n_rows > 0:
            block, rows = 512, 4
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block))
            _message_mix_bwd_kernel[grid](
                h2d, msg2d, fl2d, ml2d, dy, dh, dmsg, dfl, dml, n_rows, width, BLOCK=block, ROWS=rows
            )
        return dh.view(ctx.shape), dmsg.view(ctx.shape), dfl.view(ctx.shape), dml.view(ctx.shape)


def fused_message_mix(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logit: torch.Tensor,
    message_logit: torch.Tensor,
) -> torch.Tensor:
    """Fused ``(1 - tanh(forget_logit)) * hidden_states + tanh(message_logit) * message`` in fp32."""
    return _FusedMessageMix.apply(hidden_states, message, forget_logit, message_logit)


def warm_attention_residual_kernels(
    device: torch.device, blk_dtype: torch.dtype, part_dtype: torch.dtype, q_count: int, hidden: int
) -> None:
    """Compile the four attention-residual kernels for ``hidden`` and ``q_count``, forward and backward."""
    blk = torch.zeros(1, 4, 2, hidden, device=device, dtype=blk_dtype, requires_grad=True)
    part = torch.zeros(1, 4, hidden, device=device, dtype=part_dtype, requires_grad=True)
    q = torch.zeros(q_count, hidden, device=device, dtype=torch.float32, requires_grad=True)
    out = fused_attention_residual(blk, part, q, 1e-6)
    torch.autograd.grad(out, (blk, part, q), torch.ones_like(out))


def warm_message_gate_kernels(
    device: torch.device, down_dtype: torch.dtype, fg_dtype: torch.dtype, mg_dtype: torch.dtype, hidden: int
) -> None:
    """Compile the dual-RMSNorm concat and tanh-mix kernels for ``hidden``, forward and backward."""
    h = torch.zeros(1, 4, hidden, device=device, dtype=torch.float32, requires_grad=True)
    m = torch.zeros(1, 4, hidden, device=device, dtype=torch.float32, requires_grad=True)
    cat = fused_dual_rmsnorm_cat(h, m, 1e-6, down_dtype)
    torch.autograd.grad(cat, (h, m), torch.ones_like(cat))
    fl = torch.zeros(1, 4, hidden, device=device, dtype=fg_dtype, requires_grad=True)
    ml = torch.zeros(1, 4, hidden, device=device, dtype=mg_dtype, requires_grad=True)
    mix = fused_message_mix(h, m, fl, ml)
    torch.autograd.grad(mix, (h, m, fl, ml), torch.ones_like(mix))
