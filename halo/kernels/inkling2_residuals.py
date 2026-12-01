"""Fused Triton kernels for Inkling 2 attention residuals and Inkling-2-Mini message gates:
weightless RMSNorm + block-attention residual (serving both block and message residuals)
and the dual-RMSNorm concat + tanh mix of ``Inkling2LoopMessageGate``."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# Column tile width (exact divisor of Mini's 2304 and Small's 4608, power of two for tl.arange).
_MAX_BD = 512
# Row chunk size for the atomic-free d_query matmul (skipped when query is frozen, e.g. LoRA).
_QUERY_GRAD_ROWS = 4096


def _col_block(hidden: int) -> int:
    return min(_MAX_BD, triton.next_power_of_2(hidden))


def _k_pad(k_total: int) -> int:
    return 8 if k_total <= 8 else triton.next_power_of_2(k_total)


def _q_pad(q_count: int) -> int:
    return max(2, triton.next_power_of_2(q_count))


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_fwd_kernel(
    blk_ptr,
    part_ptr,
    q_ptr,
    out_ptr,
    inv_rms_ptr,
    weights_ptr,
    n_tokens,
    k_prev,
    hidden,
    eps,
    alpha,
    K_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BD: tl.constexpr,
):
    """Two-pass fused weightless RMSNorm + attention over K = k_prev + 1 block states.

    Exploits linearity of RMSNorm: (r_k * s_k) . q_j = r_k * (s_k . q_j), avoiding any HBM
    materialization of stacked or normalized block states.
    """
    n = tl.program_id(0).to(tl.int64)
    k_total = k_prev + 1
    ks = tl.arange(0, K_PAD)
    qs = tl.arange(0, Q_PAD)
    k_valid = ks < k_total
    blk_mask = ks < k_prev
    is_part = ks == k_prev

    blk_base = blk_ptr + n * k_prev * hidden
    part_base = part_ptr + n * hidden

    m_acc = tl.zeros((K_PAD,), dtype=tl.float32)
    u_acc = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)

    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        d_mask = ds < hidden
        s_blk = tl.load(
            blk_base + ks[:, None] * hidden + ds[None, :],
            mask=blk_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        s_part = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
        s = tl.where(is_part[:, None], s_part[None, :], s_blk)
        m_acc += tl.sum(s * s, axis=1)
        for j in tl.static_range(Q):
            q_j = tl.load(q_ptr + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            dot_j = tl.sum(s * q_j[None, :], axis=1)
            u_acc = tl.where(qs[None, :] == j, u_acc + dot_j[:, None], u_acc)

    r = tl.where(k_valid, tl.rsqrt(m_acc / hidden + eps), 0.0)
    z = tl.where(k_valid[:, None] & (qs[None, :] < Q), (alpha * r)[:, None] * u_acc, -float("inf"))
    z_max = tl.max(z, axis=0)
    exp_z = tl.where(k_valid[:, None] & (qs[None, :] < Q), tl.exp(z - z_max[None, :]), 0.0)
    w = exp_z / tl.maximum(tl.sum(exp_z, axis=0)[None, :], 1e-38)

    tl.store(inv_rms_ptr + n * k_total + ks, r, mask=k_valid)
    tl.store(
        weights_ptr + n * k_total * Q + ks[:, None] * Q + qs[None, :],
        w,
        mask=k_valid[:, None] & (qs[None, :] < Q),
    )

    wr = w * r[:, None]
    out_base = out_ptr + n * Q * hidden
    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        d_mask = ds < hidden
        s_blk = tl.load(
            blk_base + ks[:, None] * hidden + ds[None, :],
            mask=blk_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        s_part = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
        s = tl.where(is_part[:, None], s_part[None, :], s_blk)
        for j in tl.static_range(Q):
            coeff_j = tl.sum(tl.where(qs[None, :] == j, wr, 0.0), axis=1)
            y_j = tl.sum(s * coeff_j[:, None], axis=0)
            tl.store(out_base + j * hidden + ds, y_j, mask=d_mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_bwd_kernel(
    blk_ptr,
    part_ptr,
    q_ptr,
    inv_rms_ptr,
    weights_ptr,
    dout_ptr,
    dblk_ptr,
    dpart_ptr,
    dq_coeff_ptr,
    n_tokens,
    k_prev,
    hidden,
    alpha,
    K_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    BD: tl.constexpr,
    STORE_DQ_COEFF: tl.constexpr,
):
    """Exact two-pass backward for fused attention residual.

    Pass 1 computes per-block softmax gradients gz and RMSNorm projection scalars c_k in registers;
    Pass 2 streams d_block_states and d_partial directly to HBM in their input dtypes.
    """
    n = tl.program_id(0).to(tl.int64)
    k_total = k_prev + 1
    ks = tl.arange(0, K_PAD)
    qs = tl.arange(0, Q_PAD)
    k_valid = ks < k_total
    blk_mask = ks < k_prev
    is_part = ks == k_prev

    r = tl.load(inv_rms_ptr + n * k_total + ks, mask=k_valid, other=0.0)
    w = tl.load(
        weights_ptr + n * k_total * Q + ks[:, None] * Q + qs[None, :],
        mask=k_valid[:, None] & (qs[None, :] < Q),
        other=0.0,
    )

    blk_base = blk_ptr + n * k_prev * hidden
    part_base = part_ptr + n * hidden
    dout_base = dout_ptr + n * Q * hidden

    gw_acc = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
    u_acc = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)

    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        d_mask = ds < hidden
        s_blk = tl.load(
            blk_base + ks[:, None] * hidden + ds[None, :],
            mask=blk_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        s_part = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
        s = tl.where(is_part[:, None], s_part[None, :], s_blk)
        for j in tl.static_range(Q):
            dy_j = tl.load(dout_base + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            q_j = tl.load(q_ptr + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            gw_dot = tl.sum(s * dy_j[None, :], axis=1)
            u_dot = tl.sum(s * q_j[None, :], axis=1)
            gw_acc = tl.where(qs[None, :] == j, gw_acc + gw_dot[:, None], gw_acc)
            u_acc = tl.where(qs[None, :] == j, u_acc + u_dot[:, None], u_acc)

    gw = r[:, None] * gw_acc
    z = (alpha * r)[:, None] * u_acc
    mu = tl.sum(w * gw, axis=0)
    gz = tl.where(k_valid[:, None] & (qs[None, :] < Q), w * (gw - mu[None, :]), 0.0)
    c = tl.sum(w * gw + gz * z, axis=1) / hidden
    c_r2 = c * r * r
    rw = r[:, None] * w
    r_alpha_gz = (alpha * r)[:, None] * gz

    if STORE_DQ_COEFF:
        tl.store(
            dq_coeff_ptr + n * k_total * Q + ks[:, None] * Q + qs[None, :],
            r_alpha_gz,
            mask=k_valid[:, None] & (qs[None, :] < Q),
        )

    dblk_base = dblk_ptr + n * k_prev * hidden
    dpart_base = dpart_ptr + n * hidden
    for start in range(0, hidden, BD):
        ds = start + tl.arange(0, BD)
        d_mask = ds < hidden
        s_blk = tl.load(
            blk_base + ks[:, None] * hidden + ds[None, :],
            mask=blk_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        s_part = tl.load(part_base + ds, mask=d_mask, other=0.0).to(tl.float32)
        s = tl.where(is_part[:, None], s_part[None, :], s_blk)

        gs = -(c_r2[:, None] * s)
        for j in tl.static_range(Q):
            dy_j = tl.load(dout_base + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            q_j = tl.load(q_ptr + j * hidden + ds, mask=d_mask, other=0.0).to(tl.float32)
            rw_j = tl.sum(tl.where(qs[None, :] == j, rw, 0.0), axis=1)
            ragz_j = tl.sum(tl.where(qs[None, :] == j, r_alpha_gz, 0.0), axis=1)
            gs += rw_j[:, None] * dy_j[None, :] + ragz_j[:, None] * q_j[None, :]

        tl.store(
            dblk_base + ks[:, None] * hidden + ds[None, :],
            gs.to(dblk_ptr.dtype.element_ty),
            mask=blk_mask[:, None] & d_mask[None, :],
        )
        gs_part = tl.sum(tl.where(is_part[:, None], gs, 0.0), axis=0)
        tl.store(dpart_base + ds, gs_part.to(dpart_ptr.dtype.element_ty), mask=d_mask)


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

        blk = block_states.contiguous().view(n_tokens, k_prev, hidden)
        part = partial_block_states.contiguous().view(n_tokens, hidden)
        q_fp32 = queries.float().contiguous()

        out = torch.empty((n_tokens, q_count, hidden), device=part.device, dtype=torch.float32)
        k_total = k_prev + 1
        inv_rms = torch.empty((n_tokens, k_total), device=part.device, dtype=torch.float32)
        weights = torch.empty((n_tokens, k_total, q_count), device=part.device, dtype=torch.float32)

        if n_tokens > 0:
            _attn_res_fwd_kernel[(n_tokens,)](
                blk,
                part,
                q_fp32,
                out,
                inv_rms,
                weights,
                n_tokens,
                k_prev,
                hidden,
                eps,
                1.0 / math.sqrt(hidden),
                K_PAD=_k_pad(k_total),
                Q=q_count,
                Q_PAD=_q_pad(q_count),
                BD=_col_block(hidden),
                num_warps=8 if hidden >= 512 else 4,
            )

        ctx.save_for_backward(blk, part, q_fp32, inv_rms, weights)
        ctx.lead_shape = lead_shape
        ctx.query_dtype = queries.dtype
        return out.view(*lead_shape, q_count, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blk, part, q_fp32, inv_rms, weights = ctx.saved_tensors
        n_tokens, k_prev, hidden = blk.shape
        q_count = q_fp32.shape[0]
        k_total = k_prev + 1
        need_dq = ctx.needs_input_grad[2]

        dout = grad_out.float().contiguous().view(n_tokens, q_count, hidden)
        dblk = torch.empty_like(blk)
        dpart = torch.empty_like(part)
        dq_coeff = (
            torch.empty((n_tokens, k_total, q_count), device=part.device, dtype=torch.float32)
            if need_dq
            else weights  # unused pointer placeholder when STORE_DQ_COEFF=False
        )

        if n_tokens > 0:
            _attn_res_bwd_kernel[(n_tokens,)](
                blk,
                part,
                q_fp32,
                inv_rms,
                weights,
                dout,
                dblk,
                dpart,
                dq_coeff,
                n_tokens,
                k_prev,
                hidden,
                1.0 / math.sqrt(hidden),
                K_PAD=_k_pad(k_total),
                Q=q_count,
                Q_PAD=_q_pad(q_count),
                BD=_col_block(hidden),
                STORE_DQ_COEFF=need_dq,
                num_warps=8 if hidden >= 512 else 4,
            )

        d_query = None
        if need_dq:
            d_query_fp32 = torch.zeros((q_count, hidden), device=part.device, dtype=torch.float32)
            for start in range(0, n_tokens, _QUERY_GRAD_ROWS):
                end = min(start + _QUERY_GRAD_ROWS, n_tokens)
                coeff = dq_coeff[start:end]
                if k_prev > 0:
                    c_blk = coeff[:, :-1, :].reshape(-1, q_count).transpose(0, 1)
                    d_query_fp32.addmm_(c_blk, blk[start:end].reshape(-1, hidden).float())
                d_query_fp32.addmm_(coeff[:, -1, :].transpose(0, 1), part[start:end].float())
            d_query = d_query_fp32.to(ctx.query_dtype)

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
