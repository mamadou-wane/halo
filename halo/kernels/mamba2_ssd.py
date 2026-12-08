"""Fused Triton Mamba-2 SSD chunk scan (forward + backward, native ``seq_idx`` document isolation) and grouped gated
RMSNorm for Nemotron-H."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_MAX_NORM_GROUP = 4096


_CANONICAL_SEQ_IDX_ATTR = "_halo_canonical_seq_idx"


def _canonicalize_seq_idx(seq_idx: torch.Tensor) -> torch.Tensor:
    if not seq_idx.is_inference():
        memo = getattr(seq_idx, _CANONICAL_SEQ_IDX_ATTR, None)
        if memo is not None and memo[0] == seq_idx._version:
            return memo[1]
    B, S = seq_idx.shape
    if S > 1:
        changes = (seq_idx[:, 1:] != seq_idx[:, :-1]).to(torch.int32)
        out = torch.cat(
            [torch.zeros((B, 1), device=seq_idx.device, dtype=torch.int32), changes.cumsum(dim=1, dtype=torch.int32)],
            dim=1,
        )
    else:
        out = torch.zeros((B, S), device=seq_idx.device, dtype=torch.int32)
    if not seq_idx.is_inference():
        setattr(seq_idx, _CANONICAL_SEQ_IDX_ATTR, (seq_idx._version, out))
    return out


def uses_nemotron_mamba_kernels() -> bool:
    """Read per call so tests and A/Bs toggle without reinstalling patches."""
    return env_flag("HALO_NEMOTRON_MAMBA_KERNELS", True)


def _dot_prec(dtype: torch.dtype) -> tuple[int, int, int, int]:
    """Return ``(cb_prec, state_prec, off_prec, intra_prec)`` for ``tl.dot`` (fp32 accumulation always):
    0=ieee fp32, 1=bf16, 2=fp16, 3=tf32.

    For bf16 inputs: raw ``C @ B^T`` and the non-``dA`` off-diagonal state contractions (``C @ states_in`` in
    ``_chunk_scan_fwd_kernel`` and ``x @ dcs`` in ``_bwd_db_kernel``) run on bf16 tensor cores (bf16 shares fp32's
    full 8-bit exponent range so states cannot overflow), while all ``dA``-bearing contractions (``_chunk_state_fwd``,
    ``_chunk_scan_bwd_dstates``, ``_bwd_dcb``, ``_bwd_dc`` at ``BN=64``, ``_bwd_dx``) and intra-chunk ``CB*L``/``dCB``
    dots stay matched in TF32 so ``dda_off`` and ``u_st`` cancel cleanly. For fp16 inputs all intermediate dots stay
    in TF32 so fp32 states never overflow fp16's 65504 ceiling; fp32 inputs use IEEE fp32."""
    if dtype == torch.bfloat16:
        return 1, 3, 1, 3
    if dtype == torch.float16:
        return 2, 3, 3, 3
    return 0, 0, 0, 0


def _tile(dim: int, cap: int = 64) -> int:
    return max(16, min(cap, triton.next_power_of_2(dim)))


@triton.jit
def _dot(a, b, acc, DOT_PREC: tl.constexpr):
    if DOT_PREC == 1:
        return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
    elif DOT_PREC == 2:
        return tl.dot(a.to(tl.float16), b.to(tl.float16), acc=acc, out_dtype=tl.float32)
    elif DOT_PREC == 3:
        return tl.dot(a, b, acc=acc, input_precision="tf32", out_dtype=tl.float32)
    else:
        return tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)


@triton.jit
def _softplus_fp32(x):
    """Overflow- and underflow-stable fp32 softplus."""
    x_s = tl.where(x > 20.0, 0.0, x)
    e = tl.exp(x_s)
    u = 1.0 + e
    sp = tl.where(u == 1.0, e, tl.log(u) * (e / (u - 1.0)))
    return tl.where(x > 20.0, x, sp)


@triton.jit
def _tri_coords(tri):
    m = ((tl.sqrt(8.0 * tri.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
    m = tl.where((m + 1) * (m + 2) // 2 <= tri, m + 1, m)
    m = tl.where(m * (m + 1) // 2 > tri, m - 1, m)
    return m, tri - (m * (m + 1)) // 2


@triton.jit(do_not_specialize=["S", "n_chunks", "sdt_b", "sdt_s", "dt_min", "dt_max"])
def _chunk_cumsum_fwd_kernel(
    dt_ptr, a_ptr, bias_ptr, dt_out_ptr, da_hi_ptr, da_lo_ptr,
    S, n_chunks, sdt_b, sdt_s, dt_min, dt_max,
    HAS_BIAS: tl.constexpr, DT_SOFTPLUS: tl.constexpr,
    H: tl.constexpr, Q: tl.constexpr, BQ: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bc // n_chunks
    c = bc - b * n_chunks
    offs = tl.arange(0, BQ)
    t = c * Q + offs
    valid = (offs < Q) & (t < S)
    dt_raw = tl.load(dt_ptr + b * sdt_b + t * sdt_s + h, mask=valid, other=0.0)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + h).to(dt_raw.dtype).to(tl.float32)
        dt_val = (dt_raw.to(tl.float32) + bias).to(dt_raw.dtype).to(tl.float32)
    else:
        dt_val = dt_raw.to(tl.float32)
    if DT_SOFTPLUS:
        dt_val = _softplus_fp32(dt_val)
    dt_val = tl.minimum(tl.maximum(dt_val, dt_min), dt_max)
    dt_clamped = tl.where(valid, dt_val.to(dt_raw.dtype).to(tl.float32), 0.0)
    a_val = tl.load(a_ptr + h).to(tl.float32)
    # Accumulate in fp64 (1D Q=128) and split into fp32 (hi, lo) pair so 2D kernels get 48-bit cancellation-free
    # differences using pure full-rate fp32 arithmetic on Blackwell.
    da_cs64 = tl.cumsum((dt_clamped * a_val).to(tl.float64), axis=0)
    da_hi = da_cs64.to(tl.float32)
    da_lo = (da_cs64 - da_hi.to(tl.float64)).to(tl.float32)
    out_base = (b * H + h) * (n_chunks * Q) + c * Q
    in_q = offs < Q
    tl.store(dt_out_ptr + out_base + offs, dt_clamped, mask=in_q)
    tl.store(da_hi_ptr + out_base + offs, da_hi, mask=in_q)
    tl.store(da_lo_ptr + out_base + offs, da_lo, mask=in_q)


@triton.jit(do_not_specialize=["S", "n_chunks", "sdt_b", "sdt_s", "sddt_s", "dt_min", "dt_max"])
def _chunk_cumsum_bwd_kernel(
    dt_ptr, a_ptr, bias_ptr, dt_out_ptr, ddt_out_ptr, dda_intra_ptr, off_row_ptr, off_col_ptr,
    u_st_ptr, dda_off_ptr, dda_part_ptr, dd_part_ptr, ddt_raw_ptr, param_part_ptr,
    S, n_chunks, sdt_b, sdt_s, sddt_s, dt_min, dt_max,
    HAS_BIAS: tl.constexpr, HAS_D: tl.constexpr, DT_SOFTPLUS: tl.constexpr,
    H: tl.constexpr, Q: tl.constexpr, BQ: tl.constexpr,
    N_Q: tl.constexpr, BM_DCB: tl.constexpr, N_N: tl.constexpr, N_PN: tl.constexpr, BPN_PART: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bc // n_chunks
    c = bc - b * n_chunks
    offs = tl.arange(0, BQ)
    in_q = offs < Q
    t = c * Q + offs
    valid = in_q & (t < S)
    base = (b * H + h) * (n_chunks * Q) + c * Q
    # Subtraction-free d(dA[l]) assembly in pure fp32:
    #   intra: diag + strict lower-tri off_row/off_col block sums (folded here; off_row/off_col need no zeros memset)
    #   u_st:  sum_{k < l} u_st[k]           (exclusive forward cumsum; never touches u_st[Q-1])
    #   off:   sum_{m >= l} dda_off[m]       (inclusive reverse cumsum, N_N tiles reduced in registers)
    #   part:  state-passing d(da_cs[Q-1])   (N_PN partials reduced in registers and broadcast to all l)
    dda_i = tl.load(dda_intra_ptr + base + offs, mask=in_q, other=0.0)
    if N_Q > 1:
        bhc_nq_base = ((b * H + h) * n_chunks + c) * (N_Q * Q)
        blk_id = offs // BM_DCB
        blk_ids = tl.arange(0, N_Q)
        in_blk_shift = in_q & ((offs % BM_DCB) != 0)
        col_prev_sum = tl.zeros((BQ,), dtype=tl.float32)
        row_sum = tl.zeros((BQ,), dtype=tl.float32)
        cross_blk = tl.zeros((N_Q,), dtype=tl.float32)
        for r in tl.static_range(N_Q):
            col_prev_sum = col_prev_sum + tl.load(
                off_col_ptr + bhc_nq_base + r * Q + (offs - 1), mask=in_blk_shift & (r > blk_id), other=0.0
            )
            row_r = tl.load(off_row_ptr + bhc_nq_base + r * Q + offs, mask=in_q & (r < blk_id), other=0.0)
            row_sum = row_sum + row_r
            if N_Q > 2:
                blk_tots = tl.sum(tl.reshape(row_r, (N_Q, BM_DCB)), axis=1)
                suf = tl.sum(tl.where(blk_ids[None, :] > blk_ids[:, None], blk_tots[None, :], 0.0), axis=1)
                cross_blk = cross_blk + tl.where(blk_ids > r, suf, 0.0)
        col_2d = tl.reshape(col_prev_sum, (N_Q, BM_DCB))
        row_2d = tl.reshape(row_sum, (N_Q, BM_DCB))
        dda_i = (
            dda_i
            + tl.reshape(tl.cumsum(col_2d, axis=1), (BQ,))
            + tl.reshape(tl.cumsum(row_2d, axis=1, reverse=True), (BQ,))
        )
        if N_Q > 2:
            dda_i = dda_i + tl.reshape(tl.broadcast_to(cross_blk[:, None], (N_Q, BM_DCB)), (BQ,))
    u_prev = tl.load(u_st_ptr + base + offs - 1, mask=in_q & (offs > 0), other=0.0)
    dda_u = tl.cumsum(u_prev, axis=0)
    bhc_nn_base = ((b * H + h) * n_chunks + c) * (N_N * Q)
    off_m = tl.zeros((BQ,), dtype=tl.float32)
    for rn in tl.static_range(N_N):
        off_m = off_m + tl.load(dda_off_ptr + bhc_nn_base + rn * Q + offs, mask=in_q, other=0.0)
    dda_o = tl.cumsum(off_m, axis=0, reverse=True)
    bhc_pn_base = ((b * H + h) * n_chunks + c) * N_PN
    if N_PN == 1:
        dda_p = tl.load(dda_part_ptr + bhc_pn_base)
    else:
        pn_offs = tl.arange(0, BPN_PART)
        dda_p = tl.sum(tl.load(dda_part_ptr + bhc_pn_base + pn_offs, mask=pn_offs < N_PN, other=0.0), axis=0)
    dda = tl.where(valid, dda_i + dda_u + dda_o + dda_p, 0.0)

    dt_clamped = tl.load(dt_out_ptr + base + offs, mask=valid, other=0.0)
    ddt_o = tl.load(ddt_out_ptr + base + offs, mask=valid, other=0.0)
    a_val = tl.load(a_ptr + h).to(tl.float32)
    ddt_tot = ddt_o + a_val * dda
    stride_p = tl.num_programs(0).to(tl.int64) * H
    tl.store(param_part_ptr + bc * H + h, tl.sum(dt_clamped * dda, axis=0))

    dt_raw = tl.load(dt_ptr + b * sdt_b + t * sdt_s + h, mask=valid, other=0.0)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + h).to(dt_raw.dtype).to(tl.float32)
        dt_pre = (dt_raw.to(tl.float32) + bias).to(dt_raw.dtype).to(tl.float32)
    else:
        dt_pre = dt_raw.to(tl.float32)
    if DT_SOFTPLUS:  # noqa: SIM108
        dt_sp = _softplus_fp32(dt_pre)
    else:
        dt_sp = dt_pre
    in_bounds = valid & (dt_sp >= dt_min) & (dt_sp <= dt_max)
    g = tl.where(in_bounds, ddt_tot, 0.0)
    if DT_SOFTPLUS:
        g = g * tl.sigmoid(dt_pre)
    tl.store(ddt_raw_ptr + (b * S + t) * sddt_s + h, g.to(dt_raw.dtype), mask=valid)
    tl.store(param_part_ptr + stride_p + bc * H + h, tl.sum(g, axis=0) if HAS_BIAS else 0.0)
    dd_chunk = tl.sum(tl.load(dd_part_ptr + base + offs, mask=valid, other=0.0), axis=0) if HAS_D else 0.0
    tl.store(param_part_ptr + 2 * stride_p + bc * H + h, dd_chunk)


@triton.jit(do_not_specialize=["S", "n_chunks", "sx_b", "sx_s", "sx_h", "sb_b", "sb_s", "sb_g", "sseq_b"])
def _chunk_state_fwd_kernel(
    x_ptr, b_ptr, dt_out_ptr, da_hi_ptr, da_lo_ptr, seq_ptr, st_ptr,
    S, n_chunks, sx_b, sx_s, sx_h, sb_b, sb_s, sb_g, sseq_b,
    HAS_SEQ_IDX: tl.constexpr, DOT_PREC: tl.constexpr,
    H: tl.constexpr, R: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr,
    BP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pn = tl.program_id(2)
    b = bc // n_chunks
    c = bc - b * n_chunks
    g = h // R
    n_n = tl.cdiv(N, BN)
    pid_p = pn // n_n
    pid_n = pn - pid_p * n_n

    p_off = pid_p * BP + tl.arange(0, BP)
    n_off = pid_n * BN + tl.arange(0, BN)
    p_m = p_off < P
    n_m = n_off < N
    da_base = (b * H + h) * (n_chunks * Q) + c * Q
    da_last_hi = tl.load(da_hi_ptr + da_base + (Q - 1))
    da_last_lo = tl.load(da_lo_ptr + da_base + (Q - 1))
    if HAS_SEQ_IDX:
        last_t = tl.minimum(c * Q + (Q - 1), S - 1)
        d_last = tl.load(seq_ptr + b * sseq_b + last_t)

    acc = tl.zeros((BP, BN), dtype=tl.float32)
    for k0 in range(0, Q, BK):
        k = k0 + tl.arange(0, BK)
        t = c * Q + k
        km = (k < Q) & (t < S)
        dt_k = tl.load(dt_out_ptr + da_base + k, mask=km, other=0.0)
        da_k_hi = tl.load(da_hi_ptr + da_base + k, mask=km, other=0.0)
        da_k_lo = tl.load(da_lo_ptr + da_base + k, mask=km, other=0.0)
        if HAS_SEQ_IDX:
            d_k = tl.load(seq_ptr + b * sseq_b + t, mask=km, other=-2)
            same = km & (d_k == d_last)
        else:
            same = km
        diff = (da_last_hi - da_k_hi) + (da_last_lo - da_k_lo)
        sc = tl.where(same, tl.exp(tl.where(same, diff, -1e9)) * dt_k, 0.0)
        # x_k: [BK, BP] coalesced load -> transpose to [BP, BK]; B: [BK, BN]
        x_ptrs = x_ptr + b * sx_b + t[:, None] * sx_s + h * sx_h + p_off[None, :]
        x_k = tl.load(x_ptrs, mask=same[:, None] & p_m[None, :], other=0.0).to(tl.float32) * sc[:, None]
        b_ptrs = b_ptr + b * sb_b + t[:, None] * sb_s + g * sb_g + n_off[None, :]
        b_t = tl.load(b_ptrs, mask=same[:, None] & n_m[None, :], other=0.0).to(tl.float32)
        acc = _dot(tl.trans(x_k), b_t, acc, DOT_PREC)

    st_base = (bc * H + h) * (P * N)
    tl.store(
        st_ptr + st_base + p_off[:, None].to(tl.int64) * N + n_off[None, :], acc, mask=p_m[:, None] & n_m[None, :]
    )


@triton.jit(do_not_specialize=["S", "n_chunks", "sseq_b"])
def _state_passing_fwd_kernel(
    cs_ptr, da_cs_ptr, init_ptr, seq_ptr, st_in_ptr, fin_ptr,
    S, n_chunks, sseq_b,
    HAS_INIT: tl.constexpr, HAS_FINAL: tl.constexpr, HAS_SEQ_IDX: tl.constexpr,
    H: tl.constexpr, PN: tl.constexpr, Q: tl.constexpr, BPN: tl.constexpr,
):  # fmt: skip
    bh = tl.program_id(0).to(tl.int64)
    pid_pn = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh - b * H
    offs = pid_pn * BPN + tl.arange(0, BPN)
    m = offs < PN
    if HAS_INIT:
        s = tl.load(init_ptr + bh * PN + offs, mask=m, other=0.0).to(tl.float32)
    else:
        s = tl.zeros((BPN,), dtype=tl.float32)
    da_row = bh * (n_chunks * Q)
    for c in tl.range(0, n_chunks):
        c64 = tl.cast(c, tl.int64)
        idx = ((b * n_chunks + c64) * H + h) * PN + offs
        tl.store(st_in_ptr + idx, s, mask=m)
        cs = tl.load(cs_ptr + idx, mask=m, other=0.0)
        if HAS_SEQ_IDX:
            last_t = tl.minimum(c64 * Q + (Q - 1), S - 1)
            prev_t = tl.maximum(c64 * Q - 1, 0)
            d_last = tl.load(seq_ptr + b * sseq_b + last_t)
            d_prev = tl.load(seq_ptr + b * sseq_b + prev_t)
            same = (c64 > 0) & (d_last == d_prev)
            decay = tl.where(same, tl.exp(tl.load(da_cs_ptr + da_row + c64 * Q + (Q - 1))), 0.0)
        else:
            decay = tl.exp(tl.load(da_cs_ptr + da_row + c64 * Q + (Q - 1)))
        s = decay * s + cs
    if HAS_FINAL:
        tl.store(fin_ptr + bh * PN + offs, s, mask=m)


@triton.jit(do_not_specialize=["S", "n_chunks", "sseq_b"])
def _state_passing_bwd_kernel(
    st_in_ptr, dsloc_ptr, da_cs_ptr, dfin_ptr, seq_ptr, dcs_ptr, dinit_ptr, dda_part_ptr,
    S, n_chunks, sseq_b,
    HAS_INIT: tl.constexpr, HAS_DFIN: tl.constexpr, HAS_SEQ_IDX: tl.constexpr,
    H: tl.constexpr, PN: tl.constexpr, Q: tl.constexpr, BPN: tl.constexpr, N_PN: tl.constexpr,
):  # fmt: skip
    bh = tl.program_id(0).to(tl.int64)
    pid_pn = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh - b * H
    offs = pid_pn * BPN + tl.arange(0, BPN)
    m = offs < PN
    if HAS_DFIN:
        ds = tl.load(dfin_ptr + bh * PN + offs, mask=m, other=0.0).to(tl.float32)
    else:
        ds = tl.zeros((BPN,), dtype=tl.float32)
    da_row = bh * (n_chunks * Q)
    for rev in tl.range(0, n_chunks):
        c64 = tl.cast(n_chunks - 1 - rev, tl.int64)
        idx = ((b * n_chunks + c64) * H + h) * PN + offs
        tl.store(dcs_ptr + idx, ds, mask=m)
        s_in = tl.load(st_in_ptr + idx, mask=m, other=0.0)
        dsloc = tl.load(dsloc_ptr + idx, mask=m, other=0.0)
        if HAS_SEQ_IDX:
            last_t = tl.minimum(c64 * Q + (Q - 1), S - 1)
            prev_t = tl.maximum(c64 * Q - 1, 0)
            d_last = tl.load(seq_ptr + b * sseq_b + last_t)
            d_prev = tl.load(seq_ptr + b * sseq_b + prev_t)
            same = (c64 > 0) & (d_last == d_prev)
            decay = tl.where(same, tl.exp(tl.load(da_cs_ptr + da_row + c64 * Q + (Q - 1))), 0.0)
        else:
            decay = tl.exp(tl.load(da_cs_ptr + da_row + c64 * Q + (Q - 1)))
        dda_c = tl.sum(ds * (decay * s_in), axis=0)
        tl.store(dda_part_ptr + (bh * n_chunks + c64) * N_PN + pid_pn, dda_c)
        ds = decay * ds + dsloc
    if HAS_INIT:
        tl.store(dinit_ptr + bh * PN + offs, ds, mask=m)


@triton.jit(do_not_specialize=["S", "n_chunks", "sc_b", "sc_s", "sc_g", "sb_b", "sb_s", "sb_g"])
def _bmm_cb_fwd_kernel(
    c_ptr, b_ptr, cb_ptr,
    S, n_chunks, sc_b, sc_s, sc_g, sb_b, sb_s, sb_g,
    DOT_PREC: tl.constexpr,
    G: tl.constexpr, N: tl.constexpr, Q: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    tri = tl.program_id(2)
    b = bc // n_chunks
    c = bc - b * n_chunks
    pid_m, pid_n = _tri_coords(tri)

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    tm = c * Q + m_off
    tn = c * Q + n_off
    mm = (m_off < Q) & (tm < S)
    nm = (n_off < Q) & (tn < S)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, N, BK):
        k = k0 + tl.arange(0, BK)
        km = k < N
        c_t = tl.load(
            c_ptr + b * sc_b + tm[:, None] * sc_s + g * sc_g + k[None, :], mask=mm[:, None] & km[None, :], other=0.0
        ).to(tl.float32)
        b_n = tl.load(
            b_ptr + b * sb_b + tn[:, None] * sb_s + g * sb_g + k[None, :], mask=nm[:, None] & km[None, :], other=0.0
        ).to(tl.float32)
        acc = _dot(c_t, tl.trans(b_n), acc, DOT_PREC)
    cb_base = (bc * G + g) * (Q * Q)
    tl.store(
        cb_ptr + cb_base + m_off[:, None].to(tl.int64) * Q + n_off[None, :],
        acc,
        mask=(m_off < Q)[:, None] & (n_off < Q)[None, :],
    )


@triton.jit(do_not_specialize=["S", "n_chunks", "sx_b", "sx_s", "sx_h", "sc_b", "sc_s", "sc_g", "sseq_b"])
def _chunk_scan_fwd_kernel(
    cb_ptr, x_ptr, dt_out_ptr, da_hi_ptr, da_lo_ptr, c_ptr, st_in_ptr, d_ptr, seq_ptr, out_ptr,
    S, n_chunks, sx_b, sx_s, sx_h, sc_b, sc_s, sc_g, sseq_b,
    HAS_D: tl.constexpr, HAS_SEQ_IDX: tl.constexpr, OFF_PREC: tl.constexpr, INTRA_PREC: tl.constexpr,
    H: tl.constexpr, G: tl.constexpr, R: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr,
    BM: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    mp = tl.program_id(2)
    b = bc // n_chunks
    c = bc - b * n_chunks
    g = h // R
    n_p = tl.cdiv(P, BP)
    pid_m = mp // n_p
    pid_p = mp - pid_m * n_p

    m_off = pid_m * BM + tl.arange(0, BM)
    p_off = pid_p * BP + tl.arange(0, BP)
    tm = c * Q + m_off
    mm = (m_off < Q) & (tm < S)
    pm = p_off < P
    da_base = (b * H + h) * (n_chunks * Q) + c * Q
    da_m_hi = tl.load(da_hi_ptr + da_base + m_off, mask=mm, other=0.0)
    da_m_lo = tl.load(da_lo_ptr + da_base + m_off, mask=mm, other=0.0)
    if HAS_SEQ_IDX:
        d_m = tl.load(seq_ptr + b * sseq_b + tm, mask=mm, other=-2)
        d_prev = tl.load(seq_ptr + b * sseq_b + tl.maximum(c * Q - 1, 0))

    # Off-diagonal: C[m, n] @ states_in[p, n]^T * exp(da_m)
    acc = tl.zeros((BM, BP), dtype=tl.float32)
    st_base = (bc * H + h) * (P * N)
    for n0 in range(0, N, BN):
        n = n0 + tl.arange(0, BN)
        nm = n < N
        c_t = tl.load(
            c_ptr + b * sc_b + tm[:, None] * sc_s + g * sc_g + n[None, :], mask=mm[:, None] & nm[None, :], other=0.0
        ).to(tl.float32)
        s_p = tl.load(
            st_in_ptr + st_base + p_off[:, None].to(tl.int64) * N + n[None, :],
            mask=pm[:, None] & nm[None, :],
            other=0.0,
        )
        acc = _dot(c_t, tl.trans(s_p), acc, OFF_PREC)
    if HAS_SEQ_IDX:  # noqa: SIM108
        off_ok = mm & (c > 0) & (d_m == d_prev)
    else:
        off_ok = mm
    acc = acc * tl.where(off_ok, tl.exp(tl.where(off_ok, da_m_hi, -1e9)), 0.0)[:, None]

    # Intra-chunk strict lower diagonal (k < m): (CB * L) @ (x * dt); k == m added exactly below.
    cb_base = (bc * G + g) * (Q * Q)
    k_limit = tl.minimum((pid_m + 1) * BM, Q)
    for k0 in tl.range(0, k_limit, BK):
        k = k0 + tl.arange(0, BK)
        tk = c * Q + k
        km = (k < Q) & (tk < S)
        cb_t = tl.load(
            cb_ptr + cb_base + m_off[:, None].to(tl.int64) * Q + k[None, :], mask=mm[:, None] & km[None, :], other=0.0
        )
        da_k_hi = tl.load(da_hi_ptr + da_base + k, mask=km, other=0.0)
        da_k_lo = tl.load(da_lo_ptr + da_base + k, mask=km, other=0.0)
        dt_k = tl.load(dt_out_ptr + da_base + k, mask=km, other=0.0)
        causal = mm[:, None] & km[None, :] & (m_off[:, None] > k[None, :])
        if HAS_SEQ_IDX:
            d_k = tl.load(seq_ptr + b * sseq_b + tk, mask=km, other=-3)
            causal = causal & (d_m[:, None] == d_k[None, :])
        diff = (da_m_hi[:, None] - da_k_hi[None, :]) + (da_m_lo[:, None] - da_k_lo[None, :])
        l_t = tl.where(causal, cb_t * tl.exp(tl.where(causal, diff, -1e9)), 0.0)
        x_k = tl.load(
            x_ptr + b * sx_b + tk[:, None] * sx_s + h * sx_h + p_off[None, :],
            mask=km[:, None] & pm[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = _dot(l_t, x_k * dt_k[:, None], acc, INTRA_PREC)

    cb_diag = tl.load(cb_ptr + cb_base + m_off.to(tl.int64) * Q + m_off, mask=mm, other=0.0)
    dt_m = tl.load(dt_out_ptr + da_base + m_off, mask=mm, other=0.0)
    self_scale = cb_diag * dt_m + (tl.load(d_ptr + h).to(tl.float32) if HAS_D else 0.0)
    x_m = tl.load(
        x_ptr + b * sx_b + tm[:, None] * sx_s + h * sx_h + p_off[None, :],
        mask=mm[:, None] & pm[None, :],
        other=0.0,
    ).to(tl.float32)
    acc = acc + x_m * self_scale[:, None]

    out_base = (b * S + tm[:, None]) * (H * P) + h * P + p_off[None, :]
    tl.store(out_ptr + out_base, acc, mask=mm[:, None] & pm[None, :])


@triton.jit(do_not_specialize=["S", "n_chunks", "sc_b", "sc_s", "sc_g", "sseq_b"])
def _chunk_scan_bwd_dstates_kernel(
    dout_ptr, c_ptr, da_cs_ptr, seq_ptr, dsloc_ptr,
    S, n_chunks, sc_b, sc_s, sc_g, sseq_b,
    HAS_SEQ_IDX: tl.constexpr, DOT_PREC: tl.constexpr,
    H: tl.constexpr, R: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr,
    BP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pn = tl.program_id(2)
    b = bc // n_chunks
    c = bc - b * n_chunks
    g = h // R
    n_n = tl.cdiv(N, BN)
    pid_p = pn // n_n
    pid_n = pn - pid_p * n_n

    p_off = pid_p * BP + tl.arange(0, BP)
    n_off = pid_n * BN + tl.arange(0, BN)
    pm = p_off < P
    nm = n_off < N
    da_base = (b * H + h) * (n_chunks * Q) + c * Q
    if HAS_SEQ_IDX:
        d_prev = tl.load(seq_ptr + b * sseq_b + tl.maximum(c * Q - 1, 0))

    acc = tl.zeros((BP, BN), dtype=tl.float32)
    for k0 in range(0, Q, BK):
        k = k0 + tl.arange(0, BK)
        tk = c * Q + k
        km = (k < Q) & (tk < S)
        da_k = tl.load(da_cs_ptr + da_base + k, mask=km, other=0.0)
        if HAS_SEQ_IDX:
            d_k = tl.load(seq_ptr + b * sseq_b + tk, mask=km, other=-2)
            ok = km & (c > 0) & (d_k == d_prev)
        else:
            ok = km
        sc = tl.where(ok, tl.exp(tl.where(ok, da_k, -1e9)), 0.0)
        do_k = (
            tl.load(
                dout_ptr + (b * S + tk[:, None]) * (H * P) + h * P + p_off[None, :],
                mask=ok[:, None] & pm[None, :],
                other=0.0,
            ).to(tl.float32)
            * sc[:, None]
        )
        c_t = tl.load(
            c_ptr + b * sc_b + tk[:, None] * sc_s + g * sc_g + n_off[None, :],
            mask=ok[:, None] & nm[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = _dot(tl.trans(do_k), c_t, acc, DOT_PREC)

    st_base = (bc * H + h) * (P * N)
    tl.store(
        dsloc_ptr + st_base + p_off[:, None].to(tl.int64) * N + n_off[None, :], acc, mask=pm[:, None] & nm[None, :]
    )


@triton.jit(do_not_specialize=["S", "n_chunks", "sx_b", "sx_s", "sx_h", "sseq_b"])
def _bwd_dcb_kernel(
    dout_ptr, x_ptr, cb_ptr, dt_out_ptr, da_hi_ptr, da_lo_ptr, seq_ptr,
    dcb_ptr, dda_diag_ptr, off_row_ptr, off_col_ptr,
    S, n_chunks, sx_b, sx_s, sx_h, sseq_b,
    HAS_SEQ_IDX: tl.constexpr, DOT_PREC: tl.constexpr,
    H: tl.constexpr, G: tl.constexpr, R: tl.constexpr, P: tl.constexpr, Q: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr, N_Q: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    tri = tl.program_id(2)
    b = bc // n_chunks
    c = bc - b * n_chunks
    pid_m, pid_n = _tri_coords(tri)

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    tm = c * Q + m_off
    tn = c * Q + n_off
    mm = (m_off < Q) & (tm < S)
    nm = (n_off < Q) & (tn < S)
    cb_base = (bc * G + g) * (Q * Q)

    causal = mm[:, None] & nm[None, :] & (m_off[:, None] >= n_off[None, :])
    if HAS_SEQ_IDX:
        d_m = tl.load(seq_ptr + b * sseq_b + tm, mask=mm, other=-2)
        d_n = tl.load(seq_ptr + b * sseq_b + tn, mask=nm, other=-3)
        causal = causal & (d_m[:, None] == d_n[None, :])
    strict = causal & (m_off[:, None] > n_off[None, :])
    cb_tile = tl.load(
        cb_ptr + cb_base + m_off[:, None].to(tl.int64) * Q + n_off[None, :],
        mask=strict,
        other=0.0,
    )

    dcb_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for r in range(0, R):
        h = g * R + r
        da_base = (b * H + h) * (n_chunks * Q) + c * Q
        da_m_hi = tl.load(da_hi_ptr + da_base + m_off, mask=mm, other=0.0)
        da_m_lo = tl.load(da_lo_ptr + da_base + m_off, mask=mm, other=0.0)
        da_n_hi = tl.load(da_hi_ptr + da_base + n_off, mask=nm, other=0.0)
        da_n_lo = tl.load(da_lo_ptr + da_base + n_off, mask=nm, other=0.0)
        dt_n = tl.load(dt_out_ptr + da_base + n_off, mask=nm, other=0.0)
        dm = tl.zeros((BM, BN), dtype=tl.float32)
        for p0 in range(0, P, BP):
            p = p0 + tl.arange(0, BP)
            pm = p < P
            do_t = tl.load(
                dout_ptr + (b * S + tm[:, None]) * (H * P) + h * P + p[None, :],
                mask=mm[:, None] & pm[None, :],
                other=0.0,
            ).to(tl.float32)
            x_n = tl.load(
                x_ptr + b * sx_b + tn[:, None] * sx_s + h * sx_h + p[None, :],
                mask=nm[:, None] & pm[None, :],
                other=0.0,
            ).to(tl.float32)
            dm = _dot(do_t, tl.trans(x_n), dm, DOT_PREC)
        diff = (da_m_hi[:, None] - da_n_hi[None, :]) + (da_m_lo[:, None] - da_n_lo[None, :])
        scale = tl.where(causal, tl.exp(tl.where(causal, diff, -1e9)) * dt_n[None, :], 0.0)
        dcb_h = dm * scale
        dcb_acc = dcb_acc + dcb_h
        # Subtraction-free d(dA[l]) = sum_{k < l <= m} dL[m, k] in pure fp32 (zero cancellation, zero fp64)
        dl_h = tl.where(strict, dcb_h * cb_tile, 0.0)
        if pid_m == pid_n:
            col_below = tl.cumsum(dl_h, axis=0, reverse=True)
            dda_d = tl.sum(tl.where(n_off[None, :] < m_off[:, None], col_below, 0.0), axis=1)
            tl.store(dda_diag_ptr + da_base + m_off, dda_d, mask=m_off < Q)
        else:
            bhc_base = ((b * H + h) * n_chunks + c) * (N_Q * Q)
            tl.store(off_row_ptr + bhc_base + pid_n * Q + m_off, tl.sum(dl_h, axis=1), mask=m_off < Q)
            tl.store(off_col_ptr + bhc_base + pid_m * Q + n_off, tl.sum(dl_h, axis=0), mask=n_off < Q)

    tl.store(
        dcb_ptr + cb_base + m_off[:, None].to(tl.int64) * Q + n_off[None, :],
        dcb_acc,
        mask=(m_off < Q)[:, None] & (n_off < Q)[None, :],
    )


@triton.jit(do_not_specialize=["S", "n_chunks", "sb_b", "sb_s", "sb_g", "sc_b", "sc_s", "sc_g", "sdc_s", "sseq_b"])
def _bwd_dc_kernel(
    dcb_ptr, b_ptr, c_ptr, dout_ptr, st_in_ptr, da_hi_ptr, seq_ptr, dc_ptr, dda_off_ptr,
    S, n_chunks, sb_b, sb_s, sb_g, sc_b, sc_s, sc_g, sdc_s, sseq_b,
    HAS_SEQ_IDX: tl.constexpr, OFF_PREC: tl.constexpr, INTRA_PREC: tl.constexpr,
    H: tl.constexpr, G: tl.constexpr, R: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BP: tl.constexpr, N_N: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    mn = tl.program_id(2)
    b = bc // n_chunks
    c = bc - b * n_chunks
    pid_m = mn // N_N
    pid_n = mn - pid_m * N_N

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    tm = c * Q + m_off
    mm = (m_off < Q) & (tm < S)
    nm = n_off < N
    cb_base = (bc * G + g) * (Q * Q)

    dc_acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_limit = tl.minimum((pid_m + 1) * BM, Q)
    for k0 in tl.range(0, k_limit, BK):
        k = k0 + tl.arange(0, BK)
        tk = c * Q + k
        km = (k < Q) & (tk < S)
        dcb_mk = tl.load(
            dcb_ptr + cb_base + m_off[:, None].to(tl.int64) * Q + k[None, :],
            mask=mm[:, None] & km[None, :] & (k[None, :] <= m_off[:, None]),
            other=0.0,
        )
        b_k = tl.load(
            b_ptr + b * sb_b + tk[:, None] * sb_s + g * sb_g + n_off[None, :],
            mask=km[:, None] & nm[None, :],
            other=0.0,
        ).to(tl.float32)
        dc_acc = _dot(dcb_mk, b_k, dc_acc, INTRA_PREC)

    if HAS_SEQ_IDX:
        d_m = tl.load(seq_ptr + b * sseq_b + tm, mask=mm, other=-2)
        d_prev = tl.load(seq_ptr + b * sseq_b + tl.maximum(c * Q - 1, 0))
        c_ok = mm & (c > 0) & (d_m == d_prev)
    else:
        c_ok = mm

    for r in range(0, R):
        h = g * R + r
        da_base = (b * H + h) * (n_chunks * Q) + c * Q
        da_m = tl.load(da_hi_ptr + da_base + m_off, mask=mm, other=0.0)
        scale_c = tl.where(c_ok, tl.exp(tl.where(c_ok, da_m, -1e9)), 0.0)
        st_base = (bc * H + h) * (P * N)
        dc_h = tl.zeros((BM, BN), dtype=tl.float32)
        for p0 in range(0, P, BP):
            p = p0 + tl.arange(0, BP)
            pm = p < P
            do_t = tl.load(
                dout_ptr + (b * S + tm[:, None]) * (H * P) + h * P + p[None, :],
                mask=c_ok[:, None] & pm[None, :],
                other=0.0,
            ).to(tl.float32)
            s_t = tl.load(
                st_in_ptr + st_base + p[:, None].to(tl.int64) * N + n_off[None, :],
                mask=pm[:, None] & nm[None, :],
                other=0.0,
            )
            dc_h = _dot(do_t, s_t, dc_h, OFF_PREC)
        dc_h = dc_h * scale_c[:, None]
        dc_acc = dc_acc + dc_h
        # Reload c_m from L1 right before the reduction to keep register pressure minimal (0 spills).
        c_m = tl.load(
            c_ptr + b * sc_b + tm[:, None] * sc_s + g * sc_g + n_off[None, :],
            mask=c_ok[:, None] & nm[None, :],
            other=0.0,
        ).to(tl.float32)
        bhc_base = ((b * H + h) * n_chunks + c) * (N_N * Q)
        tl.store(dda_off_ptr + bhc_base + pid_n * Q + m_off, tl.sum(dc_h * c_m, axis=1), mask=m_off < Q)

    out_base = (b * S + tm[:, None]) * sdc_s + g * N + n_off[None, :]
    tl.store(dc_ptr + out_base, dc_acc.to(dc_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


@triton.jit(do_not_specialize=["S", "n_chunks", "sx_b", "sx_s", "sx_h", "sc_b", "sc_s", "sc_g", "sdb_s", "sseq_b"])
def _bwd_db_kernel(
    dcb_ptr, c_ptr, x_ptr, dcs_ptr, dt_out_ptr, da_hi_ptr, da_lo_ptr, seq_ptr, db_ptr,
    S, n_chunks, sx_b, sx_s, sx_h, sc_b, sc_s, sc_g, sdb_s, sseq_b,
    HAS_SEQ_IDX: tl.constexpr, OFF_PREC: tl.constexpr, INTRA_PREC: tl.constexpr,
    H: tl.constexpr, G: tl.constexpr, R: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BP: tl.constexpr,
):  # fmt: skip
    bc = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    mn = tl.program_id(2)
    b = bc // n_chunks
    c = bc - b * n_chunks
    n_n = tl.cdiv(N, BN)
    pid_m = mn // n_n
    pid_n = mn - pid_m * n_n

    m_off = pid_m * BM + tl.arange(0, BM)
    n_off = pid_n * BN + tl.arange(0, BN)
    tm = c * Q + m_off
    mm = (m_off < Q) & (tm < S)
    nm = n_off < N
    cb_base = (bc * G + g) * (Q * Q)

    db_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(pid_m * BM, Q, BK):
        k = k0 + tl.arange(0, BK)
        tk = c * Q + k
        km = (k < Q) & (tk < S)
        dcb_t = tl.load(
            dcb_ptr + cb_base + k[:, None].to(tl.int64) * Q + m_off[None, :],
            mask=km[:, None] & mm[None, :] & (k[:, None] >= m_off[None, :]),
            other=0.0,
        )
        c_k = tl.load(
            c_ptr + b * sc_b + tk[:, None] * sc_s + g * sc_g + n_off[None, :],
            mask=km[:, None] & nm[None, :],
            other=0.0,
        ).to(tl.float32)
        db_acc = _dot(tl.trans(dcb_t), c_k, db_acc, INTRA_PREC)

    if HAS_SEQ_IDX:
        d_m = tl.load(seq_ptr + b * sseq_b + tm, mask=mm, other=-2)
        d_last = tl.load(seq_ptr + b * sseq_b + tl.minimum(c * Q + (Q - 1), S - 1))
        b_ok = mm & (d_m == d_last)
    else:
        b_ok = mm

    for r in range(0, R):
        h = g * R + r
        da_base = (b * H + h) * (n_chunks * Q) + c * Q
        da_m_hi = tl.load(da_hi_ptr + da_base + m_off, mask=mm, other=0.0)
        da_m_lo = tl.load(da_lo_ptr + da_base + m_off, mask=mm, other=0.0)
        da_last_hi = tl.load(da_hi_ptr + da_base + (Q - 1))
        da_last_lo = tl.load(da_lo_ptr + da_base + (Q - 1))
        dt_m = tl.load(dt_out_ptr + da_base + m_off, mask=mm, other=0.0)
        diff = (da_last_hi - da_m_hi) + (da_last_lo - da_m_lo)
        scale_b = tl.where(b_ok, tl.exp(tl.where(b_ok, diff, -1e9)) * dt_m, 0.0)
        st_base = (bc * H + h) * (P * N)
        for p0 in range(0, P, BP):
            p = p0 + tl.arange(0, BP)
            pm = p < P
            x_t = (
                tl.load(
                    x_ptr + b * sx_b + tm[:, None] * sx_s + h * sx_h + p[None, :],
                    mask=b_ok[:, None] & pm[None, :],
                    other=0.0,
                ).to(tl.float32)
                * scale_b[:, None]
            )
            ds_t = tl.load(
                dcs_ptr + st_base + p[:, None].to(tl.int64) * N + n_off[None, :],
                mask=pm[:, None] & nm[None, :],
                other=0.0,
            )
            db_acc = _dot(x_t, ds_t, db_acc, OFF_PREC)

    out_base = (b * S + tm[:, None]) * sdb_s + g * N + n_off[None, :]
    tl.store(db_ptr + out_base, db_acc.to(db_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


@triton.jit(do_not_specialize=["S", "n_chunks", "sx_b", "sx_s", "sx_h", "sb_b", "sb_s", "sb_g", "sdx_s", "sseq_b"])
def _bwd_dx_ddt_dda_dd_kernel(
    cb_ptr, x_ptr, b_ptr, dout_ptr, dt_out_ptr, da_hi_ptr, da_lo_ptr, dcs_ptr, d_ptr, seq_ptr,
    dx_ptr, ddt_out_ptr, u_st_ptr, dd_part_ptr,
    S, n_chunks, sx_b, sx_s, sx_h, sb_b, sb_s, sb_g, sdx_s, sseq_b,
    HAS_D: tl.constexpr, HAS_SEQ_IDX: tl.constexpr, OFF_PREC: tl.constexpr, INTRA_PREC: tl.constexpr,
    H: tl.constexpr, G: tl.constexpr, R: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr,
    BM: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """One CTA per (b, c, h, m_tile) iterating over all P (BP >= P for release P=64) so ddt/u_st/dD reduce cleanly
    without atomics."""
    bc = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pid_m = tl.program_id(2)
    b = bc // n_chunks
    c = bc - b * n_chunks
    g = h // R

    m_off = pid_m * BM + tl.arange(0, BM)
    tm = c * Q + m_off
    mm = (m_off < Q) & (tm < S)
    da_base = (b * H + h) * (n_chunks * Q) + c * Q
    da_m_hi = tl.load(da_hi_ptr + da_base + m_off, mask=mm, other=0.0)
    da_m_lo = tl.load(da_lo_ptr + da_base + m_off, mask=mm, other=0.0)
    da_last_hi = tl.load(da_hi_ptr + da_base + (Q - 1))
    da_last_lo = tl.load(da_lo_ptr + da_base + (Q - 1))
    dt_m = tl.load(dt_out_ptr + da_base + m_off, mask=mm, other=0.0)
    d_val = tl.load(d_ptr + h).to(tl.float32) if HAS_D else 0.0
    if HAS_SEQ_IDX:
        d_m = tl.load(seq_ptr + b * sseq_b + tm, mask=mm, other=-2)
        d_last = tl.load(seq_ptr + b * sseq_b + tl.minimum(c * Q + (Q - 1), S - 1))
        st_ok = mm & (d_m == d_last)
    else:
        st_ok = mm
    diff_st = (da_last_hi - da_m_hi) + (da_last_lo - da_m_lo)
    sc_st = tl.where(st_ok, tl.exp(tl.where(st_ok, diff_st, -1e9)), 0.0)

    cb_base = (bc * G + g) * (Q * Q)
    st_base = (bc * H + h) * (P * N)
    cb_diag = tl.load(cb_ptr + cb_base + m_off.to(tl.int64) * Q + m_off, mask=mm, other=0.0)
    ddt_acc = tl.zeros((BM,), dtype=tl.float32)
    u_st_acc = tl.zeros((BM,), dtype=tl.float32)
    dd_acc = tl.zeros((BM,), dtype=tl.float32)

    for p0 in range(0, P, BP):
        p_off = p0 + tl.arange(0, BP)
        pm = p_off < P
        # 1. Strict upper diagonal transpose (k > m): sum_{k > m, d_k = d_m} CB[k, m] * exp(da_k - da_m) * dout[k, p]
        dx_diag = tl.zeros((BM, BP), dtype=tl.float32)
        for k0 in tl.range(pid_m * BM, Q, BK):
            k = k0 + tl.arange(0, BK)
            tk = c * Q + k
            km = (k < Q) & (tk < S)
            cb_km = tl.trans(
                tl.load(
                    cb_ptr + cb_base + k[:, None].to(tl.int64) * Q + m_off[None, :],
                    mask=km[:, None] & mm[None, :],
                    other=0.0,
                )
            )
            da_k_hi = tl.load(da_hi_ptr + da_base + k, mask=km, other=0.0)
            da_k_lo = tl.load(da_lo_ptr + da_base + k, mask=km, other=0.0)
            causal = mm[:, None] & km[None, :] & (k[None, :] > m_off[:, None])
            if HAS_SEQ_IDX:
                d_k = tl.load(seq_ptr + b * sseq_b + tk, mask=km, other=-3)
                causal = causal & (d_k[None, :] == d_m[:, None])
            diff = (da_k_hi[None, :] - da_m_hi[:, None]) + (da_k_lo[None, :] - da_m_lo[:, None])
            lt = tl.where(causal, cb_km * tl.exp(tl.where(causal, diff, -1e9)), 0.0)
            do_k = tl.load(
                dout_ptr + (b * S + tk[:, None]) * (H * P) + h * P + p_off[None, :],
                mask=km[:, None] & pm[None, :],
                other=0.0,
            ).to(tl.float32)
            dx_diag = _dot(lt, do_k, dx_diag, INTRA_PREC)

        # 2. Chunk-state transpose: sc_st * B[m, n] @ dcs[p, n]^T
        dx_st = tl.zeros((BM, BP), dtype=tl.float32)
        for n0 in range(0, N, BN):
            n = n0 + tl.arange(0, BN)
            nm = n < N
            b_t = tl.load(
                b_ptr + b * sb_b + tm[:, None] * sb_s + g * sb_g + n[None, :],
                mask=st_ok[:, None] & nm[None, :],
                other=0.0,
            ).to(tl.float32)
            dcs_p = tl.load(
                dcs_ptr + st_base + p_off[:, None].to(tl.int64) * N + n[None, :],
                mask=pm[:, None] & nm[None, :],
                other=0.0,
            )
            dx_st = _dot(b_t, tl.trans(dcs_p), dx_st, OFF_PREC)
        dx_st = dx_st * sc_st[:, None]

        x_m = tl.load(
            x_ptr + b * sx_b + tm[:, None] * sx_s + h * sx_h + p_off[None, :],
            mask=mm[:, None] & pm[None, :],
            other=0.0,
        ).to(tl.float32)
        do_m = tl.load(
            dout_ptr + (b * S + tm[:, None]) * (H * P) + h * P + p_off[None, :],
            mask=mm[:, None] & pm[None, :],
            other=0.0,
        ).to(tl.float32)

        dx_raw = dx_diag + cb_diag[:, None] * do_m + dx_st
        dx_tot = dt_m[:, None] * dx_raw + (d_val * do_m if HAS_D else 0.0)
        tl.store(
            dx_ptr + (b * S + tm[:, None]) * sdx_s + h * P + p_off[None, :],
            dx_tot.to(dx_ptr.dtype.element_ty),
            mask=mm[:, None] & pm[None, :],
        )

        ddt_acc = ddt_acc + tl.sum(x_m * dx_raw, axis=1)
        u_st_acc = u_st_acc + dt_m * tl.sum(x_m * dx_st, axis=1)
        if HAS_D:
            dd_acc = dd_acc + tl.sum(do_m * x_m, axis=1)

    in_q = m_off < Q
    tl.store(ddt_out_ptr + da_base + m_off, ddt_acc, mask=in_q)
    tl.store(u_st_ptr + da_base + m_off, tl.where(mm, u_st_acc, 0.0), mask=in_q)
    if HAS_D:
        tl.store(dd_part_ptr + da_base + m_off, tl.where(mm, dd_acc, 0.0), mask=in_q)


@triton.jit(do_not_specialize=["M", "sx_m", "sg_m", "eps"])
def _grouped_gated_rmsnorm_fwd_kernel(
    x_ptr, g_ptr, w_ptr, y_ptr, rstd_ptr, M, sx_m, sg_m, eps,
    HAS_GATE: tl.constexpr, N_GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0).to(tl.int64)
    row = pid // N_GROUPS
    grp = pid - row * N_GROUPS
    cols = tl.arange(0, BLOCK)
    m = cols < GROUP_SIZE
    w_off = grp * GROUP_SIZE + cols
    x_raw = tl.load(x_ptr + row * sx_m + w_off, mask=m, other=0.0)
    z = x_raw.to(tl.float32)
    if HAS_GATE:
        gf = tl.load(g_ptr + row * sg_m + w_off, mask=m, other=0.0).to(tl.float32)
        z = z * (gf * tl.sigmoid(gf))
    rstd = tl.rsqrt(tl.sum(z * z, axis=0) / GROUP_SIZE + eps)
    tl.store(rstd_ptr + pid, rstd)
    w = tl.load(w_ptr + w_off, mask=m, other=0.0)
    # Match upstream: self.weight * hidden_states.to(input_dtype)
    y_norm = (z * rstd).to(x_raw.dtype)
    y_out = w.to(tl.float32) * y_norm.to(tl.float32)
    y_off = row * (N_GROUPS * GROUP_SIZE) + w_off
    tl.store(y_ptr + y_off, y_out.to(y_ptr.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=["M", "sx_m", "sg_m", "sdy_m", "sdg_m"])
def _grouped_gated_rmsnorm_bwd_kernel(
    x_ptr, g_ptr, w_ptr, rstd_ptr, dy_ptr, dx_ptr, dg_ptr, dw_ptr, M, sx_m, sg_m, sdy_m, sdg_m,
    HAS_GATE: tl.constexpr, COMPUTE_DW: tl.constexpr,
    N_GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid_g = tl.program_id(0).to(tl.int64)
    grp = pid_g % N_GROUPS
    pid_r = pid_g // N_GROUPS
    n_rb = tl.num_programs(0) // N_GROUPS
    cols = tl.arange(0, BLOCK)
    m = cols < GROUP_SIZE
    w_off = grp * GROUP_SIZE + cols
    w = tl.load(w_ptr + w_off, mask=m, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in tl.range(pid_r, M, n_rb):
        row64 = tl.cast(row, tl.int64)
        out_off = row64 * (N_GROUPS * GROUP_SIZE) + w_off
        x_raw = tl.load(x_ptr + row64 * sx_m + w_off, mask=m, other=0.0)
        xf = x_raw.to(tl.float32)
        dy = tl.load(dy_ptr + row64 * sdy_m + w_off, mask=m, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row64 * N_GROUPS + grp)
        if HAS_GATE:
            g_raw = tl.load(g_ptr + row64 * sg_m + w_off, mask=m, other=0.0)
            gf = g_raw.to(tl.float32)
            sg = tl.sigmoid(gf)
            silu_g = gf * sg
            z = xf * silu_g
        else:
            g_raw = x_raw
            silu_g = 1.0
            sg = 0.0
            gf = 0.0
            z = xf
        y_hat = z * rstd
        if COMPUTE_DW:
            dw_acc = dw_acc + dy * y_hat
        dy_w = dy * w
        dot = tl.sum(dy_w * z, axis=0) / GROUP_SIZE
        dz = rstd * (dy_w - z * (rstd * rstd * dot))
        if HAS_GATE:
            tl.store(dx_ptr + out_off, (dz * silu_g).to(x_raw.dtype), mask=m)
            dsilu = sg * (1.0 + gf * (1.0 - sg))
            tl.store(dg_ptr + row64 * sdg_m + w_off, (dz * xf * dsilu).to(g_raw.dtype), mask=m)
        else:
            tl.store(dx_ptr + out_off, dz.to(x_raw.dtype), mask=m)
    if COMPUTE_DW:
        tl.store(dw_ptr + pid_r * (N_GROUPS * GROUP_SIZE) + w_off, dw_acc, mask=m)


_LAUNCH_CFGS: dict[object, dict[str, int]] = {
    _chunk_cumsum_fwd_kernel: {"num_warps": 4, "num_stages": 3},
    _chunk_cumsum_bwd_kernel: {"num_warps": 4, "num_stages": 3},
    _chunk_state_fwd_kernel: {"num_warps": 4, "num_stages": 2},
    _state_passing_fwd_kernel: {"num_warps": 4, "num_stages": 3},
    _state_passing_bwd_kernel: {"num_warps": 4, "num_stages": 3},
    _bmm_cb_fwd_kernel: {"num_warps": 4, "num_stages": 3},
    # Split-dot bf16/tf32 scan uses (4, 2, maxnreg=255): SM90 pendings=0, SM90/SM103 0 spills; fp16 TF32 uses (8, 1).
    _chunk_scan_fwd_kernel: {"num_warps": 4, "num_stages": 2, "maxnreg": 255},
    _chunk_scan_bwd_dstates_kernel: {"num_warps": 4, "num_stages": 1},
    _bwd_dcb_kernel: {"num_warps": 4, "num_stages": 2},
    _bwd_dc_kernel: {"num_warps": 4, "num_stages": 3},
    _bwd_db_kernel: {"num_warps": 8, "num_stages": 2},
    _bwd_dx_ddt_dda_dd_kernel: {"num_warps": 8, "num_stages": 1},
    _grouped_gated_rmsnorm_fwd_kernel: {"num_warps": 4, "num_stages": 3},
    _grouped_gated_rmsnorm_bwd_kernel: {"num_warps": 4, "num_stages": 3},
}
_ALL_TRITON_KERNELS = tuple(_LAUNCH_CFGS)
# CUDA 13.1/13.2 ptxas spills these on SM10x (bwd_db fp32 too under --regAllocOptLevel=2 unless capped at 128);
# the caps cost H200 time, so they are SM10x only.
_SM10X_MAXNREG: dict[object, int] = {
    _chunk_scan_bwd_dstates_kernel: 255,
    _bwd_dcb_kernel: 255,
    _bwd_db_kernel: 128,
}
# On SM12x (101 KiB SMEM), _chunk_scan_fwd_kernel spills 64 B at (4, 2); (8, 1, maxnreg=255) compiles with 0 spills
# and 24 KiB SMEM without touching SM90/SM10x.
_SM12X_OVERRIDES: dict[object, dict[str, int]] = {
    _chunk_scan_fwd_kernel: {"num_warps": 8, "num_stages": 1, "maxnreg": 255},
}


def _resolve_launch_cfg(
    kernel: object,
    device: torch.device | None = None,
    *,
    base_cfg: dict[str, int] | None = None,
    capability: tuple[int, int] | None = None,
) -> dict[str, int]:
    cfg = _LAUNCH_CFGS[kernel] if base_cfg is None else base_cfg
    if capability is None:
        if device is None or device.type != "cuda":
            return cfg
        capability = torch.cuda.get_device_capability(device)
    if capability[0] == 12 and base_cfg is None and kernel in _SM12X_OVERRIDES:
        return _SM12X_OVERRIDES[kernel]
    maxnreg = _SM10X_MAXNREG.get(kernel)
    if capability[0] == 10 and maxnreg is not None and "maxnreg" not in cfg:
        return {**cfg, "maxnreg": maxnreg}
    return cfg


def _mamba2_chunk_scan_fwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_in: torch.Tensor,
    C_in: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    chunk_size: int,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    return_final_states: bool,
):
    B, S, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    R = H // G
    Q = chunk_size
    n_chunks = triton.cdiv(S, Q)
    dev = x.device
    cb_prec, state_prec, off_prec, intra_prec = _dot_prec(x.dtype)

    x_c = x if x.stride(-1) == 1 else x.contiguous()
    dt_c = dt if dt.stride(-1) == 1 else dt.contiguous()
    b_c = B_in if B_in.stride(-1) == 1 else B_in.contiguous()
    c_c = C_in if C_in.stride(-1) == 1 else C_in.contiguous()
    a_c = A.contiguous()
    d_c = D.contiguous() if D is not None else a_c
    bias_c = dt_bias.contiguous() if dt_bias is not None else a_c
    init_c = initial_states.contiguous() if initial_states is not None else a_c
    has_seq = seq_idx is not None
    seq_c = _canonicalize_seq_idx(seq_idx) if has_seq else a_c
    sseq_b = seq_c.stride(0) if has_seq else 0

    dt_out = torch.empty((B, H, n_chunks, Q), device=dev, dtype=torch.float32)
    da_hi = torch.empty((B, H, n_chunks, Q), device=dev, dtype=torch.float32)
    da_lo = torch.empty((B, H, n_chunks, Q), device=dev, dtype=torch.float32)
    bq = max(16, triton.next_power_of_2(Q))
    _chunk_cumsum_fwd_kernel[(B * n_chunks, H)](
        dt_c, a_c, bias_c, dt_out, da_hi, da_lo,
        S, n_chunks, dt_c.stride(0), dt_c.stride(1), float(dt_min), float(dt_max),
        HAS_BIAS=dt_bias is not None, DT_SOFTPLUS=dt_softplus, H=H, Q=Q, BQ=bq,
        **_resolve_launch_cfg(_chunk_cumsum_fwd_kernel, dev),
    )  # fmt: skip

    chunk_states = torch.empty((B, n_chunks, H, P, N), device=dev, dtype=torch.float32)
    cap = 64 if state_prec != 0 else 32
    bp, bn, bk = _tile(P, cap), _tile(N, cap), _tile(Q, cap)
    _chunk_state_fwd_kernel[(B * n_chunks, H, triton.cdiv(P, bp) * triton.cdiv(N, bn))](
        x_c, b_c, dt_out, da_hi, da_lo, seq_c, chunk_states,
        S, n_chunks, x_c.stride(0), x_c.stride(1), x_c.stride(2),
        b_c.stride(0), b_c.stride(1), b_c.stride(2), sseq_b,
        HAS_SEQ_IDX=has_seq, DOT_PREC=state_prec,
        H=H, R=R, P=P, N=N, Q=Q, BP=bp, BN=bn, BK=bk,
        **_resolve_launch_cfg(
            _chunk_state_fwd_kernel, dev, base_cfg=None if state_prec != 0 else {"num_warps": 8, "num_stages": 3}
        ),
    )  # fmt: skip

    states_in = torch.empty_like(chunk_states)
    fin = torch.empty((B, H, P, N), device=dev, dtype=torch.float32) if return_final_states else a_c
    bpn = 256 if P * N >= 256 else max(16, triton.next_power_of_2(P * N))
    _state_passing_fwd_kernel[(B * H, triton.cdiv(P * N, bpn))](
        chunk_states, da_hi, init_c, seq_c, states_in, fin,
        S, n_chunks, sseq_b,
        HAS_INIT=initial_states is not None, HAS_FINAL=return_final_states, HAS_SEQ_IDX=has_seq,
        H=H, PN=P * N, Q=Q, BPN=bpn, **_resolve_launch_cfg(_state_passing_fwd_kernel, dev),
    )  # fmt: skip

    cb = torch.empty((B, n_chunks, G, Q, Q), device=dev, dtype=torch.float32)
    bm_cb = _tile(Q, cap)
    n_q = triton.cdiv(Q, bm_cb)
    n_tri = n_q * (n_q + 1) // 2
    _bmm_cb_fwd_kernel[(B * n_chunks, G, n_tri)](
        c_c, b_c, cb,
        S, n_chunks, c_c.stride(0), c_c.stride(1), c_c.stride(2),
        b_c.stride(0), b_c.stride(1), b_c.stride(2),
        DOT_PREC=cb_prec,
        G=G, N=N, Q=Q, BM=bm_cb, BN=bm_cb, BK=bn, **_resolve_launch_cfg(_bmm_cb_fwd_kernel, dev),
    )  # fmt: skip

    out = torch.empty((B, S, H, P), device=dev, dtype=torch.float32)
    bm = _tile(Q, cap)
    if off_prec == 1:
        scan_cfg = None
    elif off_prec == 3:
        scan_cfg = {"num_warps": 8, "num_stages": 1, "maxnreg": 255}
    else:
        scan_cfg = {"num_warps": 8, "num_stages": 2}
    _chunk_scan_fwd_kernel[(B * n_chunks, H, triton.cdiv(Q, bm) * triton.cdiv(P, bp))](
        cb, x_c, dt_out, da_hi, da_lo, c_c, states_in, d_c, seq_c, out,
        S, n_chunks, x_c.stride(0), x_c.stride(1), x_c.stride(2),
        c_c.stride(0), c_c.stride(1), c_c.stride(2), sseq_b,
        HAS_D=D is not None, HAS_SEQ_IDX=has_seq, OFF_PREC=off_prec, INTRA_PREC=intra_prec,
        H=H, G=G, R=R, P=P, N=N, Q=Q, BM=bm, BP=bp, BK=bk, BN=bn,
        **_resolve_launch_cfg(_chunk_scan_fwd_kernel, dev, base_cfg=scan_cfg),
    )  # fmt: skip

    saved = (
        x_c,
        dt_c,
        a_c,
        b_c,
        c_c,
        D if D is not None else None,
        dt_bias if dt_bias is not None else None,
        seq_c if has_seq else None,
        dt_out,
        da_hi,
        da_lo,
        states_in,
    )
    meta = (
        B,
        S,
        H,
        G,
        P,
        N,
        Q,
        n_chunks,
        dt_softplus,
        float(dt_min),
        float(dt_max),
        initial_states is not None,
        return_final_states,
        cb_prec,
        state_prec,
        off_prec,
        intra_prec,
        x.dtype,
        dt.dtype,
        B_in.dtype,
        C_in.dtype,
        initial_states.dtype if initial_states is not None else torch.float32,
    )
    return out, fin if return_final_states else None, saved, meta


def _mamba2_chunk_scan_bwd(
    dout: torch.Tensor,
    dfin: torch.Tensor | None,
    saved: tuple,
    meta: tuple,
    *,
    needs_dx: bool,
    needs_ddt: bool,
    needs_dA: bool,
    needs_dB: bool,
    needs_dC: bool,
    needs_dD: bool,
    needs_ddt_bias: bool,
    needs_dinit: bool,
    dx_out: torch.Tensor | None = None,
    db_out: torch.Tensor | None = None,
    dc_out: torch.Tensor | None = None,
    ddt_out_buf: torch.Tensor | None = None,
):
    x_c, dt_c, a_c, b_c, c_c, D, dt_bias, seq_c, dt_out, da_hi, da_lo, states_in = saved
    (
        B,
        S,
        H,
        G,
        P,
        N,
        Q,
        n_chunks,
        dt_softplus,
        dt_min,
        dt_max,
        has_init,
        _ret_fin,
        cb_prec,
        state_prec,
        off_prec,
        intra_prec,
        x_dt,
        dt_dt,
        b_dt,
        c_dt,
        init_dt,
    ) = meta
    R = H // G
    dev = x_c.device
    dout = dout.contiguous()
    dfin = dfin.contiguous() if dfin is not None else None
    has_seq = seq_c is not None
    seq_arg = seq_c if has_seq else a_c
    sseq_b = seq_c.stride(0) if has_seq else 0

    cap = 64 if state_prec != 0 else 32
    bp, bn, bk, bm = _tile(P, cap), _tile(N, cap), _tile(Q, cap), _tile(Q, cap)
    n_q = triton.cdiv(Q, bm)
    n_tri = n_q * (n_q + 1) // 2
    # Recompute CB (tiny, 32 MiB at 8k) so forward does not save it across layers
    cb = torch.empty((B, n_chunks, G, Q, Q), device=dev, dtype=torch.float32)
    _bmm_cb_fwd_kernel[(B * n_chunks, G, n_tri)](
        c_c, b_c, cb,
        S, n_chunks, c_c.stride(0), c_c.stride(1), c_c.stride(2),
        b_c.stride(0), b_c.stride(1), b_c.stride(2),
        DOT_PREC=cb_prec,
        G=G, N=N, Q=Q, BM=bm, BN=bm, BK=bn, **_resolve_launch_cfg(_bmm_cb_fwd_kernel, dev),
    )  # fmt: skip

    # 1. Local dstates_in from off-diagonal output (TF32/IEEE state adjoint matching _chunk_state_fwd)
    dsloc = torch.empty((B, n_chunks, H, P, N), device=dev, dtype=torch.float32)
    _chunk_scan_bwd_dstates_kernel[(B * n_chunks, H, triton.cdiv(P, bp) * triton.cdiv(N, bn))](
        dout, c_c, da_hi, seq_arg, dsloc,
        S, n_chunks, c_c.stride(0), c_c.stride(1), c_c.stride(2), sseq_b,
        HAS_SEQ_IDX=has_seq, DOT_PREC=state_prec,
        H=H, R=R, P=P, N=N, Q=Q, BP=bp, BN=bn, BK=bk,
        **_resolve_launch_cfg(
            _chunk_scan_bwd_dstates_kernel,
            dev,
            base_cfg=None if state_prec != 0 else {"num_warps": 8, "num_stages": 3},
        ),
    )  # fmt: skip

    # 2. Reverse state passing -> dchunk_states, dinitial_states, ddA_cs[Q-1]
    dcs = torch.empty_like(dsloc)
    dinit = torch.empty((B, H, P, N), device=dev, dtype=torch.float32) if has_init else a_c
    bpn = 256 if P * N >= 256 else max(16, triton.next_power_of_2(P * N))
    n_pn = triton.cdiv(P * N, bpn)
    dda_part = torch.empty((B, H, n_chunks, n_pn), device=dev, dtype=torch.float32)
    _state_passing_bwd_kernel[(B * H, n_pn)](
        states_in, dsloc, da_hi, dfin if dfin is not None else a_c, seq_arg, dcs, dinit, dda_part,
        S, n_chunks, sseq_b,
        HAS_INIT=has_init, HAS_DFIN=dfin is not None, HAS_SEQ_IDX=has_seq,
        H=H, PN=P * N, Q=Q, BPN=bpn, N_PN=n_pn, **_resolve_launch_cfg(_state_passing_bwd_kernel, dev),
    )  # fmt: skip

    # 3. dCB (32x32 lower-tri tiles in TF32/IEEE: 0 spills, 4x smaller diag cumsum) + dC (64x64 bf16 or 64x32), dB
    dcb = torch.empty_like(cb)
    bm_dcb = min(32, bm)
    n_q_dcb = triton.cdiv(Q, bm_dcb)
    n_tri_dcb = n_q_dcb * (n_q_dcb + 1) // 2
    dda_intra = torch.empty((B, H, n_chunks, Q), device=dev, dtype=torch.float32)
    # Strict lower-triangle masked in _chunk_cumsum_bwd_kernel so off_row/off_col need no zeros memset.
    off_row = torch.empty((B, H, n_chunks, n_q_dcb, Q), device=dev, dtype=torch.float32) if n_q_dcb > 1 else a_c
    off_col = torch.empty((B, H, n_chunks, n_q_dcb, Q), device=dev, dtype=torch.float32) if n_q_dcb > 1 else a_c
    _bwd_dcb_kernel[(B * n_chunks, G, n_tri_dcb)](
        dout, x_c, cb, dt_out, da_hi, da_lo, seq_arg, dcb, dda_intra, off_row, off_col,
        S, n_chunks, x_c.stride(0), x_c.stride(1), x_c.stride(2), sseq_b,
        HAS_SEQ_IDX=has_seq, DOT_PREC=state_prec,
        H=H, G=G, R=R, P=P, Q=Q, BM=bm_dcb, BN=bm_dcb, BP=bp, N_Q=n_q_dcb,
        **_resolve_launch_cfg(
            _bwd_dcb_kernel, dev, base_cfg=None if state_prec != 0 else {"num_warps": 8, "num_stages": 2}
        ),
    )  # fmt: skip

    bn_dc = bn if state_prec != 0 else min(32, bn)
    n_n_dc = triton.cdiv(N, bn_dc)
    dc = torch.empty((B, S, G, N), device=dev, dtype=c_dt) if dc_out is None else dc_out
    dda_off = torch.empty((B, H, n_chunks, n_n_dc, Q), device=dev, dtype=torch.float32)
    _bwd_dc_kernel[(B * n_chunks, G, n_q * n_n_dc)](
        dcb, b_c, c_c, dout, states_in, da_hi, seq_arg, dc, dda_off,
        S, n_chunks, b_c.stride(0), b_c.stride(1), b_c.stride(2),
        c_c.stride(0), c_c.stride(1), c_c.stride(2), dc.stride(1), sseq_b,
        HAS_SEQ_IDX=has_seq, OFF_PREC=state_prec, INTRA_PREC=state_prec,
        H=H, G=G, R=R, P=P, N=N, Q=Q, BM=bm, BN=bn_dc, BK=bk, BP=bp, N_N=n_n_dc,
        **_resolve_launch_cfg(
            _bwd_dc_kernel, dev, base_cfg=None if state_prec != 0 else {"num_warps": 8, "num_stages": 2}
        ),
    )  # fmt: skip
    n_n = triton.cdiv(N, bn)

    db = torch.empty((B, S, G, N), device=dev, dtype=b_dt) if db_out is None else db_out
    if off_prec == 1:
        db_cfg = None
    elif off_prec == 3:
        db_cfg = {"num_warps": 8, "num_stages": 1}
    else:
        db_cfg = {"num_warps": 8, "num_stages": 2}
    _bwd_db_kernel[(B * n_chunks, G, n_q * n_n)](
        dcb, c_c, x_c, dcs, dt_out, da_hi, da_lo, seq_arg, db,
        S, n_chunks, x_c.stride(0), x_c.stride(1), x_c.stride(2),
        c_c.stride(0), c_c.stride(1), c_c.stride(2), db.stride(1), sseq_b,
        HAS_SEQ_IDX=has_seq, OFF_PREC=off_prec, INTRA_PREC=intra_prec,
        H=H, G=G, R=R, P=P, N=N, Q=Q, BM=bm, BN=bn, BK=bk, BP=bp,
        **_resolve_launch_cfg(_bwd_db_kernel, dev, base_cfg=db_cfg),
    )  # fmt: skip

    # 4. dx, ddt_out, u_st, dD (atomic-free deterministic reductions; dx written directly in x_dt / output slot)
    dx = torch.empty((B, S, H, P), device=dev, dtype=x_dt) if dx_out is None else dx_out
    ddt_out = torch.empty((B, H, n_chunks, Q), device=dev, dtype=torch.float32)
    u_st = torch.empty((B, H, n_chunks, Q), device=dev, dtype=torch.float32)
    dd_part = torch.empty((B, H, n_chunks, Q), device=dev, dtype=torch.float32) if D is not None else a_c
    d_arg = D.contiguous() if D is not None else a_c
    _bwd_dx_ddt_dda_dd_kernel[(B * n_chunks, H, n_q)](
        cb, x_c, b_c, dout, dt_out, da_hi, da_lo, dcs, d_arg, seq_arg,
        dx, ddt_out, u_st, dd_part,
        S, n_chunks, x_c.stride(0), x_c.stride(1), x_c.stride(2),
        b_c.stride(0), b_c.stride(1), b_c.stride(2), dx.stride(1), sseq_b,
        HAS_D=D is not None, HAS_SEQ_IDX=has_seq, OFF_PREC=state_prec, INTRA_PREC=state_prec,
        H=H, G=G, R=R, P=P, N=N, Q=Q, BM=bm, BP=bp, BK=bk, BN=bn,
        **_resolve_launch_cfg(
            _bwd_dx_ddt_dda_dd_kernel, dev, base_cfg=None if state_prec != 0 else {"num_warps": 8, "num_stages": 2}
        ),
    )  # fmt: skip

    # 5. Subtraction-free d(dA) assembly (folded intra/off/part/D reductions) + softplus/clamp chain rule
    ddt_raw = torch.empty((B, S, H), device=dev, dtype=dt_dt) if ddt_out_buf is None else ddt_out_buf
    param_part = torch.empty((3, B * n_chunks, H), device=dev, dtype=torch.float32)
    bias_arg = dt_bias.contiguous() if dt_bias is not None else a_c
    bq = max(16, triton.next_power_of_2(Q))
    bpn_part = max(1, triton.next_power_of_2(n_pn))
    _chunk_cumsum_bwd_kernel[(B * n_chunks, H)](
        dt_c, a_c, bias_arg, dt_out, ddt_out, dda_intra, off_row, off_col,
        u_st, dda_off, dda_part, dd_part, ddt_raw, param_part,
        S, n_chunks, dt_c.stride(0), dt_c.stride(1), ddt_raw.stride(1), float(dt_min), float(dt_max),
        HAS_BIAS=dt_bias is not None, HAS_D=D is not None, DT_SOFTPLUS=dt_softplus,
        H=H, Q=Q, BQ=bq, N_Q=n_q_dcb, BM_DCB=bm_dcb, N_N=n_n_dc, N_PN=n_pn, BPN_PART=bpn_part,
        **_resolve_launch_cfg(_chunk_cumsum_bwd_kernel, dev),
    )  # fmt: skip

    param_sums = param_part.sum(dim=1)
    dA = param_sums[0].to(a_c.dtype) if needs_dA else None
    ddt_bias = param_sums[1].to(dt_bias.dtype) if (dt_bias is not None and needs_ddt_bias) else None
    dD = param_sums[2].to(D.dtype) if (D is not None and needs_dD) else None
    dinit_out = dinit.to(init_dt) if (has_init and needs_dinit) else None
    return (
        dx if needs_dx else None,
        ddt_raw if needs_ddt else None,
        dA,
        db if needs_dB else None,
        dc if needs_dC else None,
        dD,
        ddt_bias,
        dinit_out,
    )


class _FusedMamba2ChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_in: torch.Tensor,
        C_in: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_min: float,
        dt_max: float,
        return_final_states: bool,
    ):
        out, fin, saved, meta = _mamba2_chunk_scan_fwd(
            x, dt, A, B_in, C_in, D, dt_bias, initial_states, seq_idx,
            chunk_size, dt_softplus, dt_min, dt_max, return_final_states,
        )  # fmt: skip
        ctx.save_for_backward(*saved)
        ctx.meta = meta
        return (out, fin) if return_final_states else out

    @staticmethod
    def backward(ctx, *grad_outputs):
        ret_fin = ctx.meta[12]
        dfin = grad_outputs[1] if (ret_fin and grad_outputs[1] is not None) else None
        dx, ddt_raw, dA, db, dc, dD, ddt_bias, dinit_out = _mamba2_chunk_scan_bwd(
            grad_outputs[0],
            dfin,
            ctx.saved_tensors,
            ctx.meta,
            needs_dx=ctx.needs_input_grad[0],
            needs_ddt=ctx.needs_input_grad[1],
            needs_dA=ctx.needs_input_grad[2],
            needs_dB=ctx.needs_input_grad[3],
            needs_dC=ctx.needs_input_grad[4],
            needs_dD=ctx.needs_input_grad[5],
            needs_ddt_bias=ctx.needs_input_grad[6],
            needs_dinit=ctx.needs_input_grad[7],
        )
        return (
            dx,
            ddt_raw,
            dA,
            db,
            dc,
            dD,
            ddt_bias,
            dinit_out,
            None, None, None, None, None, None,
        )  # fmt: skip


def _as_2d_rows(t: torch.Tensor, M: int, D: int) -> torch.Tensor:
    if t.stride(-1) == 1:
        try:
            return t.view(M, D)
        except RuntimeError:
            pass
    return t.reshape(M, D).contiguous()


def _grouped_gated_rmsnorm_fwd(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    out_dtype: torch.dtype | None = None,
):
    shape = x.shape
    D = shape[-1]
    M = x.numel() // D
    n_groups = D // group_size
    x2 = _as_2d_rows(x, M, D)
    g2 = _as_2d_rows(gate, M, D) if gate is not None else x2
    w_c = weight.contiguous()
    y_dtype = torch.promote_types(x.dtype, weight.dtype) if out_dtype is None else out_dtype
    y = torch.empty((M, D), device=x.device, dtype=y_dtype)
    rstd = torch.empty((M, n_groups), device=x.device, dtype=torch.float32)
    block = max(16, triton.next_power_of_2(group_size))
    if M > 0:
        _grouped_gated_rmsnorm_fwd_kernel[(M * n_groups,)](
            x2, g2, w_c, y, rstd, M, x2.stride(0), g2.stride(0), float(eps),
            HAS_GATE=gate is not None, N_GROUPS=n_groups, GROUP_SIZE=group_size, BLOCK=block,
            **_resolve_launch_cfg(
                _grouped_gated_rmsnorm_fwd_kernel,
                x.device,
                base_cfg=None if block <= 1024 else {"num_warps": 8, "num_stages": 3},
            ),
        )  # fmt: skip
    saved = (x2, g2 if gate is not None else None, w_c, rstd)
    meta = (shape, D, M, n_groups, group_size, block, x.dtype, gate.dtype if gate is not None else x.dtype)
    return y.view(shape), saved, meta


def _grouped_gated_rmsnorm_bwd(
    grad_out: torch.Tensor,
    saved: tuple,
    meta: tuple,
    *,
    compute_dw: bool,
    dg_out: torch.Tensor | None = None,
):
    x2, g2, w_c, rstd = saved
    shape, D, M, n_groups, group_size, block, x_dt, g_dt = meta
    dy = _as_2d_rows(grad_out, M, D)
    dx = torch.empty((M, D), device=x2.device, dtype=x_dt)
    if g2 is not None:
        dg = torch.empty((M, D), device=x2.device, dtype=g_dt) if dg_out is None else _as_2d_rows(dg_out, M, D)
    else:
        dg = dx
    n_rb = min(M, max(1, 1024 // n_groups)) if compute_dw else min(M, 4096)
    dw_buf = torch.empty((n_rb, D), device=x2.device, dtype=torch.float32) if compute_dw else dx
    if M > 0:
        g_arg = g2 if g2 is not None else x2
        _grouped_gated_rmsnorm_bwd_kernel[(n_rb * n_groups,)](
            x2, g_arg, w_c, rstd, dy, dx, dg, dw_buf, M, x2.stride(0), g_arg.stride(0), dy.stride(0), dg.stride(0),
            HAS_GATE=g2 is not None, COMPUTE_DW=compute_dw,
            N_GROUPS=n_groups, GROUP_SIZE=group_size, BLOCK=block,
            **_resolve_launch_cfg(
                _grouped_gated_rmsnorm_bwd_kernel,
                x2.device,
                base_cfg=None if block <= 1024 else {"num_warps": 8, "num_stages": 3},
            ),
        )  # fmt: skip
    dw = dw_buf.sum(dim=0).to(w_c.dtype) if (compute_dw and M > 0) else (torch.zeros_like(w_c) if compute_dw else None)
    return dx.view(shape), (dg.view(shape) if g2 is not None else None), dw


class _FusedGroupedGatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
        out_dtype: torch.dtype | None = None,
    ):
        y, saved, meta = _grouped_gated_rmsnorm_fwd(x, gate, weight, group_size, eps, out_dtype=out_dtype)
        ctx.save_for_backward(*saved)
        ctx.meta = meta
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dx, dg, dw = _grouped_gated_rmsnorm_bwd(
            grad_out, ctx.saved_tensors, ctx.meta, compute_dw=ctx.needs_input_grad[2]
        )
        return dx, dg, dw, None, None, None


class _FusedCausalConv1dMamba2Path(torch.autograd.Function):
    """Fused ``split(projected_states) -> causal_conv1d -> mamba2_ssd -> grouped_gated_rmsnorm(out_dtype=dtype)``.

    Backward writes ``d_gate``, ``d_xbc_pre`` (via ``causal_conv1d_bwd_function(..., dx=slot)``), and ``d_dt`` directly
    into one pre-allocated ``d_projected_states`` buffer, and writes ``dx``/``dB``/``dC`` directly in ``dtype`` into one
    ``d_xbc_post`` buffer, eliminating both ``SplitWithSizesBackward0`` ``aten::cat`` copies and the ``fp32 <-> bf16``
    norm/output casts while keeping ``in_proj`` and ``out_proj`` outside (preserving PEFT LoRA adapters).
    """

    @staticmethod
    def forward(
        ctx,
        projected_states: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        A: torch.Tensor,
        D: torch.Tensor | None,
        norm_weight: torch.Tensor,
        seq_idx: torch.Tensor | None,
        intermediate_size: int,
        conv_dim: int,
        num_heads: int,
        head_dim: int,
        n_groups: int,
        state_size: int,
        chunk_size: int,
        dt_min: float,
        dt_max: float,
        norm_group_size: int,
        norm_eps: float,
        conv_fwd_fn,
        conv_bwd_fn,
    ):
        B, S, _ = projected_states.shape
        dtype = projected_states.dtype
        proj_c = projected_states if projected_states.is_contiguous() else projected_states.contiguous()
        gate = proj_c[:, :, :intermediate_size]
        xbc_in_t = proj_c[:, :, intermediate_size : intermediate_size + conv_dim].transpose(1, 2)
        dt = proj_c[:, :, intermediate_size + conv_dim :]

        w_conv = (
            conv_weight
            if (conv_weight.dtype == dtype and conv_weight.is_contiguous())
            else conv_weight.to(dtype).contiguous()
        )
        b_conv = (
            None
            if conv_bias is None
            else (
                conv_bias
                if (conv_bias.dtype == dtype and conv_bias.is_contiguous())
                else conv_bias.to(dtype).contiguous()
            )
        )
        seq_i32 = (
            None
            if seq_idx is None
            else (
                seq_idx
                if (seq_idx.dtype == torch.int32 and seq_idx.is_contiguous())
                else seq_idx.to(torch.int32).contiguous()
            )
        )
        xbc_post_t = conv_fwd_fn(xbc_in_t, w_conv, b_conv, seq_i32, None, None, True)
        xbc_post = xbc_post_t.transpose(1, 2)
        gn = n_groups * state_size
        x_in = xbc_post[:, :, :intermediate_size].view(B, S, num_heads, head_dim)
        b_in = xbc_post[:, :, intermediate_size : intermediate_size + gn].view(B, S, n_groups, state_size)
        c_in = xbc_post[:, :, intermediate_size + gn :].view(B, S, n_groups, state_size)

        scan_out, _, scan_saved, scan_meta = _mamba2_chunk_scan_fwd(
            x_in, dt, A, b_in, c_in, D, dt_bias, None, seq_i32,
            chunk_size, True, dt_min, dt_max, False,
        )  # fmt: skip
        scan_flat = scan_out.reshape(B, S, intermediate_size)
        y, norm_saved, norm_meta = _grouped_gated_rmsnorm_fwd(
            scan_flat, gate, norm_weight, norm_group_size, norm_eps, out_dtype=dtype
        )
        # Save minimal tensors (no duplicate views of proj_c / xbc_post); indices fixed for backward unpacking.
        ctx.save_for_backward(
            proj_c,
            w_conv,
            b_conv,
            *scan_saved,
            *norm_saved,
        )
        ctx.scan_meta = scan_meta
        ctx.norm_meta = norm_meta
        ctx.mixer_meta = (
            B,
            S,
            intermediate_size,
            conv_dim,
            num_heads,
            head_dim,
            n_groups,
            state_size,
            conv_weight.dtype,
            conv_bias.dtype if conv_bias is not None else dtype,
            seq_i32 is not None,
            conv_bwd_fn,
        )
        # Keep raw seq_i32 for conv1d backward (scan_saved[7] is canonicalized seq_idx).
        ctx.seq_i32 = seq_i32
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        proj_c, w_conv, b_conv = saved[0], saved[1], saved[2]
        scan_saved = saved[3:15]
        norm_saved = saved[15:19]
        (
            B,
            S,
            intermediate_size,
            conv_dim,
            num_heads,
            head_dim,
            n_groups,
            state_size,
            conv_w_dt,
            conv_b_dt,
            _has_seq,
            conv_bwd_fn,
        ) = ctx.mixer_meta
        gn = n_groups * state_size
        dev = proj_c.device
        dtype = proj_c.dtype

        need_proj = ctx.needs_input_grad[0]
        need_cw = ctx.needs_input_grad[1]
        need_cb = b_conv is not None and ctx.needs_input_grad[2]
        need_xbc_post = need_proj or need_cw or need_cb

        d_projected = torch.empty_like(proj_c) if need_proj else None
        dg_slot = d_projected[:, :, :intermediate_size] if need_proj else None
        ddt_slot = d_projected[:, :, intermediate_size + conv_dim :] if need_proj else None

        d_scan_flat, _, d_norm_w = _grouped_gated_rmsnorm_bwd(
            grad_out, norm_saved, ctx.norm_meta, compute_dw=ctx.needs_input_grad[6], dg_out=dg_slot
        )

        if need_xbc_post:
            d_xbc_post = torch.empty((B, S, conv_dim), device=dev, dtype=dtype)
            dx_slot = d_xbc_post[:, :, :intermediate_size].view(B, S, num_heads, head_dim)
            db_slot = d_xbc_post[:, :, intermediate_size : intermediate_size + gn].view(B, S, n_groups, state_size)
            dc_slot = d_xbc_post[:, :, intermediate_size + gn :].view(B, S, n_groups, state_size)
        else:
            d_xbc_post = dx_slot = db_slot = dc_slot = None

        _, _, dA, _, _, dD, ddt_bias, _ = _mamba2_chunk_scan_bwd(
            d_scan_flat.view(B, S, num_heads, head_dim),
            None,
            scan_saved,
            ctx.scan_meta,
            needs_dx=need_xbc_post,
            needs_ddt=need_proj,
            needs_dA=ctx.needs_input_grad[4],
            needs_dB=need_xbc_post,
            needs_dC=need_xbc_post,
            needs_dD=ctx.needs_input_grad[5],
            needs_ddt_bias=ctx.needs_input_grad[3],
            needs_dinit=False,
            dx_out=dx_slot,
            db_out=db_slot,
            dc_out=dc_slot,
            ddt_out_buf=ddt_slot,
        )

        d_conv_w = None
        d_conv_b = None
        if need_xbc_post:
            xbc_in_t = proj_c[:, :, intermediate_size : intermediate_size + conv_dim].transpose(1, 2)
            dx_conv_slot = (
                d_projected[:, :, intermediate_size : intermediate_size + conv_dim].transpose(1, 2)
                if need_proj
                else None
            )
            _, dw_raw, db_raw, *_ = conv_bwd_fn(
                xbc_in_t,
                w_conv,
                b_conv,
                d_xbc_post.transpose(1, 2),
                ctx.seq_i32,
                None,
                None,
                dx_conv_slot,
                False,
                True,
            )
            if need_cw:
                d_conv_w = dw_raw.to(conv_w_dt) if dw_raw.dtype != conv_w_dt else dw_raw
            if need_cb and db_raw is not None:
                d_conv_b = db_raw.to(conv_b_dt) if db_raw.dtype != conv_b_dt else db_raw

        return (
            d_projected,
            d_conv_w,
            d_conv_b,
            ddt_bias,
            dA,
            dD,
            d_norm_w,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )  # fmt: skip


def mamba2_chunk_scan_fallback_reason(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_in: torch.Tensor,
    C_in: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> str | None:
    if not uses_nemotron_mamba_kernels():
        return "HALO_NEMOTRON_MAMBA_KERNELS=0"
    if not x.is_cuda:
        return "hidden_states is not on CUDA"
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return f"unsupported dtype {x.dtype}"
    if x.ndim != 4 or B_in.ndim != 4 or C_in.ndim != 4 or dt.ndim != 3 or A.ndim != 1:
        return "unexpected tensor ranks"
    B, S, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    if x.numel() == 0 or G <= 0 or P <= 0 or N <= 0 or H % G != 0:
        return "empty or non-divisible head/group geometry"
    if dt.shape != (B, S, H) or B_in.shape != (B, S, G, N) or C_in.shape != (B, S, G, N) or A.shape != (H,):
        return "mismatched input shapes"
    if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0 or chunk_size > 256:
        return f"unsupported chunk_size={chunk_size}"
    if not (dt.is_cuda and A.is_cuda and B_in.is_cuda and C_in.is_cuda):
        return "non-CUDA scan tensor"
    if D is not None and (not D.is_cuda or D.ndim != 1 or D.shape != (H,)):
        return "unsupported D tensor"
    if dt_bias is not None and (not dt_bias.is_cuda or dt_bias.ndim != 1 or dt_bias.shape != (H,)):
        return "unsupported dt_bias tensor"
    if initial_states is not None and (not initial_states.is_cuda or initial_states.shape != (B, H, P, N)):
        return "unsupported initial_states tensor"
    if seq_idx is not None and (not seq_idx.is_cuda or seq_idx.shape != (B, S)):
        return "unsupported seq_idx tensor"
    return None


def grouped_gated_rmsnorm_fallback_reason(
    x: torch.Tensor, gate: torch.Tensor | None, weight: torch.Tensor, group_size: int
) -> str | None:
    if not uses_nemotron_mamba_kernels():
        return "HALO_NEMOTRON_MAMBA_KERNELS=0"
    if not x.is_cuda:
        return "hidden_states is not on CUDA"
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return f"unsupported dtype {x.dtype}"
    if type(weight) is not torch.Tensor and type(weight) is not torch.nn.Parameter:
        return f"non-plain weight {type(weight).__name__}"
    if not weight.is_cuda or weight.device != x.device:
        return "weight device mismatch"
    if gate is not None and (not gate.is_cuda or gate.device != x.device or gate.shape != x.shape):
        return "unsupported gate tensor"
    if (
        group_size <= 0
        or group_size > _MAX_NORM_GROUP
        or x.shape[-1] != weight.numel()
        or x.shape[-1] % group_size != 0
    ):
        return f"unsupported norm group geometry D={x.shape[-1]} group_size={group_size}"
    return None


def fused_mamba2_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
):
    if seq_idx is not None and initial_states is not None:
        raise ValueError("fused_mamba2_chunk_scan does not accept both seq_idx and initial_states.")
    return _FusedMamba2ChunkScan.apply(
        hidden_states, dt, A, B, C, D, dt_bias, initial_states, seq_idx,
        chunk_size, bool(dt_softplus), float(dt_limit[0]), float(dt_limit[1]), bool(return_final_states),
    )  # fmt: skip


def fused_grouped_gated_rmsnorm(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _FusedGroupedGatedRMSNorm.apply(x, gate, weight, int(group_size), float(eps), out_dtype)


def fused_nemotron_mamba2_path(
    projected_states: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    A: torch.Tensor,
    D: torch.Tensor | None,
    norm_weight: torch.Tensor,
    seq_idx: torch.Tensor | None,
    *,
    intermediate_size: int,
    conv_dim: int,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    state_size: int,
    chunk_size: int,
    dt_limit: tuple[float, float],
    norm_group_size: int,
    norm_eps: float,
    conv_fwd_fn,
    conv_bwd_fn,
) -> torch.Tensor:
    return _FusedCausalConv1dMamba2Path.apply(
        projected_states,
        conv_weight,
        conv_bias,
        dt_bias,
        A,
        D,
        norm_weight,
        seq_idx,
        int(intermediate_size),
        int(conv_dim),
        int(num_heads),
        int(head_dim),
        int(n_groups),
        int(state_size),
        int(chunk_size),
        float(dt_limit[0]),
        float(dt_limit[1]),
        int(norm_group_size),
        float(norm_eps),
        conv_fwd_fn,
        conv_bwd_fn,
    )


def warm_nemotron_mamba_kernels(
    *,
    device: torch.device,
    dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    state_size: int,
    chunk_size: int,
    group_size: int,
    d_dtype: torch.dtype | None = None,
    bias_dtype: torch.dtype | None = None,
    norm_weight_dtype: torch.dtype | None = None,
    include_scan: bool = True,
) -> None:
    """Precompile Mamba-2 SSD (unpacked + ``seq_idx``) and grouped gated RMSNorm kernels (fp32 + direct-dtype)."""
    if not uses_nemotron_mamba_kernels() or device.type != "cuda":
        return
    d_dt = dtype if d_dtype is None else d_dtype
    bias_dt = dtype if bias_dtype is None else bias_dtype
    norm_w_dt = dtype if norm_weight_dtype is None else norm_weight_dtype
    if include_scan:
        S = max(chunk_size, 16)
        x = torch.randn((1, S, num_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        dt = torch.randn((1, S, num_heads), device=device, dtype=dtype, requires_grad=True)
        A = -torch.ones((num_heads,), device=device, dtype=torch.float32, requires_grad=True)
        B_t = torch.randn((1, S, n_groups, state_size), device=device, dtype=dtype, requires_grad=True)
        C_t = torch.randn((1, S, n_groups, state_size), device=device, dtype=dtype, requires_grad=True)
        D = torch.ones((num_heads,), device=device, dtype=d_dt, requires_grad=True)
        dt_bias = torch.zeros((num_heads,), device=device, dtype=bias_dt, requires_grad=True)
        seq_idx = torch.zeros((1, S), device=device, dtype=torch.int32)
        for sq in (None, seq_idx):
            out = fused_mamba2_chunk_scan(
                x, dt, A, B_t, C_t, chunk_size, D=D, dt_bias=dt_bias, dt_softplus=True, seq_idx=sq
            )
            out.sum().backward()
    # Grouped gated RMSNorm: warm both fp32 output (standalone) and direct-dtype output (fused mixer path).
    xn = torch.randn((1, 4, num_heads * head_dim), device=device, dtype=torch.float32, requires_grad=True)
    gn = torch.randn((1, 4, num_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
    out_dtypes = (None,) if dtype == torch.float32 else (None, dtype)
    for out_dt in out_dtypes:
        for train_w in (False, True):
            wn = torch.ones((num_heads * head_dim,), device=device, dtype=norm_w_dt, requires_grad=train_w)
            fused_grouped_gated_rmsnorm(xn, gn, wn, group_size, 1e-5, out_dtype=out_dt).sum().backward()
