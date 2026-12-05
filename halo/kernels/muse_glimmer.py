"""Fused Triton kernels for Muse Glimmer: centered (1 + w) sandwich RMSNorms with residual adds, and fused weightless
QK-norm + RoPE (covering NoPE layers too)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_MAX_NORM_HIDDEN = 8192


def uses_muse_glimmer_kernels() -> bool:
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _norm_warps(block_d: int, *, heavy: bool = False) -> int:
    if block_d >= 4096:
        return 16 if heavy else 8
    if block_d >= 1024:
        return 8 if heavy else 4
    return 4


def _sm_grid(n_rows: int, device: torch.device) -> int:
    if device.type != "cuda":
        return min(n_rows, 16)
    return min(n_rows, torch.cuda.get_device_properties(device).multi_processor_count)


# ---------------------------------------------------------------------------
# 1. Centered (1 + w) RMSNorm + optional residual add
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _centered_rmsnorm_fwd_kernel(
    x_ptr, w_ptr, res_ptr, out_ptr, rstd_ptr, n_rows, D, stride_x, stride_r, stride_o, eps,
    ADD_RESIDUAL: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x_raw = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(rstd_ptr + row, rstd)
    w = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y_out = (x * rstd * w).to(x_raw.dtype)
    if ADD_RESIDUAL:
        r = tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0)
        y_out = (r.to(tl.float32) + y_out.to(tl.float32)).to(x_raw.dtype)
    tl.store(out_ptr + row * stride_o + cols, y_out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_steps"])
def _centered_rmsnorm_bwd_kernel(
    x_ptr, w_ptr, rstd_ptr, dy_ptr, dx_ptr, pdw_ptr, n_rows, n_steps, D, stride_x, stride_dy, stride_dx,
    COMPUTE_DW: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DW:
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
    for step in range(0, n_steps):
        r = pid + step * grid
        if r < n_rows:
            row = r.to(tl.int64)
            x_raw = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
            x = x_raw.to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            if COMPUTE_DW:
                acc_dw += dy * (x * rstd)
            s = dy * w
            c = tl.sum(s * x, axis=0) / D
            dx = rstd * (s - x * (rstd * rstd * c))
            tl.store(dx_ptr + row * stride_dx + cols, dx.to(x_raw.dtype), mask=mask)
    if COMPUTE_DW:
        tl.store(pdw_ptr + pid.to(tl.int64) * D + cols, acc_dw, mask=mask)


class _FusedCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, residual: torch.Tensor | None, eps: float):
        shape = x.shape
        D = shape[-1]
        x2d = x.reshape(-1, D)
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        n_rows = x2d.shape[0]
        r2d = None
        if residual is not None:
            r2d = residual.reshape(-1, D)
            if r2d.stride(-1) != 1:
                r2d = r2d.contiguous()
        out = torch.empty((n_rows, D), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        if n_rows > 0:
            _centered_rmsnorm_fwd_kernel[(n_rows,)](
                x2d, w, r2d if r2d is not None else x2d, out, rstd,
                n_rows, D, x2d.stride(0), r2d.stride(0) if r2d is not None else 0, out.stride(0), float(eps),
                ADD_RESIDUAL=r2d is not None, BLOCK_D=block_d, num_warps=_norm_warps(block_d),
            )  # fmt: skip
        ctx.save_for_backward(x2d, w, rstd)
        ctx.has_res = residual is not None
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        n_rows, D = x2d.shape
        dy2d = grad_out.reshape(-1, D)
        if dy2d.stride(-1) != 1:
            dy2d = dy2d.contiguous()
        dx = torch.empty((n_rows, D), device=x2d.device, dtype=x2d.dtype)
        compute_dw = ctx.needs_input_grad[1]
        dw = None
        block_d = triton.next_power_of_2(D)
        if n_rows > 0:
            grid = _sm_grid(n_rows, x2d.device) if compute_dw else n_rows
            n_steps = triton.cdiv(n_rows, grid)
            pdw = torch.empty((grid, D), device=x2d.device, dtype=torch.float32) if compute_dw else x2d
            _centered_rmsnorm_bwd_kernel[(grid,)](
                x2d, w, rstd, dy2d, dx, pdw,
                n_rows, n_steps, D, x2d.stride(0), dy2d.stride(0), dx.stride(0),
                COMPUTE_DW=compute_dw, BLOCK_D=block_d, num_warps=_norm_warps(block_d),
            )  # fmt: skip
            if compute_dw:
                dw = pdw.sum(dim=0).to(w.dtype)
        elif compute_dw:
            dw = torch.zeros_like(w)
        dres = grad_out if (ctx.has_res and ctx.needs_input_grad[2]) else None
        return dx.view(ctx.shape), dw, dres, None


# ---------------------------------------------------------------------------
# 2. Fused sandwich: res2 = residual + norm(attn, w_post), h_mlp = norm(res2, w_pre)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps_post", "eps_pre"])
def _sandwich_centered_fwd_kernel(
    res_ptr, attn_ptr, wp_ptr, wpre_ptr, res2_ptr, h_ptr, rp_ptr, rpre_ptr,
    n_rows, D, stride_r, stride_a, stride_r2, stride_h, eps_post, eps_pre, BLOCK_D: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    a_raw = tl.load(attn_ptr + row * stride_a + cols, mask=mask, other=0.0)
    a = a_raw.to(tl.float32)
    rp = tl.rsqrt(tl.sum(a * a, axis=0) / D + eps_post)
    tl.store(rp_ptr + row, rp)
    wp = 1.0 + tl.load(wp_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    norm_a = (a * rp * wp).to(a_raw.dtype)
    r_raw = tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0)
    res2_raw = (r_raw.to(tl.float32) + norm_a.to(tl.float32)).to(a_raw.dtype)
    tl.store(res2_ptr + row * stride_r2 + cols, res2_raw, mask=mask)
    res2 = res2_raw.to(tl.float32)
    rpre = tl.rsqrt(tl.sum(res2 * res2, axis=0) / D + eps_pre)
    tl.store(rpre_ptr + row, rpre)
    wpre = 1.0 + tl.load(wpre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(h_ptr + row * stride_h + cols, (res2 * rpre * wpre).to(a_raw.dtype), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _sandwich_centered_bwd_kernel(
    attn_ptr, res2_ptr, wp_ptr, wpre_ptr, rp_ptr, rpre_ptr, dr2_ptr, dh_ptr, dres_ptr, dattn_ptr,
    n_rows, D, stride_a, stride_r2, stride_dr2, stride_dh, stride_dr, stride_da,
    HAS_DR2: tl.constexpr, HAS_DH: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    wp = 1.0 + tl.load(wp_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    wpre = 1.0 + tl.load(wpre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dres2_tot = (
        tl.load(dr2_ptr + row * stride_dr2 + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_DR2
        else tl.zeros([BLOCK_D], dtype=tl.float32)
    )
    if HAS_DH:
        res2 = tl.load(res2_ptr + row * stride_r2 + cols, mask=mask, other=0.0).to(tl.float32)
        dh = tl.load(dh_ptr + row * stride_dh + cols, mask=mask, other=0.0).to(tl.float32)
        rpre = tl.load(rpre_ptr + row)
        s_pre = dh * wpre
        c_pre = tl.sum(s_pre * res2, axis=0) / D
        dres2_tot = dres2_tot + rpre * (s_pre - res2 * (rpre * rpre * c_pre))
    a_raw = tl.load(attn_ptr + row * stride_a + cols, mask=mask, other=0.0)
    tl.store(dres_ptr + row * stride_dr + cols, dres2_tot.to(a_raw.dtype), mask=mask)
    a = a_raw.to(tl.float32)
    rp = tl.load(rp_ptr + row)
    s_p = dres2_tot * wp
    c_p = tl.sum(s_p * a, axis=0) / D
    da = rp * (s_p - a * (rp * rp * c_p))
    tl.store(dattn_ptr + row * stride_da + cols, da.to(a_raw.dtype), mask=mask)


class _FusedCenteredSandwich(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, attn_out, w_post, w_pre, eps_post: float, eps_pre: float):
        shape = attn_out.shape
        D = shape[-1]
        r2d = residual.reshape(-1, D)
        a2d = attn_out.reshape(-1, D)
        if r2d.stride(-1) != 1:
            r2d = r2d.contiguous()
        if a2d.stride(-1) != 1:
            a2d = a2d.contiguous()
        n_rows = a2d.shape[0]
        res2 = torch.empty((n_rows, D), device=a2d.device, dtype=a2d.dtype)
        h_mlp = torch.empty((n_rows, D), device=a2d.device, dtype=a2d.dtype)
        rp = torch.empty((n_rows,), device=a2d.device, dtype=torch.float32)
        rpre = torch.empty((n_rows,), device=a2d.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        if n_rows > 0:
            _sandwich_centered_fwd_kernel[(n_rows,)](
                r2d, a2d, w_post, w_pre, res2, h_mlp, rp, rpre,
                n_rows, D, r2d.stride(0), a2d.stride(0), res2.stride(0), h_mlp.stride(0),
                float(eps_post), float(eps_pre), BLOCK_D=block_d, num_warps=_norm_warps(block_d, heavy=True),
            )  # fmt: skip
        ctx.save_for_backward(a2d, res2, w_post, w_pre, rp, rpre)
        ctx.shape = shape
        return res2.view(shape), h_mlp.view(shape)

    @staticmethod
    def backward(ctx, grad_res2: torch.Tensor | None, grad_h: torch.Tensor | None):
        a2d, res2, w_post, w_pre, rp, rpre = ctx.saved_tensors
        n_rows, D = a2d.shape
        has_dr2 = grad_res2 is not None
        has_dh = grad_h is not None
        dr2 = grad_res2.reshape(-1, D) if has_dr2 else a2d
        dh = grad_h.reshape(-1, D) if has_dh else a2d
        if has_dr2 and dr2.stride(-1) != 1:
            dr2 = dr2.contiguous()
        if has_dh and dh.stride(-1) != 1:
            dh = dh.contiguous()
        dres = torch.empty((n_rows, D), device=a2d.device, dtype=a2d.dtype)
        dattn = torch.empty((n_rows, D), device=a2d.device, dtype=a2d.dtype)
        c_dwp = ctx.needs_input_grad[2]
        c_dwpre = ctx.needs_input_grad[3] and has_dh
        dwp = dwpre = None
        block_d = triton.next_power_of_2(D)
        if n_rows > 0 and (has_dr2 or has_dh):
            if c_dwp or c_dwpre:
                # Full-FT weight-grad path: reuse the 0-spill single-norm backward twice instead of holding two
                # BLOCK_D=8192 fp32 accumulators simultaneously in registers.
                grid = _sm_grid(n_rows, a2d.device)
                n_steps = triton.cdiv(n_rows, grid)
                nw = _norm_warps(block_d, heavy=True)
                if has_dh:
                    pdwpre = torch.empty((grid, D), device=a2d.device, dtype=torch.float32) if c_dwpre else a2d
                    _centered_rmsnorm_bwd_kernel[(grid,)](
                        res2, w_pre, rpre, dh, dres, pdwpre, n_rows, n_steps, D,
                        res2.stride(0), dh.stride(0), dres.stride(0),
                        COMPUTE_DW=c_dwpre, BLOCK_D=block_d, num_warps=nw,
                    )  # fmt: skip
                    if c_dwpre:
                        dwpre = pdwpre.sum(dim=0).to(w_pre.dtype)
                    if has_dr2:
                        dres.add_(dr2)
                else:
                    dres.copy_(dr2)
                pdwp = torch.empty((grid, D), device=a2d.device, dtype=torch.float32) if c_dwp else a2d
                _centered_rmsnorm_bwd_kernel[(grid,)](
                    a2d, w_post, rp, dres, dattn, pdwp, n_rows, n_steps, D,
                    a2d.stride(0), dres.stride(0), dattn.stride(0),
                    COMPUTE_DW=c_dwp, BLOCK_D=block_d, num_warps=nw,
                )  # fmt: skip
                if c_dwp:
                    dwp = pdwp.sum(dim=0).to(w_post.dtype)
            else:
                _sandwich_centered_bwd_kernel[(n_rows,)](
                    a2d, res2, w_post, w_pre, rp, rpre, dr2, dh, dres, dattn,
                    n_rows, D, a2d.stride(0), res2.stride(0), dr2.stride(0) if has_dr2 else 0,
                    dh.stride(0) if has_dh else 0, dres.stride(0), dattn.stride(0),
                    HAS_DR2=has_dr2, HAS_DH=has_dh, BLOCK_D=block_d, num_warps=_norm_warps(block_d, heavy=True),
                )  # fmt: skip
        else:
            dres.zero_()
            dattn.zero_()
            if c_dwp:
                dwp = torch.zeros_like(w_post)
            if c_dwpre:
                dwpre = torch.zeros_like(w_pre)
        if ctx.needs_input_grad[3] and dwpre is None:
            dwpre = torch.zeros_like(w_pre)
        return dres.view(ctx.shape), dattn.view(ctx.shape), dwp, dwpre, None, None


# ---------------------------------------------------------------------------
# 3. Fused weightless QK-norm (+ qk_scale on Q) + RoPE (and NoPE)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["B", "S", "Hq", "Hkv", "q_blocks", "sq_t", "sk_t", "cs_b", "cs_s", "eps", "qk_scale"])
def _qk_norm_rope_fwd_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr, rq_ptr, rk_ptr,
    B, S, Hq, Hkv, q_blocks, sq_t, sk_t, cs_b, cs_s, eps, qk_scale,
    HAS_ROPE: tl.constexpr, HALF: tl.constexpr, BH: tl.constexpr,
):  # fmt: skip
    tok = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    is_q = pid_h < q_blocks
    h_off = (pid_h if is_q else pid_h - q_blocks) * BH + tl.arange(0, BH)
    H = Hq if is_q else Hkv
    h_mask = h_off < H
    d_off = tl.arange(0, HALF)
    in_ptr = q_ptr if is_q else k_ptr
    out_ptr = qo_ptr if is_q else ko_ptr
    r_ptr = rq_ptr if is_q else rk_ptr
    s_in = sq_t if is_q else sk_t
    base_in = tok * s_in + h_off[:, None].to(tl.int64) * (2 * HALF)
    base_out = tok * (H * 2 * HALF) + h_off[:, None].to(tl.int64) * (2 * HALF)
    x1_raw = tl.load(in_ptr + base_in + d_off[None, :], mask=h_mask[:, None], other=0.0)
    x2_raw = tl.load(in_ptr + base_in + HALF + d_off[None, :], mask=h_mask[:, None], other=0.0)
    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)
    rstd = tl.rsqrt((tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF) + eps)
    tl.store(r_ptr + tok * H + h_off, rstd, mask=h_mask)
    scale = (rstd * qk_scale)[:, None] if is_q else rstd[:, None]
    y1 = x1 * scale
    y2 = x2 * scale
    if HAS_ROPE:
        b = tok // S
        s = tok - b * S
        cs_off = b * cs_b + s * cs_s
        c1 = tl.load(cos_ptr + cs_off + d_off).to(tl.float32)[None, :]
        c2 = tl.load(cos_ptr + cs_off + HALF + d_off).to(tl.float32)[None, :]
        s1 = tl.load(sin_ptr + cs_off + d_off).to(tl.float32)[None, :]
        s2 = tl.load(sin_ptr + cs_off + HALF + d_off).to(tl.float32)[None, :]
        o1 = y1 * c1 - y2 * s1
        o2 = y2 * c2 + y1 * s2
    else:
        o1, o2 = y1, y2
    tl.store(out_ptr + base_out + d_off[None, :], o1.to(x1_raw.dtype), mask=h_mask[:, None])
    tl.store(out_ptr + base_out + HALF + d_off[None, :], o2.to(x1_raw.dtype), mask=h_mask[:, None])


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "Hq",
        "Hkv",
        "q_blocks",
        "sq_t",
        "sk_t",
        "dqb",
        "dqh",
        "dqs",
        "dkb",
        "dkh",
        "dks",
        "cs_b",
        "cs_s",
        "qk_scale",
    ]
)
def _qk_norm_rope_bwd_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, rq_ptr, rk_ptr, dq_ptr, dk_ptr, dqi_ptr, dki_ptr,
    B, S, Hq, Hkv, q_blocks, sq_t, sk_t, dqb, dqh, dqs, dkb, dkh, dks, cs_b, cs_s, qk_scale,
    HAS_ROPE: tl.constexpr, HALF: tl.constexpr, BH: tl.constexpr,
):  # fmt: skip
    tok = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    is_q = pid_h < q_blocks
    h_off = (pid_h if is_q else pid_h - q_blocks) * BH + tl.arange(0, BH)
    H = Hq if is_q else Hkv
    h_mask = h_off < H
    d_off = tl.arange(0, HALF)
    b = tok // S
    s = tok - b * S
    in_ptr = q_ptr if is_q else k_ptr
    dout_ptr = dq_ptr if is_q else dk_ptr
    din_ptr = dqi_ptr if is_q else dki_ptr
    r_ptr = rq_ptr if is_q else rk_ptr
    s_in = sq_t if is_q else sk_t
    db_s = dqb if is_q else dkb
    dh_s = dqh if is_q else dkh
    ds_s = dqs if is_q else dks
    base_in = tok * s_in + h_off[:, None].to(tl.int64) * (2 * HALF)
    base_do = b * db_s + h_off[:, None].to(tl.int64) * dh_s + s * ds_s
    base_di = tok * (H * 2 * HALF) + h_off[:, None].to(tl.int64) * (2 * HALF)
    x1_raw = tl.load(in_ptr + base_in + d_off[None, :], mask=h_mask[:, None], other=0.0)
    x2_raw = tl.load(in_ptr + base_in + HALF + d_off[None, :], mask=h_mask[:, None], other=0.0)
    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)
    do1 = tl.load(dout_ptr + base_do + d_off[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    do2 = tl.load(dout_ptr + base_do + HALF + d_off[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    if HAS_ROPE:
        cs_off = b * cs_b + s * cs_s
        c1 = tl.load(cos_ptr + cs_off + d_off).to(tl.float32)[None, :]
        c2 = tl.load(cos_ptr + cs_off + HALF + d_off).to(tl.float32)[None, :]
        s1 = tl.load(sin_ptr + cs_off + d_off).to(tl.float32)[None, :]
        s2 = tl.load(sin_ptr + cs_off + HALF + d_off).to(tl.float32)[None, :]
        dy1 = do1 * c1 + do2 * s2
        dy2 = do2 * c2 - do1 * s1
    else:
        dy1, dy2 = do1, do2
    if is_q:
        dy1 = dy1 * qk_scale
        dy2 = dy2 * qk_scale
    rstd = tl.load(r_ptr + tok * H + h_off, mask=h_mask, other=0.0)
    dot = (tl.sum(dy1 * x1, axis=1) + tl.sum(dy2 * x2, axis=1)) / (2 * HALF)
    coeff = (rstd * rstd * dot)[:, None]
    rstd_col = rstd[:, None]
    tl.store(
        din_ptr + base_di + d_off[None, :], (rstd_col * (dy1 - x1 * coeff)).to(x1_raw.dtype), mask=h_mask[:, None]
    )
    tl.store(
        din_ptr + base_di + HALF + d_off[None, :],
        (rstd_col * (dy2 - x2 * coeff)).to(x1_raw.dtype),
        mask=h_mask[:, None],
    )


class _FusedQKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos, sin, head_dim: int, eps: float, qk_scale: float):
        B, S = q.shape[:2]
        Hq = q.shape[-1] // head_dim
        Hkv = k.shape[-1] // head_dim
        q2d = q.reshape(B * S, Hq * head_dim)
        k2d = k.reshape(B * S, Hkv * head_dim)
        if q2d.stride(-1) != 1:
            q2d = q2d.contiguous()
        if k2d.stride(-1) != 1:
            k2d = k2d.contiguous()
        has_rope = cos is not None and sin is not None
        if has_rope:
            cos = cos.contiguous()
            sin = sin.contiguous()
        qo = torch.empty((B, S, Hq, head_dim), device=q.device, dtype=q.dtype)
        ko = torch.empty((B, S, Hkv, head_dim), device=k.device, dtype=k.dtype)
        rq = torch.empty((B * S, Hq), device=q.device, dtype=torch.float32)
        rk = torch.empty((B * S, Hkv), device=k.device, dtype=torch.float32)
        bh = 4
        q_blocks = triton.cdiv(Hq, bh)
        total_blocks = q_blocks + triton.cdiv(Hkv, bh)
        if B * S > 0:
            cs_b = cos.stride(0) if (has_rope and cos.shape[0] > 1) else 0
            cs_s = cos.stride(1) if has_rope else 0
            _qk_norm_rope_fwd_kernel[(B * S, total_blocks)](
                q2d, k2d, cos if has_rope else q2d, sin if has_rope else q2d, qo, ko, rq, rk,
                B, S, Hq, Hkv, q_blocks, q2d.stride(0), k2d.stride(0), cs_b, cs_s, float(eps), float(qk_scale),
                HAS_ROPE=has_rope, HALF=head_dim // 2, BH=bh, num_warps=4,
            )  # fmt: skip
        ctx.save_for_backward(q2d, k2d, cos, sin, rq, rk)
        ctx.meta = (B, S, Hq, Hkv, head_dim, float(qk_scale), has_rope)
        return qo.transpose(1, 2), ko.transpose(1, 2)

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        q2d, k2d, cos, sin, rq, rk = ctx.saved_tensors
        B, S, Hq, Hkv, head_dim, qk_scale, has_rope = ctx.meta
        if dq.stride(-1) != 1:
            dq = dq.contiguous()
        if dk.stride(-1) != 1:
            dk = dk.contiguous()
        dqi = torch.empty((B, S, Hq * head_dim), device=q2d.device, dtype=q2d.dtype)
        dki = torch.empty((B, S, Hkv * head_dim), device=k2d.device, dtype=k2d.dtype)
        bh = 4
        q_blocks = triton.cdiv(Hq, bh)
        total_blocks = q_blocks + triton.cdiv(Hkv, bh)
        if B * S > 0:
            cs_b = cos.stride(0) if (has_rope and cos.shape[0] > 1) else 0
            cs_s = cos.stride(1) if has_rope else 0
            _qk_norm_rope_bwd_kernel[(B * S, total_blocks)](
                q2d, k2d, cos if has_rope else q2d, sin if has_rope else q2d, rq, rk, dq, dk, dqi, dki,
                B, S, Hq, Hkv, q_blocks, q2d.stride(0), k2d.stride(0),
                dq.stride(0), dq.stride(1), dq.stride(2), dk.stride(0), dk.stride(1), dk.stride(2),
                cs_b, cs_s, qk_scale, HAS_ROPE=has_rope, HALF=head_dim // 2, BH=bh, num_warps=4,
            )  # fmt: skip
        return dqi, dki, None, None, None, None, None


# ---------------------------------------------------------------------------
# Public API + warm-up
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4. Fused Muse Glimmer logit scaling + tanh softcap: y = cap * tanh(x * mult / cap)
# ---------------------------------------------------------------------------
_SOFTCAP_BLOCK = 2048


@triton.jit(do_not_specialize=["n_full", "tail", "two_scale_in", "cap"])
def _muse_softcap_fwd_kernel(x_ptr, y_ptr, n_full, tail, two_scale_in, cap, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    offs = tl.max_contiguous(tl.multiple_of(pid * BLOCK + lane, 8), BLOCK)
    if pid < n_full:
        x = tl.load(x_ptr + offs)
        t = 2.0 * tl.sigmoid(x.to(tl.float32) * two_scale_in) - 1.0
        tl.store(y_ptr + offs, (t * cap).to(x.dtype))
    else:
        m = lane < tail
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        t = 2.0 * tl.sigmoid(x.to(tl.float32) * two_scale_in) - 1.0
        tl.store(y_ptr + offs, (t * cap).to(x.dtype), mask=m)


@triton.jit(do_not_specialize=["n_full", "tail", "inv_cap", "mult"])
def _muse_softcap_bwd_kernel(y_ptr, dy_ptr, dx_ptr, n_full, tail, inv_cap, mult, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    offs = tl.max_contiguous(tl.multiple_of(pid * BLOCK + lane, 8), BLOCK)
    if pid < n_full:
        y = tl.load(y_ptr + offs).to(tl.float32)
        dy = tl.load(dy_ptr + offs)
        t = y * inv_cap
        tl.store(dx_ptr + offs, (dy.to(tl.float32) * mult * (1.0 - t * t)).to(dy.dtype))
    else:
        m = lane < tail
        y = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0)
        t = y * inv_cap
        tl.store(dx_ptr + offs, (dy.to(tl.float32) * mult * (1.0 - t * t)).to(dy.dtype), mask=m)


class _FusedMuseLogitSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, output_multiplier: float, softcap: float, inplace: bool) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        y = x_c if (inplace and x_c is x) else torch.empty_like(x_c)
        n_elems = x_c.numel()
        if n_elems > 0:
            n_full = n_elems // _SOFTCAP_BLOCK
            grid = (triton.cdiv(n_elems, _SOFTCAP_BLOCK),)
            _muse_softcap_fwd_kernel[grid](
                x_c, y, n_full, n_elems - n_full * _SOFTCAP_BLOCK,
                float(2.0 * output_multiplier / softcap), float(softcap), BLOCK=_SOFTCAP_BLOCK, num_warps=8,
            )  # fmt: skip
        if y is x:
            ctx.mark_dirty(x)
        ctx.save_for_backward(y)
        ctx.meta = (float(output_multiplier), float(softcap))
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (y,) = ctx.saved_tensors
        mult, cap = ctx.meta
        dy = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dx = torch.empty_like(dy)
        n_elems = dy.numel()
        if n_elems > 0:
            n_full = n_elems // _SOFTCAP_BLOCK
            grid = (triton.cdiv(n_elems, _SOFTCAP_BLOCK),)
            _muse_softcap_bwd_kernel[grid](
                y, dy, dx, n_full, n_elems - n_full * _SOFTCAP_BLOCK,
                float(1.0 / cap), float(mult), BLOCK=_SOFTCAP_BLOCK, num_warps=8,
            )  # fmt: skip
        return dx, None, None, None


def fused_muse_logit_softcap(
    logits: torch.Tensor, output_multiplier: float, softcap: float, *, inplace: bool = False
) -> torch.Tensor:
    return _FusedMuseLogitSoftcap.apply(logits, float(output_multiplier), float(softcap), bool(inplace))


def can_fuse_muse_norm(x: torch.Tensor, D: int) -> bool:
    return (
        uses_muse_glimmer_kernels()
        and x.is_cuda
        and not torch.is_autocast_enabled("cuda")
        and 0 < D <= _MAX_NORM_HIDDEN
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def can_fuse_muse_qk_norm_rope(q: torch.Tensor, head_dim: int) -> bool:
    return (
        uses_muse_glimmer_kernels()
        and q.is_cuda
        and not torch.is_autocast_enabled("cuda")
        and head_dim >= 2
        and (head_dim & (head_dim - 1)) == 0
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def fused_muse_centered_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, residual: torch.Tensor | None = None
) -> torch.Tensor:
    return _FusedCenteredRMSNorm.apply(x, weight, residual, eps)


def fused_muse_sandwich(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedCenteredSandwich.apply(residual, attn_out, w_post, w_pre, eps_post, eps_pre)


def fused_muse_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    head_dim: int,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedQKNormRope.apply(q, k, cos, sin, head_dim, eps, qk_scale)


def warm_muse_glimmer_kernels(
    *, device: torch.device, dtype: torch.dtype, hidden_size: int, head_dim: int, num_q_heads: int, num_kv_heads: int,
    has_rope: bool, has_nope: bool,
) -> None:  # fmt: skip
    """Compile every Muse Glimmer Triton kernel for the model's exact dims (both LoRA and full-FT variants)."""
    if not uses_muse_glimmer_kernels() or device.type != "cuda":
        return
    if 0 < hidden_size <= _MAX_NORM_HIDDEN:
        x = torch.randn((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        r = torch.randn((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        for train_w in (False, True):
            w1 = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=train_w)
            w2 = torch.zeros((hidden_size,), device=device, dtype=dtype, requires_grad=train_w)
            fused_muse_centered_rmsnorm(x, w1, 1e-5).sum().backward()
            fused_muse_centered_rmsnorm(x, w1, 1e-8, residual=r).sum().backward()
            r2, hm = fused_muse_sandwich(r, x, w1, w2, 1e-8, 1e-5)
            (r2.sum() + hm.sum()).backward()
    if head_dim >= 2 and (head_dim & (head_dim - 1)) == 0:
        q = torch.randn((2, 2, num_q_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
        k = torch.randn((2, 2, num_kv_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((2, 2, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((2, 2, head_dim), device=device, dtype=dtype)
        for use_r in (True, False):
            if (use_r and has_rope) or (not use_r and has_nope):
                qo, ko = fused_muse_qk_norm_rope(
                    q, k, cos if use_r else None, sin if use_r else None, head_dim, 1e-5, 3.87
                )
                (qo.sum() + ko.sum()).backward()
    if dtype in (torch.bfloat16, torch.float16):
        lg = torch.randn((2, 32), device=device, dtype=dtype, requires_grad=True)
        fused_muse_logit_softcap(lg, 0.2, 20.0, inplace=False).sum().backward()
