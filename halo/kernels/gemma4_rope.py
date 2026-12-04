"""Triton kernels for Gemma 4's QK-norm + proportional RoPE and shared-KV (``k_eq_v``) normalization.

Fuses ``Gemma4RMSNorm``, proportional rotary embedding, and ``[B, S, H, D] -> [B, H, S, D]`` transpose into one pass,
with persistent atomic-free ``d_weight`` backward kernels."""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_sm_counts: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 8
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_counts.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_counts[idx] = count
    return count


def _device_ctx(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def _rope_num_warps(block_width: int) -> int:
    # A single warp covers HALF<=256 with 64/128-bit vector loads and warp-shuffle reductions (zero bar.sync).
    return 1 if block_width <= 256 else 4


def _validate_head_inputs(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_half: int,
    weight: torch.Tensor | None = None,
) -> tuple[int, int, int, int]:
    if x.ndim != 4:
        raise ValueError(f"expected 4D [B, S, H, D] tensor, got shape {tuple(x.shape)}")
    batch, seq_len, num_heads, head_dim = x.shape
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    half = head_dim // 2
    if not (0 < rot_half <= half):
        raise ValueError(f"rot_half must satisfy 0 < rot_half <= {half}, got {rot_half}")
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("cos and sin must not require gradients")
    if cos.dtype != sin.dtype:
        raise ValueError(f"cos dtype {cos.dtype} and sin dtype {sin.dtype} must match")
    if cos.ndim != 3 or cos.shape[0] not in (1, batch) or cos.shape[1:] != (seq_len, head_dim):
        raise ValueError(f"cos must have shape {(batch, seq_len, head_dim)} (or batch 1), got {tuple(cos.shape)}")
    if sin.ndim != 3 or sin.shape[0] not in (1, batch) or sin.shape[1:] != (seq_len, head_dim):
        raise ValueError(f"sin must have shape {(batch, seq_len, head_dim)} (or batch 1), got {tuple(sin.shape)}")
    if weight is not None and weight.shape != (head_dim,):
        raise ValueError(f"weight must have shape ({head_dim},), got {tuple(weight.shape)}")
    return batch, seq_len, num_heads, head_dim


def _ensure_last_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


@triton.jit(do_not_specialize=["seq_len", "num_heads"])
def _qk_norm_rope_fwd_kernel(
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_ob,
    stride_oh,
    stride_os,
    seq_len,
    num_heads,
    eps,
    HALF: tl.constexpr,
    ROT_HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    NO_FMA_ASM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    b = token // seq_len
    s = token % seq_len

    offs = tl.arange(0, BLOCK_HALF)
    valid = offs < HALF
    rot_mask = offs < ROT_HALF

    w1 = tl.load(w_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF + offs, mask=valid, other=0.0).to(tl.float32)

    c_base = b * stride_cb + s * stride_cs
    s_base = b * stride_sb + s * stride_ss
    c = tl.load(cos_ptr + c_base + offs, mask=rot_mask, other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + s_base + offs, mask=rot_mask, other=0.0).to(tl.float32)

    dim_f = 2.0 * HALF
    out_dtype = out_ptr.dtype.element_ty

    x_tok_base = b * stride_xb + s * stride_xs
    o_tok_base = b * stride_ob + s * stride_os
    rstd_tok_base = token * num_heads

    h = 0
    while h < num_heads:
        h64 = tl.full((), 0, dtype=tl.int64) + h
        x_base = x_tok_base + h64 * stride_xh
        x1 = tl.load(x_ptr + x_base + offs, mask=valid, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + HALF + offs, mask=valid, other=0.0).to(tl.float32)

        sq = tl.sum(x1 * x1 + x2 * x2, axis=0)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sq, dim_f) + eps))
        tl.store(rstd_ptr + rstd_tok_base + h64, rstd)

        # Match stock q/k_norm -> out_dtype and apply_rotary_pos_emb separate mul-then-add roundings.
        # Use explicit add.rn.f32 asm on CUDA so LLVM NVPTX cannot contract `(u * c).to(bf16) + ...` into fma.rn.bf16.
        u1_q = ((x1 * rstd) * w1).to(out_dtype)
        u2_q = ((x2 * rstd) * w2).to(out_dtype)
        u1_f = u1_q.to(tl.float32)
        u2_f = u2_q.to(tl.float32)
        p1_a = (u1_f * c).to(out_dtype).to(tl.float32)
        p1_b = ((-u2_f) * sn).to(out_dtype).to(tl.float32)
        p2_a = (u2_f * c).to(out_dtype).to(tl.float32)
        p2_b = (u1_f * sn).to(out_dtype).to(tl.float32)
        if NO_FMA_ASM:
            y1_rot = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;", "=f,f,f", [p1_a, p1_b], dtype=tl.float32, is_pure=True, pack=1
            ).to(out_dtype)
            y2_rot = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;", "=f,f,f", [p2_a, p2_b], dtype=tl.float32, is_pure=True, pack=1
            ).to(out_dtype)
        else:
            y1_rot = (p1_a + p1_b).to(out_dtype)
            y2_rot = (p2_a + p2_b).to(out_dtype)
        y1 = tl.where(rot_mask, y1_rot, u1_q)
        y2 = tl.where(rot_mask, y2_rot, u2_q)

        o_base = o_tok_base + h64 * stride_oh
        tl.store(out_ptr + o_base + offs, y1, mask=valid)
        tl.store(out_ptr + o_base + HALF + offs, y2, mask=valid)
        h += 1


@triton.jit(do_not_specialize=["total_tokens", "seq_len", "num_heads", "num_programs"])
def _qk_norm_rope_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    stride_gb,
    stride_gh,
    stride_gs,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_dxb,
    stride_dxs,
    stride_dxh,
    total_tokens,
    seq_len,
    num_heads,
    num_programs,
    HALF: tl.constexpr,
    ROT_HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_HALF)
    valid = offs < HALF
    rot_mask = offs < ROT_HALF

    w1 = tl.load(w_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + HALF + offs, mask=valid, other=0.0).to(tl.float32)
    dw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

    inv_dim = 1.0 / (2.0 * HALF)
    dx_dtype = dx_ptr.dtype.element_ty

    token = pid
    while token < total_tokens:
        b = token // seq_len
        s = token % seq_len

        c_base = b * stride_cb + s * stride_cs
        s_base = b * stride_sb + s * stride_ss
        c = tl.load(cos_ptr + c_base + offs, mask=rot_mask, other=1.0).to(tl.float32)
        sn = tl.load(sin_ptr + s_base + offs, mask=rot_mask, other=0.0).to(tl.float32)

        g_tok_base = b * stride_gb + s * stride_gs
        x_tok_base = b * stride_xb + s * stride_xs
        dx_tok_base = b * stride_dxb + s * stride_dxs
        rstd_tok_base = token * num_heads

        h = 0
        while h < num_heads:
            h64 = tl.full((), 0, dtype=tl.int64) + h
            g_base = g_tok_base + h64 * stride_gh
            dy1 = tl.load(dy_ptr + g_base + offs, mask=valid, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + g_base + HALF + offs, mask=valid, other=0.0).to(tl.float32)

            du1 = tl.where(rot_mask, dy1 * c + dy2 * sn, dy1)
            du2 = tl.where(rot_mask, dy2 * c - dy1 * sn, dy2)

            x_base = x_tok_base + h64 * stride_xh
            rstd = tl.load(rstd_ptr + rstd_tok_base + h64)
            n1 = tl.load(x_ptr + x_base + offs, mask=valid, other=0.0).to(tl.float32) * rstd
            n2 = tl.load(x_ptr + x_base + HALF + offs, mask=valid, other=0.0).to(tl.float32) * rstd

            if COMPUTE_DW:
                dw1_acc += du1 * n1
                dw2_acc += du2 * n2

            g1 = du1 * w1
            g2 = du2 * w2
            dot = tl.sum(g1 * n1 + g2 * n2, axis=0) * inv_dim
            dx1 = (g1 - n1 * dot) * rstd
            dx2 = (g2 - n2 * dot) * rstd

            dx_base = dx_tok_base + h64 * stride_dxh
            tl.store(dx_ptr + dx_base + offs, dx1.to(dx_dtype), mask=valid)
            tl.store(dx_ptr + dx_base + HALF + offs, dx2.to(dx_dtype), mask=valid)
            h += 1

        token += num_programs

    if COMPUTE_DW:
        dw_base = pid * (2 * HALF)
        tl.store(partial_dw_ptr + dw_base + offs, dw1_acc, mask=valid)
        tl.store(partial_dw_ptr + dw_base + HALF + offs, dw2_acc, mask=valid)


@triton.jit(do_not_specialize=["seq_len", "num_heads"])
def _keqv_norm_rope_fwd_kernel(
    x_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    k_out_ptr,
    v_out_ptr,
    rstd_ptr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_ob,
    stride_oh,
    stride_os,
    seq_len,
    num_heads,
    eps,
    HALF: tl.constexpr,
    ROT_HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    NO_FMA_ASM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    b = token // seq_len
    s = token % seq_len

    offs = tl.arange(0, BLOCK_HALF)
    valid = offs < HALF
    rot_mask = offs < ROT_HALF

    w1 = tl.load(kw_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    w2 = tl.load(kw_ptr + HALF + offs, mask=valid, other=0.0).to(tl.float32)

    c_base = b * stride_cb + s * stride_cs
    s_base = b * stride_sb + s * stride_ss
    c = tl.load(cos_ptr + c_base + offs, mask=rot_mask, other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + s_base + offs, mask=rot_mask, other=0.0).to(tl.float32)

    dim_f = 2.0 * HALF
    out_dtype = k_out_ptr.dtype.element_ty

    x_tok_base = b * stride_xb + s * stride_xs
    o_tok_base = b * stride_ob + s * stride_os
    rstd_tok_base = token * num_heads

    h = 0
    while h < num_heads:
        h64 = tl.full((), 0, dtype=tl.int64) + h
        x_base = x_tok_base + h64 * stride_xh
        x1 = tl.load(x_ptr + x_base + offs, mask=valid, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + HALF + offs, mask=valid, other=0.0).to(tl.float32)

        sq = tl.sum(x1 * x1 + x2 * x2, axis=0)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sq, dim_f) + eps))
        tl.store(rstd_ptr + rstd_tok_base + h64, rstd)

        n1 = x1 * rstd
        n2 = x2 * rstd

        o_base = o_tok_base + h64 * stride_oh
        tl.store(v_out_ptr + o_base + offs, n1.to(out_dtype), mask=valid)
        tl.store(v_out_ptr + o_base + HALF + offs, n2.to(out_dtype), mask=valid)

        u1_q = (n1 * w1).to(out_dtype)
        u2_q = (n2 * w2).to(out_dtype)
        u1_f = u1_q.to(tl.float32)
        u2_f = u2_q.to(tl.float32)
        p1_a = (u1_f * c).to(out_dtype).to(tl.float32)
        p1_b = ((-u2_f) * sn).to(out_dtype).to(tl.float32)
        p2_a = (u2_f * c).to(out_dtype).to(tl.float32)
        p2_b = (u1_f * sn).to(out_dtype).to(tl.float32)
        if NO_FMA_ASM:
            k1_rot = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;", "=f,f,f", [p1_a, p1_b], dtype=tl.float32, is_pure=True, pack=1
            ).to(out_dtype)
            k2_rot = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;", "=f,f,f", [p2_a, p2_b], dtype=tl.float32, is_pure=True, pack=1
            ).to(out_dtype)
        else:
            k1_rot = (p1_a + p1_b).to(out_dtype)
            k2_rot = (p2_a + p2_b).to(out_dtype)
        k1 = tl.where(rot_mask, k1_rot, u1_q)
        k2 = tl.where(rot_mask, k2_rot, u2_q)
        tl.store(k_out_ptr + o_base + offs, k1, mask=valid)
        tl.store(k_out_ptr + o_base + HALF + offs, k2, mask=valid)
        h += 1


@triton.jit(do_not_specialize=["total_tokens", "seq_len", "num_heads", "num_programs"])
def _keqv_norm_rope_bwd_kernel(
    dk_ptr,
    dv_ptr,
    x_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_dxb,
    stride_dxs,
    stride_dxh,
    total_tokens,
    seq_len,
    num_heads,
    num_programs,
    HALF: tl.constexpr,
    ROT_HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    HAS_DK: tl.constexpr,
    HAS_DV: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_HALF)
    valid = offs < HALF
    rot_mask = offs < ROT_HALF

    w1 = tl.load(kw_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    w2 = tl.load(kw_ptr + HALF + offs, mask=valid, other=0.0).to(tl.float32)
    dw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    dw2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

    inv_dim = 1.0 / (2.0 * HALF)
    dx_dtype = dx_ptr.dtype.element_ty

    token = pid
    while token < total_tokens:
        b = token // seq_len
        s = token % seq_len

        if HAS_DK:
            c_base = b * stride_cb + s * stride_cs
            s_base = b * stride_sb + s * stride_ss
            c = tl.load(cos_ptr + c_base + offs, mask=rot_mask, other=1.0).to(tl.float32)
            sn = tl.load(sin_ptr + s_base + offs, mask=rot_mask, other=0.0).to(tl.float32)

        k_tok_base = b * stride_kb + s * stride_ks
        v_tok_base = b * stride_vb + s * stride_vs
        x_tok_base = b * stride_xb + s * stride_xs
        dx_tok_base = b * stride_dxb + s * stride_dxs
        rstd_tok_base = token * num_heads

        h = 0
        while h < num_heads:
            h64 = tl.full((), 0, dtype=tl.int64) + h
            x_base = x_tok_base + h64 * stride_xh
            rstd = tl.load(rstd_ptr + rstd_tok_base + h64)
            n1 = tl.load(x_ptr + x_base + offs, mask=valid, other=0.0).to(tl.float32) * rstd
            n2 = tl.load(x_ptr + x_base + HALF + offs, mask=valid, other=0.0).to(tl.float32) * rstd

            if HAS_DK:
                k_base = k_tok_base + h64 * stride_kh
                dk1 = tl.load(dk_ptr + k_base + offs, mask=valid, other=0.0).to(tl.float32)
                dk2 = tl.load(dk_ptr + k_base + HALF + offs, mask=valid, other=0.0).to(tl.float32)
                du1 = tl.where(rot_mask, dk1 * c + dk2 * sn, dk1)
                du2 = tl.where(rot_mask, dk2 * c - dk1 * sn, dk2)
                if COMPUTE_DW:
                    dw1_acc += du1 * n1
                    dw2_acc += du2 * n2
                g1 = du1 * w1
                g2 = du2 * w2
            else:
                g1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
                g2 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

            if HAS_DV:
                v_base = v_tok_base + h64 * stride_vh
                dv1 = tl.load(dv_ptr + v_base + offs, mask=valid, other=0.0).to(tl.float32)
                dv2 = tl.load(dv_ptr + v_base + HALF + offs, mask=valid, other=0.0).to(tl.float32)
                g1 += dv1
                g2 += dv2

            dot = tl.sum(g1 * n1 + g2 * n2, axis=0) * inv_dim
            dx1 = (g1 - n1 * dot) * rstd
            dx2 = (g2 - n2 * dot) * rstd

            dx_base = dx_tok_base + h64 * stride_dxh
            tl.store(dx_ptr + dx_base + offs, dx1.to(dx_dtype), mask=valid)
            tl.store(dx_ptr + dx_base + HALF + offs, dx2.to(dx_dtype), mask=valid)
            h += 1

        token += num_programs

    if COMPUTE_DW:
        dw_base = pid * (2 * HALF)
        tl.store(partial_dw_ptr + dw_base + offs, dw1_acc, mask=valid)
        tl.store(partial_dw_ptr + dw_base + HALF + offs, dw2_acc, mask=valid)


@triton.jit(do_not_specialize=["seq_len", "num_heads"])
def _v_norm_transpose_fwd_kernel(
    x_ptr,
    out_ptr,
    rstd_ptr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_ob,
    stride_oh,
    stride_os,
    seq_len,
    num_heads,
    eps,
    DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    b = token // seq_len
    s = token % seq_len

    offs = tl.arange(0, BLOCK_DIM)
    valid = offs < DIM
    out_dtype = out_ptr.dtype.element_ty

    x_tok_base = b * stride_xb + s * stride_xs
    o_tok_base = b * stride_ob + s * stride_os
    rstd_tok_base = token * num_heads

    h = 0
    while h < num_heads:
        h64 = tl.full((), 0, dtype=tl.int64) + h
        x_base = x_tok_base + h64 * stride_xh
        x = tl.load(x_ptr + x_base + offs, mask=valid, other=0.0).to(tl.float32)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x * x, axis=0), DIM) + eps))
        tl.store(rstd_ptr + rstd_tok_base + h64, rstd)
        o_base = o_tok_base + h64 * stride_oh
        tl.store(out_ptr + o_base + offs, (x * rstd).to(out_dtype), mask=valid)
        h += 1


@triton.jit(do_not_specialize=["seq_len", "num_heads"])
def _v_norm_transpose_bwd_kernel(
    dy_ptr,
    x_ptr,
    rstd_ptr,
    dx_ptr,
    stride_gb,
    stride_gh,
    stride_gs,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_dxb,
    stride_dxs,
    stride_dxh,
    seq_len,
    num_heads,
    DIM: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    b = token // seq_len
    s = token % seq_len

    offs = tl.arange(0, BLOCK_DIM)
    valid = offs < DIM
    inv_dim = 1.0 / DIM
    dx_dtype = dx_ptr.dtype.element_ty

    g_tok_base = b * stride_gb + s * stride_gs
    x_tok_base = b * stride_xb + s * stride_xs
    dx_tok_base = b * stride_dxb + s * stride_dxs
    rstd_tok_base = token * num_heads

    h = 0
    while h < num_heads:
        h64 = tl.full((), 0, dtype=tl.int64) + h
        g_base = g_tok_base + h64 * stride_gh
        x_base = x_tok_base + h64 * stride_xh
        dy = tl.load(dy_ptr + g_base + offs, mask=valid, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rstd_tok_base + h64)
        n = tl.load(x_ptr + x_base + offs, mask=valid, other=0.0).to(tl.float32) * rstd
        dot = tl.sum(dy * n, axis=0) * inv_dim
        dx = (dy - n * dot) * rstd
        dx_base = dx_tok_base + h64 * stride_dxh
        tl.store(dx_ptr + dx_base + offs, dx.to(dx_dtype), mask=valid)
        h += 1


class _Gemma4QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        rot_half: int,
    ) -> torch.Tensor:
        batch, seq_len, num_heads, head_dim = _validate_head_inputs(x, cos, sin, rot_half, weight)
        x = _ensure_last_contiguous(x)
        weight = weight.contiguous()
        cos = _ensure_last_contiguous(cos).expand(batch, seq_len, head_dim)
        sin = _ensure_last_contiguous(sin).expand(batch, seq_len, head_dim)

        half = head_dim // 2
        block_half = triton.next_power_of_2(half)
        total_tokens = batch * seq_len

        out = torch.empty((batch, num_heads, seq_len, head_dim), device=x.device, dtype=x.dtype)
        rstd = torch.empty((total_tokens, num_heads), device=x.device, dtype=torch.float32)

        if total_tokens > 0 and num_heads > 0:
            with _device_ctx(x.device):
                _qk_norm_rope_fwd_kernel[(total_tokens,)](
                    x,
                    weight,
                    cos,
                    sin,
                    out,
                    rstd,
                    x.stride(0),
                    x.stride(1),
                    x.stride(2),
                    cos.stride(0),
                    cos.stride(1),
                    sin.stride(0),
                    sin.stride(1),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    seq_len,
                    num_heads,
                    eps,
                    HALF=half,
                    ROT_HALF=rot_half,
                    BLOCK_HALF=block_half,
                    NO_FMA_ASM=x.is_cuda,
                    num_warps=_rope_num_warps(block_half),
                )
        ctx.save_for_backward(x, weight, cos, sin, rstd)
        ctx.rot_half = rot_half
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, cos, sin, rstd = ctx.saved_tensors
        batch, seq_len, num_heads, head_dim = x.shape
        half = head_dim // 2
        block_half = triton.next_power_of_2(half)
        total_tokens = batch * seq_len

        dx = torch.empty((batch, seq_len, num_heads, head_dim), device=x.device, dtype=x.dtype)
        compute_dw = bool(ctx.needs_input_grad[1])
        if total_tokens == 0 or num_heads == 0:
            dw = torch.zeros_like(weight) if compute_dw else None
            return dx if ctx.needs_input_grad[0] else None, dw, None, None, None, None

        grad_out = _ensure_last_contiguous(grad_out)
        num_programs = min(total_tokens, _sm_count(x.device) * 16)
        partial_dw = (
            torch.empty((num_programs, head_dim), device=x.device, dtype=torch.float32)
            if compute_dw
            else torch.empty((1,), device=x.device, dtype=torch.float32)
        )

        with _device_ctx(x.device):
            _qk_norm_rope_bwd_kernel[(num_programs,)](
                grad_out,
                x,
                weight,
                cos,
                sin,
                rstd,
                dx,
                partial_dw,
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                x.stride(0),
                x.stride(1),
                x.stride(2),
                cos.stride(0),
                cos.stride(1),
                sin.stride(0),
                sin.stride(1),
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                total_tokens,
                seq_len,
                num_heads,
                num_programs,
                HALF=half,
                ROT_HALF=ctx.rot_half,
                BLOCK_HALF=block_half,
                COMPUTE_DW=compute_dw,
                num_warps=_rope_num_warps(block_half),
            )
        dw = partial_dw.sum(dim=0).to(weight.dtype) if compute_dw else None
        return dx if ctx.needs_input_grad[0] else None, dw, None, None, None, None


class _Gemma4KEqVNormRope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        raw_k: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        rot_half: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, num_heads, head_dim = _validate_head_inputs(raw_k, cos, sin, rot_half, k_weight)
        raw_k = _ensure_last_contiguous(raw_k)
        k_weight = k_weight.contiguous()
        cos = _ensure_last_contiguous(cos).expand(batch, seq_len, head_dim)
        sin = _ensure_last_contiguous(sin).expand(batch, seq_len, head_dim)

        half = head_dim // 2
        block_half = triton.next_power_of_2(half)
        total_tokens = batch * seq_len

        k_out = torch.empty((batch, num_heads, seq_len, head_dim), device=raw_k.device, dtype=raw_k.dtype)
        v_out = torch.empty((batch, num_heads, seq_len, head_dim), device=raw_k.device, dtype=raw_k.dtype)
        rstd = torch.empty((total_tokens, num_heads), device=raw_k.device, dtype=torch.float32)

        if total_tokens > 0 and num_heads > 0:
            with _device_ctx(raw_k.device):
                _keqv_norm_rope_fwd_kernel[(total_tokens,)](
                    raw_k,
                    k_weight,
                    cos,
                    sin,
                    k_out,
                    v_out,
                    rstd,
                    raw_k.stride(0),
                    raw_k.stride(1),
                    raw_k.stride(2),
                    cos.stride(0),
                    cos.stride(1),
                    sin.stride(0),
                    sin.stride(1),
                    k_out.stride(0),
                    k_out.stride(1),
                    k_out.stride(2),
                    seq_len,
                    num_heads,
                    eps,
                    HALF=half,
                    ROT_HALF=rot_half,
                    BLOCK_HALF=block_half,
                    NO_FMA_ASM=raw_k.is_cuda,
                    num_warps=_rope_num_warps(block_half),
                )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(raw_k, k_weight, cos, sin, rstd)
        ctx.rot_half = rot_half
        return k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        has_dk = grad_k is not None
        has_dv = grad_v is not None
        if not (has_dk or has_dv):
            return None, None, None, None, None, None

        raw_k, k_weight, cos, sin, rstd = ctx.saved_tensors
        batch, seq_len, num_heads, head_dim = raw_k.shape
        half = head_dim // 2
        block_half = triton.next_power_of_2(half)
        total_tokens = batch * seq_len

        dx = torch.empty((batch, seq_len, num_heads, head_dim), device=raw_k.device, dtype=raw_k.dtype)
        compute_dw = bool(ctx.needs_input_grad[1]) and has_dk
        if total_tokens == 0 or num_heads == 0:
            dw = torch.zeros_like(k_weight) if compute_dw else None
            return dx if ctx.needs_input_grad[0] else None, dw, None, None, None, None

        dummy = torch.empty((1,), device=raw_k.device, dtype=raw_k.dtype)
        gk_t = _ensure_last_contiguous(grad_k) if has_dk else dummy
        gv_t = _ensure_last_contiguous(grad_v) if has_dv else dummy

        num_programs = min(total_tokens, _sm_count(raw_k.device) * 16)
        partial_dw = (
            torch.empty((num_programs, head_dim), device=raw_k.device, dtype=torch.float32)
            if compute_dw
            else torch.empty((1,), device=raw_k.device, dtype=torch.float32)
        )

        with _device_ctx(raw_k.device):
            _keqv_norm_rope_bwd_kernel[(num_programs,)](
                gk_t,
                gv_t,
                raw_k,
                k_weight,
                cos,
                sin,
                rstd,
                dx,
                partial_dw,
                gk_t.stride(0) if has_dk else 0,
                gk_t.stride(1) if has_dk else 0,
                gk_t.stride(2) if has_dk else 0,
                gv_t.stride(0) if has_dv else 0,
                gv_t.stride(1) if has_dv else 0,
                gv_t.stride(2) if has_dv else 0,
                raw_k.stride(0),
                raw_k.stride(1),
                raw_k.stride(2),
                cos.stride(0),
                cos.stride(1),
                sin.stride(0),
                sin.stride(1),
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                total_tokens,
                seq_len,
                num_heads,
                num_programs,
                HALF=half,
                ROT_HALF=ctx.rot_half,
                BLOCK_HALF=block_half,
                HAS_DK=has_dk,
                HAS_DV=has_dv,
                COMPUTE_DW=compute_dw,
                num_warps=_rope_num_warps(block_half),
            )
        dw = partial_dw.sum(dim=0).to(k_weight.dtype) if compute_dw else None
        return dx if ctx.needs_input_grad[0] else None, dw, None, None, None, None


class _Gemma4VNormTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_v: torch.Tensor, eps: float) -> torch.Tensor:
        if raw_v.ndim != 4:
            raise ValueError(f"expected 4D [B, S, H, D] tensor, got shape {tuple(raw_v.shape)}")
        batch, seq_len, num_heads, head_dim = raw_v.shape
        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        raw_v = _ensure_last_contiguous(raw_v)
        block_dim = triton.next_power_of_2(head_dim)
        total_tokens = batch * seq_len

        out = torch.empty((batch, num_heads, seq_len, head_dim), device=raw_v.device, dtype=raw_v.dtype)
        rstd = torch.empty((total_tokens, num_heads), device=raw_v.device, dtype=torch.float32)

        if total_tokens > 0 and num_heads > 0:
            with _device_ctx(raw_v.device):
                _v_norm_transpose_fwd_kernel[(total_tokens,)](
                    raw_v,
                    out,
                    rstd,
                    raw_v.stride(0),
                    raw_v.stride(1),
                    raw_v.stride(2),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    seq_len,
                    num_heads,
                    eps,
                    DIM=head_dim,
                    BLOCK_DIM=block_dim,
                    num_warps=_rope_num_warps(block_dim),
                )
        ctx.save_for_backward(raw_v, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        raw_v, rstd = ctx.saved_tensors
        batch, seq_len, num_heads, head_dim = raw_v.shape
        block_dim = triton.next_power_of_2(head_dim)
        total_tokens = batch * seq_len

        dx = torch.empty((batch, seq_len, num_heads, head_dim), device=raw_v.device, dtype=raw_v.dtype)
        if total_tokens == 0 or num_heads == 0:
            return dx if ctx.needs_input_grad[0] else None, None

        grad_out = _ensure_last_contiguous(grad_out)

        with _device_ctx(raw_v.device):
            _v_norm_transpose_bwd_kernel[(total_tokens,)](
                grad_out,
                raw_v,
                rstd,
                dx,
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                raw_v.stride(0),
                raw_v.stride(1),
                raw_v.stride(2),
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                seq_len,
                num_heads,
                DIM=head_dim,
                BLOCK_DIM=block_dim,
                num_warps=_rope_num_warps(block_dim),
            )
        return dx if ctx.needs_input_grad[0] else None, None


def gemma4_qk_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    rot_half: int,
) -> torch.Tensor:
    """Fused Gemma-4 RMSNorm + proportional RoPE + ``[B, S, H, D] -> [B, H, S, D]`` transpose.

    Assumes HF's ``cat(freqs, freqs)`` layout (``cos[..., :half] == cos[..., half:]``) and unit-scaling proportional
    RoPE (``cos=1, sin=0`` past ``rot_half``), skipping ``cos``/``sin`` loads on unrotated lanes. ``cos`` and ``sin``
    must not require gradients.
    """
    return _Gemma4QKNormRope.apply(x, weight, cos, sin, eps, rot_half)


def gemma4_keqv_norm_rope(
    raw_k: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    rot_half: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Gemma-4 ``k_eq_v`` shared-KV kernel: single RMSNorm pass emitting transposed ``(K, V)``.

    Assumes HF's ``cat(freqs, freqs)`` layout and unit-scaling proportional RoPE (``cos``/``sin`` must not require
    gradients), skipping ``cos``/``sin`` loads past ``rot_half``.
    """
    return _Gemma4KEqVNormRope.apply(raw_k, k_weight, cos, sin, eps, rot_half)


def gemma4_v_norm_transpose(raw_v: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused weightless Gemma-4 ``v_norm`` + ``[B, S, H, D] -> [B, H, S, D]`` transpose."""
    return _Gemma4VNormTranspose.apply(raw_v, eps)


def warm_gemma4_rope_kernels(
    device: torch.device,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    specs: tuple[tuple[int, int, int, bool, float], ...],
    *,
    weight_requires_grad: bool = True,
) -> None:
    """Compile forward and backward Gemma-4 QK/V norm+RoPE kernels for each ``(num_heads, head_dim, rot_half, keqv, eps)``."""
    for num_heads, head_dim, rot_half, is_keqv, eps in specs:
        x = torch.zeros(1, 2, num_heads, head_dim, device=device, dtype=dtype, requires_grad=True)
        w = torch.ones(head_dim, device=device, dtype=weight_dtype, requires_grad=weight_requires_grad)
        cos = torch.ones(1, 2, head_dim, device=device, dtype=dtype)
        sin = torch.zeros(1, 2, head_dim, device=device, dtype=dtype)
        targets = [x, *([w] if weight_requires_grad else [])]
        if is_keqv:
            k_out, v_out = gemma4_keqv_norm_rope(x, w, cos, sin, eps, rot_half)
            torch.autograd.grad(k_out.sum() + v_out.sum(), targets)
        else:
            out = gemma4_qk_norm_rope(x, w, cos, sin, eps, rot_half)
            torch.autograd.grad(out.sum(), targets)
            v_out = gemma4_v_norm_transpose(x, eps)
            torch.autograd.grad(v_out.sum(), (x,))
