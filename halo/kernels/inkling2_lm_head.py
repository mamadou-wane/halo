"""Row-aligned linear projection and compacted, chunked fused softcap cross-entropy for Inkling 2's vocabulary head
(e.g. 200,058-row ``lm_head``): splits unaligned ``[V, H]`` into ``[V_align, H]`` + ``< 16``-row tail without mutating
``weight``, and avoids materializing the full ``[B, S, V]`` logits plane during training."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import CachedTritonLauncher

_ALIGN = 16
_WARPS_KW = {4: {"num_warps": 4}, 8: {"num_warps": 8}, 16: {"num_warps": 16}}
# Backward row chunk size: 2048 x 200048 bf16 = 0.76 GiB of staging.
_BWD_CHUNK_ROWS = 2048
# Fused softcap-CE staging target (~0.76 GiB -> 2048 rows at V=200058 bf16, matching _BWD_CHUNK_ROWS).
_FUSED_CE_CHUNK_BYTES = 800 * 1024 * 1024
_FUSED_CE_MIN_CHUNK_ROWS = 256
_FUSED_CE_MAX_CHUNK_ROWS = 4096
_FUSED_CE_MAX_BLOCK_SIZE = 16384
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Fused softcap CE folds 1/denom before backward's grad_loss; restrict to bf16 so fp16 + GradScaler cannot underflow.
FUSED_CE_DTYPES = (torch.bfloat16,)


def is_plain_2d_weight(weight: torch.Tensor, *, dtypes: tuple[torch.dtype, ...] = _SUPPORTED_DTYPES) -> bool:
    return (
        weight.dtype in dtypes
        and type(weight) in (torch.Tensor, nn.Parameter)
        and type(weight.data) is torch.Tensor
        and weight.ndim == 2
        and weight.is_contiguous()
    )


def _should_split_aligned(vocab: int, hidden: int) -> bool:
    return vocab > _ALIGN and vocab % _ALIGN != 0 and hidden % _ALIGN == 0


def _is_alignable_weight(weight: torch.Tensor) -> bool:
    return weight.is_cuda and is_plain_2d_weight(weight) and _should_split_aligned(*weight.shape)


def _matches_head_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    if torch.is_autocast_enabled("cuda"):
        return weight.dtype == torch.get_autocast_dtype("cuda")
    return hidden.dtype == weight.dtype


def _resolve_padded_vocab(vocab: int, hidden: int) -> tuple[bool, int, int]:
    split_aligned = _should_split_aligned(vocab, hidden)
    v_align = (vocab // _ALIGN) * _ALIGN if split_aligned else vocab
    v_pad = v_align + _ALIGN if split_aligned else vocab
    return split_aligned, v_align, v_pad


def _ce_block_size(vocab: int) -> int:
    return min(_FUSED_CE_MAX_BLOCK_SIZE, max(64, triton.next_power_of_2(vocab)))


def _ce_num_warps(block_size: int) -> int:
    if block_size <= 1024:
        return 4
    if block_size <= 4096:
        return 8
    return 16


def _softcap_ce_chunk_rows(v_pad: int, element_size: int) -> int:
    row_bytes = max(1, v_pad * element_size)
    rows = (_FUSED_CE_CHUNK_BYTES // row_bytes // 64) * 64
    return max(_FUSED_CE_MIN_CHUNK_ROWS, min(_FUSED_CE_MAX_CHUNK_ROWS, rows))


@triton.jit
def _tanh_and_sech2_fp32(z):
    """Overflow-safe fp32 ``(tanh(z), sech^2(z))`` avoiding cancellation near 0 and saturation."""
    az = tl.abs(z)
    is_small = az < 0.05
    e = tl.exp(-2.0 * az)
    inv_1pe = 1.0 / (1.0 + e)
    t_exp = tl.where(z >= 0.0, (1.0 - e) * inv_1pe, (e - 1.0) * inv_1pe)
    sech2_exp = 4.0 * e * inv_1pe * inv_1pe
    zs = tl.where(is_small, z, 0.0)
    zs2 = zs * zs
    t_small = zs * (1.0 - zs2 * (1.0 / 3.0 - zs2 * (2.0 / 15.0 - zs2 * (17.0 / 315.0))))
    sech2_small = 1.0 - t_small * t_small
    return tl.where(is_small, t_small, t_exp), tl.where(is_small, sech2_small, sech2_exp)


@triton.jit
def _tanh_fp32(z):
    t, _ = _tanh_and_sech2_fp32(z)
    return t


@triton.jit
def _softcap_ce_fwd_bwd_kernel(
    logits_ptr,
    row_stride,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    inv_denom_ptr,
    softcap,
    inv_softcap,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    RETURN_ACCURACY: tl.constexpr,
):
    """Per-row online softcap cross-entropy over compacted supervised rows (every target already verified in
    ``[0, n_cols)``) with optional in-place ``1 / denom``-normalized ``d_logits`` overwrite and argmax accuracy.

    Supports padded row stride (``row_stride >= n_cols``) so 16-aligned split GEMM tiles pass through with zero copy,
    and folds ``1 / denom`` in fp32 before casting ``d_logits`` to bf16 so ``dX`` rounds once whenever the incoming
    ``grad_loss`` is a power of two (non-power-of-two loss scales incur a second bf16 rounding in backward).
    """
    pid = tl.program_id(0)
    y = tl.load(targets_ptr + pid).to(tl.int64)
    row_ptr = logits_ptr + pid.to(tl.int64) * tl.cast(row_stride, tl.int64)

    m = -float("inf")
    d = 0.0
    best_val = -float("inf")
    best_idx = 0

    for start in tl.range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = softcap * _tanh_fp32(raw * inv_softcap) if HAS_SOFTCAP else raw
        x_masked = tl.where(mask, x, -float("inf"))
        tile_m = tl.max(x_masked, axis=0)
        new_m = tl.maximum(m, tile_m)
        d = tl.where(d == 0.0, 0.0, d * tl.exp(m - new_m)) + tl.sum(tl.exp(x_masked - new_m), axis=0)
        m = new_m
        if RETURN_ACCURACY:
            tile_idx = tl.min(tl.where(x_masked == tile_m, offs, n_cols), axis=0)
            better = tile_m > best_val
            best_val = tl.where(better, tile_m, best_val)
            best_idx = tl.where(better, tile_idx, best_idx)

    raw_y = tl.load(row_ptr + y).to(tl.float32)
    y_logit = softcap * _tanh_fp32(raw_y * inv_softcap) if HAS_SOFTCAP else raw_y

    lse = m + tl.log(d)
    tl.store(loss_ptr + pid, lse - y_logit)
    if RETURN_ACCURACY:
        tl.store(correct_ptr + pid, tl.where(best_idx == y, 1.0, 0.0))

    if WRITE_GRAD:
        inv_denom = tl.load(inv_denom_ptr).to(tl.float32)
        tl.debug_barrier()
        for start in tl.range(0, n_cols, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols
            raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                t, sech2 = _tanh_and_sech2_fp32(raw * inv_softcap)
                x = softcap * t
            else:
                x = raw
                sech2 = 1.0
            p = tl.exp(x - lse)
            dp = tl.where(offs == y, p - 1.0, p)
            grad = (dp * sech2 if HAS_SOFTCAP else dp) * inv_denom
            tl.store(row_ptr + offs, grad.to(logits_ptr.dtype.element_ty), mask=mask)


_launch_softcap_ce = CachedTritonLauncher(_softcap_ce_fwd_bwd_kernel)


class _FusedSoftcapCrossEntropy(torch.autograd.Function):
    """Compacted, 16-aligned, chunked fused softcap cross-entropy with exact ``num_items_in_batch`` normalization.

    Compacts out ``ignore_index`` rows before the head GEMM, reuses one padded-stride chunk buffer for forward GEMM,
    in-place normalized softcap CE gradient, and backward GEMMs, and skips ``dW`` completely when ``weight`` is frozen.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        shift_labels: torch.Tensor,
        softcap: float | None,
        ignore_index: int,
        num_items_in_batch: torch.Tensor | int | float | None,
        return_token_accuracy: bool,
        chunk_rows: int | None,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vocab, hidden_dim = weight.shape
        hidden_2d = hidden.reshape(-1, hidden_dim)
        flat_labels = shift_labels.reshape(-1)
        if flat_labels.device != hidden.device or flat_labels.dtype != torch.int64:
            flat_labels = flat_labels.to(device=hidden.device, dtype=torch.int64)

        idx = torch.nonzero(flat_labels != ignore_index, as_tuple=False).squeeze(-1)
        n_sup = idx.numel()
        all_supervised = n_sup == flat_labels.numel()

        if n_sup == 0:
            loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
            token_accuracy = torch.zeros((), device=hidden.device, dtype=torch.float32)
            ctx.mark_non_differentiable(token_accuracy)
            ctx.save_for_backward(None, None, None)
            ctx.zero_grad_shapes = (hidden.shape, weight.shape)
            ctx.x_shape = hidden.shape
            ctx.dtypes = (hidden.dtype, weight.dtype)
            ctx.device = hidden.device
            return loss, token_accuracy

        sup_labels = flat_labels if all_supervised else flat_labels.index_select(0, idx)
        min_target, max_target = torch.stack((sup_labels.min(), sup_labels.max())).tolist()
        if min_target < 0 or max_target >= vocab:
            raise IndexError(
                f"fused_softcap_cross_entropy target out of range [0, {vocab}): min={min_target}, max={max_target}"
            )

        if num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                denom = num_items_in_batch.to(device=hidden.device, dtype=torch.float32).reshape(())
            else:
                denom = torch.tensor(float(num_items_in_batch), device=hidden.device, dtype=torch.float32)
        else:
            denom = torch.tensor(float(n_sup), device=hidden.device, dtype=torch.float32)
        inv_denom = (1.0 / denom).reshape(1)

        need_dx = grad_enabled and ctx.needs_input_grad[0]
        need_dw = grad_enabled and ctx.needs_input_grad[1]
        write_grad = need_dx or need_dw

        split_aligned, v_align, v_pad = _resolve_padded_vocab(vocab, hidden_dim)
        default_chunk = _softcap_ce_chunk_rows(v_pad, weight.element_size())
        chunk = min(n_sup, chunk_rows if chunk_rows is not None else default_chunk)
        multi_chunk = n_sup > chunk

        logits_buf = torch.empty((chunk, v_pad), device=hidden.device, dtype=weight.dtype)
        loss_buf = torch.empty((chunk,), device=hidden.device, dtype=torch.float32)
        correct_buf = (
            torch.empty((chunk,), device=hidden.device, dtype=torch.float32) if return_token_accuracy else loss_buf
        )
        ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=hidden.device, dtype=torch.float32) if return_token_accuracy else None

        dx_sup = torch.empty((n_sup, hidden_dim), device=hidden.device, dtype=weight.dtype) if need_dx else None
        dw_acc = (
            torch.zeros(
                (vocab, hidden_dim),
                device=weight.device,
                dtype=torch.float32 if multi_chunk else weight.dtype,
            )
            if need_dw
            else None
        )

        w_main = weight[:v_align]
        w_tail = weight[v_align:]
        has_softcap = softcap is not None and softcap > 0.0
        softcap_val = float(softcap) if has_softcap else 0.0
        inv_softcap_val = (1.0 / softcap_val) if has_softcap else 0.0
        block_size = _ce_block_size(vocab)
        num_warps = _ce_num_warps(block_size)

        for start in range(0, n_sup, chunk):
            end = min(start + chunk, n_sup)
            rows = end - start
            if all_supervised:
                x_chunk = hidden_2d[start:end].contiguous()
            else:
                x_chunk = hidden_2d.index_select(0, idx[start:end])
            if x_chunk.dtype != weight.dtype:
                x_chunk = x_chunk.to(weight.dtype)
            y_chunk = sup_labels[start:end]

            if split_aligned:
                torch.mm(x_chunk, w_main.t(), out=logits_buf[:rows, :v_align])
                torch.mm(x_chunk, w_tail.t(), out=logits_buf[:rows, v_align:vocab])
            else:
                torch.mm(x_chunk, weight.t(), out=logits_buf[:rows, :vocab])

            _launch_softcap_ce(
                hidden.device.index or 0,
                (rows,),
                (weight.dtype, vocab, v_pad, block_size, has_softcap, write_grad, return_token_accuracy, num_warps),
                (
                    logits_buf,
                    v_pad,
                    y_chunk,
                    loss_buf,
                    correct_buf,
                    inv_denom,
                    softcap_val,
                    inv_softcap_val,
                    vocab,
                    block_size,
                    has_softcap,
                    write_grad,
                    return_token_accuracy,
                ),
                _WARPS_KW[num_warps],
            )
            ce_sum.add_(loss_buf[:rows].sum())
            if correct_sum is not None:
                correct_sum.add_(correct_buf[:rows].sum())

            if write_grad:
                if split_aligned:
                    # logits_buf row stride is v_pad (a multiple of 16), so g_main is directly 16-aligned.
                    g_main = logits_buf[:rows, :v_align]
                    g_tail = logits_buf[:rows, v_align:vocab].contiguous()
                    if need_dx:
                        assert dx_sup is not None
                        dx_tile = dx_sup[start:end]
                        torch.mm(g_tail, w_tail, out=dx_tile)
                        dx_tile.addmm_(g_main, w_main)
                    if need_dw:
                        assert dw_acc is not None
                        if not multi_chunk:
                            torch.mm(g_main.t(), x_chunk, out=dw_acc[:v_align])
                            torch.mm(g_tail.t(), x_chunk, out=dw_acc[v_align:])
                        else:
                            dw_acc[:v_align].add_(torch.mm(g_main.t(), x_chunk))
                            dw_acc[v_align:].add_(torch.mm(g_tail.t(), x_chunk))
                else:
                    g_full = logits_buf[:rows, :vocab]
                    if need_dx:
                        assert dx_sup is not None
                        torch.mm(g_full, weight, out=dx_sup[start:end])
                    if need_dw:
                        assert dw_acc is not None
                        if not multi_chunk:
                            torch.mm(g_full.t(), x_chunk, out=dw_acc)
                        else:
                            dw_acc.add_(torch.mm(g_full.t(), x_chunk))

        loss = ce_sum / denom
        token_accuracy = (
            correct_sum / float(n_sup)
            if correct_sum is not None
            else torch.zeros((), device=hidden.device, dtype=torch.float32)
        )
        ctx.save_for_backward(dx_sup, None if all_supervised else idx, dw_acc)
        ctx.mark_non_differentiable(token_accuracy)
        ctx.zero_grad_shapes = None
        ctx.x_shape = hidden.shape
        ctx.dtypes = (hidden.dtype, weight.dtype)
        ctx.device = hidden.device
        return loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        x_dtype, w_dtype = ctx.dtypes
        if ctx.zero_grad_shapes is not None:
            x_shape, w_shape = ctx.zero_grad_shapes
            dx = torch.zeros(x_shape, device=ctx.device, dtype=x_dtype) if ctx.needs_input_grad[0] else None
            dw = torch.zeros(w_shape, device=ctx.device, dtype=w_dtype) if ctx.needs_input_grad[1] else None
            return dx, dw, None, None, None, None, None, None, None

        dx_sup, idx, dw_acc = ctx.saved_tensors
        scale = grad_loss.float()

        if dx_sup is not None:
            scaled = (dx_sup.float() * scale).to(x_dtype)
            if idx is None:
                dx = scaled.view(ctx.x_shape)
            else:
                dx2d = torch.zeros((math.prod(ctx.x_shape[:-1]), ctx.x_shape[-1]), device=scaled.device, dtype=x_dtype)
                dx2d.index_copy_(0, idx, scaled)
                dx = dx2d.view(ctx.x_shape)
        else:
            dx = None

        dw = (dw_acc.float() * scale).to(w_dtype) if dw_acc is not None else None
        return dx, dw, None, None, None, None, None, None, None


def supports_fused_softcap_ce(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``(hidden, weight)`` can run the CUDA bf16 fused softcap cross-entropy path (fp16 heads route to
    ``_AlignedLinear`` so GradScaler's loss scale applies before fp16 casting)."""
    return (
        hidden.is_cuda
        and weight.is_cuda
        and is_plain_2d_weight(weight, dtypes=FUSED_CE_DTYPES)
        and _matches_head_dtype(hidden, weight)
    )


def fused_softcap_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    return_token_accuracy: bool = False,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compacted, 16-aligned, chunked bf16 fused softcap cross-entropy matching ``ForCausalLMLoss`` over
    ``softcap(lm_head(hidden_states).float())`` (single rounding into ``dX`` when ``grad_loss`` is a power of two)."""
    if weight.dtype not in FUSED_CE_DTYPES:
        raise ValueError(
            f"fused_softcap_cross_entropy supports {FUSED_CE_DTYPES} weights only, got {weight.dtype}; "
            "route fp16 heads through install_aligned_lm_head_forward so GradScaler cannot underflow."
        )
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    loss, token_accuracy = _FusedSoftcapCrossEntropy.apply(
        hidden_states,
        weight,
        shift_labels,
        softcap,
        int(ignore_index),
        num_items_in_batch,
        bool(return_token_accuracy),
        chunk_rows,
        torch.is_grad_enabled(),
    )
    return loss, token_accuracy if return_token_accuracy else None


def warm_softcap_ce_kernels(
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    hidden_size: int,
    has_softcap: bool,
) -> None:
    """Compile the fused softcap cross-entropy Triton kernel for train and eval so no rank compiles mid-step."""
    if dtype not in FUSED_CE_DTYPES:
        return
    block_size = _ce_block_size(vocab_size)
    num_warps = _ce_num_warps(block_size)
    _, _, v_pad = _resolve_padded_vocab(vocab_size, hidden_size)
    logits = torch.zeros((1, v_pad), device=device, dtype=dtype)
    targets = torch.zeros((1,), device=device, dtype=torch.int64)
    loss_buf = torch.empty((1,), device=device, dtype=torch.float32)
    acc_buf = torch.empty((1,), device=device, dtype=torch.float32)
    inv_denom = torch.ones((1,), device=device, dtype=torch.float32)
    softcap_val = 30.0 if has_softcap else 0.0
    inv_softcap_val = (1.0 / 30.0) if has_softcap else 0.0
    for write_grad in (True, False):
        _softcap_ce_fwd_bwd_kernel[(1,)](
            logits,
            v_pad,
            targets,
            loss_buf,
            acc_buf,
            inv_denom,
            softcap_val,
            inv_softcap_val,
            n_cols=vocab_size,
            BLOCK_SIZE=block_size,
            HAS_SOFTCAP=has_softcap,
            WRITE_GRAD=write_grad,
            RETURN_ACCURACY=True,
            num_warps=num_warps,
        )


def _padded_row_strides(lead_shape: tuple[int, ...], v_pad: int) -> tuple[int, ...]:
    strides = [1]
    stride = v_pad
    for dim in reversed(lead_shape):
        strides.append(stride)
        stride *= dim
    strides.reverse()
    return tuple(strides)


class _AlignedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        vocab, hidden = weight.shape
        _, v_align, v_pad = _resolve_padded_vocab(vocab, hidden)
        lead_shape = x.shape[:-1]
        n_rows = x.numel() // hidden

        x2d = x.reshape(n_rows, hidden).contiguous()
        if n_rows > 0:
            # Allocate a base tensor (not a view) with padded row stride so in-place ops under autograd stay valid.
            out = torch.empty_strided(
                (*lead_shape, vocab), _padded_row_strides(lead_shape, v_pad), device=x2d.device, dtype=x2d.dtype
            )
            out2d = out.view(n_rows, vocab)
            torch.mm(x2d, weight[:v_align].t(), out=out2d[:, :v_align])
            torch.mm(x2d, weight[v_align:].t(), out=out2d[:, v_align:])
        else:
            out = torch.empty((*lead_shape, vocab), device=x2d.device, dtype=x2d.dtype)

        ctx.save_for_backward(x2d if ctx.needs_input_grad[1] else None, weight)
        ctx.x_shape = x.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight = ctx.saved_tensors
        vocab, hidden = weight.shape
        _, v_align, _ = _resolve_padded_vocab(vocab, hidden)
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]

        g2d = grad_out.reshape(-1, vocab)
        assert _is_alignable_weight(weight) and g2d.dtype == weight.dtype
        n_rows = g2d.shape[0]
        multi_chunk = n_rows > _BWD_CHUNK_ROWS

        dx2d = torch.empty((n_rows, hidden), device=g2d.device, dtype=g2d.dtype) if need_dx else None
        dw_acc = (
            torch.zeros(
                (vocab, hidden),
                device=weight.device,
                dtype=torch.promote_types(weight.dtype, torch.float32) if multi_chunk else weight.dtype,
            )
            if need_dw
            else None
        )

        if n_rows > 0 and (need_dx or need_dw):
            w_main = weight[:v_align]
            w_tail = weight[v_align:]
            chunk = min(n_rows, _BWD_CHUNK_ROWS)
            g_buf = torch.empty((chunk, v_align), device=g2d.device, dtype=g2d.dtype)
            for start in range(0, n_rows, chunk):
                end = min(start + chunk, n_rows)
                rows = end - start
                g_main = g_buf[:rows]
                g_main.copy_(g2d[start:end, :v_align])
                g_tail = g2d[start:end, v_align:].contiguous()
                if need_dx:
                    assert dx2d is not None
                    # Write the small tail first, then accumulate the main GEMM in fp32 so dx rounds to bf16 once.
                    torch.mm(g_tail, w_tail, out=dx2d[start:end])
                    dx2d[start:end].addmm_(g_main, w_main)
                if need_dw:
                    assert dw_acc is not None and x2d is not None
                    x_tile = x2d[start:end]
                    if not multi_chunk:
                        torch.mm(g_main.t(), x_tile, out=dw_acc[:v_align])
                        torch.mm(g_tail.t(), x_tile, out=dw_acc[v_align:])
                    else:
                        dw_acc[:v_align].add_(torch.mm(g_main.t(), x_tile))
                        dw_acc[v_align:].add_(torch.mm(g_tail.t(), x_tile))

        dx = dx2d.view(ctx.x_shape) if dx2d is not None else None
        dw = dw_acc.to(weight.dtype) if dw_acc is not None and dw_acc.dtype != weight.dtype else dw_acc
        return dx, dw


def _aligned_linear_forward(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    weight = linear.weight
    if linear.bias is None and x.is_cuda and _is_alignable_weight(weight) and _matches_head_dtype(x, weight):
        x_in = x.to(weight.dtype) if x.dtype != weight.dtype else x
        return _AlignedLinear.apply(x_in, weight)
    return F.linear(x, weight, linear.bias)


def install_aligned_lm_head_forward(linear: nn.Linear | None) -> bool:
    """Bind an unaligned, bias-free CUDA ``nn.Linear`` instance forward to the 16-aligned split GEMM path without
    mutating ``weight`` or ``type(linear).forward``. Idempotent; returns True when armed."""
    if type(linear) is not nn.Linear or linear.bias is not None or not _is_alignable_weight(linear.weight):
        return False
    if not getattr(linear.forward, "_halo_aligned_lm_head", False):
        bound = functools.partial(_aligned_linear_forward, linear)
        bound._halo_aligned_lm_head = True
        linear.forward = bound
    return True
