"""Row-aligned linear projection for unaligned vocabulary heads (e.g. Inkling 2's 200,058-row ``lm_head``): splits
``[V, H]`` into the leading 16-aligned ``[V_align, H]`` block and the ``< 16``-row tail without mutating ``weight``,
keeping ``type(linear).forward`` intact and returning a non-view base tensor."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

_ALIGN = 16
# Backward row chunk size: 2048 x 200048 bf16 = 0.76 GiB of staging.
_BWD_CHUNK_ROWS = 2048
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


def _is_alignable_weight(weight: torch.Tensor) -> bool:
    return (
        weight.is_cuda
        and weight.dtype in _SUPPORTED_DTYPES
        and type(weight) in (torch.Tensor, nn.Parameter)
        and type(weight.data) is torch.Tensor
        and weight.ndim == 2
        and weight.is_contiguous()
        and weight.shape[0] > _ALIGN
        and weight.shape[0] % _ALIGN != 0
        and weight.shape[1] % _ALIGN == 0
    )


def _padded_row_strides(lead_shape: tuple[int, ...], v_pad: int) -> tuple[int, ...]:
    strides = [1]
    stride = v_pad
    for dim in reversed(lead_shape):
        strides.append(stride)
        stride *= max(dim, 1)
    strides.reverse()
    return tuple(strides)


class _AlignedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        vocab, hidden = weight.shape
        v_align = (vocab // _ALIGN) * _ALIGN
        v_pad = v_align + _ALIGN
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
        v_align = (vocab // _ALIGN) * _ALIGN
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
    if linear.bias is None and x.is_cuda and _is_alignable_weight(weight):
        if torch.is_autocast_enabled("cuda"):
            dtype_ok = weight.dtype == torch.get_autocast_dtype("cuda")
            x_in = x.to(weight.dtype) if dtype_ok else x
        else:
            dtype_ok = x.dtype == weight.dtype
            x_in = x
        if dtype_ok:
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
