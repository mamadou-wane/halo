"""Fused Triton ``ReLU^2`` activation (forward + backward) for Nemotron-H routed and shared MoE experts."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

_BLOCK_SIZE = 2048
_NUM_WARPS = 8


def uses_nemotron_relu2_kernel() -> bool:
    """Read per call so tests and A/Bs toggle without reinstalling patches."""
    return env_flag("HALO_NEMOTRON_RELU2_KERNEL", True)


def relu2_fallback_reason(x: torch.Tensor) -> str | None:
    """Return why ``fused_relu2`` cannot run on ``x``, or ``None`` when eligible."""
    if not x.is_cuda:
        return "input is not on CUDA"
    if x.dtype not in (torch.bfloat16, torch.float16):
        return f"unsupported dtype {x.dtype}"
    return None


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    ALIGNED_8: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if ALIGNED_8:
        # 2D [BLOCK_SIZE // 8, 8] with an unmasked inner-8 vector axis lets Triton prove uniform per-row predication
        # and emit 128-bit ld.global.v4.b32 / st.global.v4.b32 instead of scalar 2-byte bf16 loads/stores.
        n_rows = n_elements // 8
        row_offs = pid * (BLOCK_SIZE // 8) + tl.arange(0, BLOCK_SIZE // 8).to(tl.int64)
        row_mask = row_offs < n_rows
        offs = row_offs[:, None] * 8 + tl.arange(0, 8)[None, :]
        x = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0)
        xf = x.to(tl.float32)
        r = tl.maximum(xf, 0.0)
        y = (r * r).to(x.dtype)
        tl.store(y_ptr + offs, y, mask=row_mask[:, None])
    else:
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        r = tl.maximum(xf, 0.0)
        y = (r * r).to(x.dtype)
        tl.store(y_ptr + offs, y, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(
    x_ptr,
    dy_ptr,
    dx_ptr,
    n_elements,
    ALIGNED_8: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if ALIGNED_8:
        n_rows = n_elements // 8
        row_offs = pid * (BLOCK_SIZE // 8) + tl.arange(0, BLOCK_SIZE // 8).to(tl.int64)
        row_mask = row_offs < n_rows
        offs = row_offs[:, None] * 8 + tl.arange(0, 8)[None, :]
        x = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0)
        dy = tl.load(dy_ptr + offs, mask=row_mask[:, None], other=0.0)
        xf = x.to(tl.float32)
        dyf = dy.to(tl.float32)
        dx = tl.where(xf > 0.0, 2.0 * xf * dyf, 0.0).to(x.dtype)
        tl.store(dx_ptr + offs, dx, mask=row_mask[:, None])
    else:
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        dyf = dy.to(tl.float32)
        dx = tl.where(xf > 0.0, 2.0 * xf * dyf, 0.0).to(x.dtype)
        tl.store(dx_ptr + offs, dx, mask=mask)


def relu2_fwd(x: torch.Tensor) -> torch.Tensor:
    """Compute ``relu(x)^2`` in a single Triton pass (falls back to eager off CUDA or in fp32)."""
    if relu2_fallback_reason(x) is not None:
        return F.relu(x).pow(2)
    n = x.numel()
    if n == 0:
        return torch.empty_like(x)
    x_c = x if x.is_contiguous() else x.contiguous()
    y = torch.empty_like(x_c)
    aligned_8 = (n % 8 == 0) and (x_c.data_ptr() % 16 == 0) and (y.data_ptr() % 16 == 0)
    grid = (triton.cdiv(n, _BLOCK_SIZE),)
    _relu2_fwd_kernel[grid](x_c, y, n, ALIGNED_8=aligned_8, BLOCK_SIZE=_BLOCK_SIZE, num_warps=_NUM_WARPS)
    return y


def relu2_bwd(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Compute ``d/dx relu(x)^2 = where(x > 0, 2*x*dy, 0)`` in a single Triton pass."""
    if relu2_fallback_reason(x) is not None or not dy.is_cuda:
        xf = x.float()
        return torch.where(xf > 0.0, 2.0 * xf * dy.float(), 0.0).to(x.dtype)
    n = x.numel()
    if n == 0:
        return torch.empty_like(x)
    x_c = x if x.is_contiguous() else x.contiguous()
    dy_c = dy if dy.is_contiguous() else dy.contiguous()
    dx = torch.empty_like(x_c)
    aligned_8 = (
        (n % 8 == 0) and (x_c.data_ptr() % 16 == 0) and (dy_c.data_ptr() % 16 == 0) and (dx.data_ptr() % 16 == 0)
    )
    grid = (triton.cdiv(n, _BLOCK_SIZE),)
    _relu2_bwd_kernel[grid](x_c, dy_c, dx, n, ALIGNED_8=aligned_8, BLOCK_SIZE=_BLOCK_SIZE, num_warps=_NUM_WARPS)
    return dx


class _FusedReLU2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        ctx.save_for_backward(x_c)
        return relu2_fwd(x_c)

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> torch.Tensor:
        (x_c,) = ctx.saved_tensors
        return relu2_bwd(x_c, dy)


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Autograd-enabled fused ``ReLU^2`` saving only ``x`` (one tensor instead of two + fp32 intermediates)."""
    if relu2_fallback_reason(x) is not None:
        return F.relu(x).pow(2)
    return _FusedReLU2Function.apply(x)


def warm_nemotron_relu2_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Precompile aligned and unaligned ``relu2`` forward and backward binaries for ``(device, dtype)``."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return
    for n in (16, 17):
        x = torch.zeros(n, device=device, dtype=dtype)
        relu2_fwd(x)
        relu2_bwd(x, x)
