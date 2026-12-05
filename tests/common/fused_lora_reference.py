"""Shared Philox4x32-10 dropout mask reference for CPU (interpreted) and GPU fused LoRA parity tests."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fused_lora import _BLOCK, _U32_SCALE, _p4x_thresh, _philox4x_u32


@triton.jit
def _philox_mask_kernel(out_ptr, n_elems, p_thresh_f32, inv_keep, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    base = pid * (4 * BLOCK)
    r0, r1, r2, r3 = _philox4x_u32(seed, pid, lane, BLOCK)
    t = _p4x_thresh(p_thresh_f32)
    o0, o1, o2, o3 = base + lane, base + BLOCK + lane, base + 2 * BLOCK + lane, base + 3 * BLOCK + lane
    tl.store(out_ptr + o0, tl.where(r0.to(tl.uint32) >= t, inv_keep, 0.0), mask=o0 < n_elems)
    tl.store(out_ptr + o1, tl.where(r1.to(tl.uint32) >= t, inv_keep, 0.0), mask=o1 < n_elems)
    tl.store(out_ptr + o2, tl.where(r2.to(tl.uint32) >= t, inv_keep, 0.0), mask=o2 < n_elems)
    tl.store(out_ptr + o3, tl.where(r3.to(tl.uint32) >= t, inv_keep, 0.0), mask=o3 < n_elems)


def philox_dropout_mask(
    M: int, K: int, p: float, seed: int, device: torch.device | str = "cpu", *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    n = M * K
    m = torch.empty(n, device=device, dtype=torch.float32)
    _philox_mask_kernel[(triton.cdiv(n, 4 * _BLOCK),)](
        m, n, float(p * _U32_SCALE), float(1.0 / (1.0 - p)), seed, BLOCK=_BLOCK
    )
    if n >= 10000:
        drop_rate = float((m == 0).float().mean().item())
        assert abs(drop_rate - p) < 0.005, f"drop_rate={drop_rate}"
    return m.view(M, K).to(dtype)
