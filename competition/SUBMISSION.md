# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: none
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/gemma4-compress

## What changed and why

At base (`db5cca3f`), Gemma 4 26B-A4B's `head_dim=512` global layers ran PyTorch's generic SM80 memory-efficient Cutlass backward. Its sliding layers, QK-norm/proportional-RoPE, MoE router, and logit head also ran unfused or unchunked paths. On Blackwell (`SM100`/`SM103`), we replaced global and sliding attention with TMA Triton kernels (`wide_head_attention.py` and `sliding_window_attention.py`). We also added CUDA Triton kernels for QK-norm/proportional-RoPE and atomic-free MoE routing (`gemma4_rope.py`, `gemma4_router.py`) and enabled chunked Liger fused linear cross-entropy.

### Differences from base

- **Blackwell TMA attention (`wide_head_attention.py`, `sliding_window_attention.py`):** computes online fp32 softmax, altering fp32 reduction order relative to Cutlass SM80 SDPA while keeping accuracy at or closer to fp64. Sliding-window backward is bitwise deterministic; wide-head backward accumulates with fp32 atomics (non-deterministic run to run), so Halo keeps it off under `use_deterministic_algorithms`. Host TMA descriptor creation binds the CUDA stream context defensively.
- **Fused QK-norm + proportional RoPE (`gemma4_rope.py`) and MoE router (`gemma4_router.py`):** fuses norm, rotary application, and router scaling/top-k without bf16 FMA contraction differences (`NO_FMA_ASM`) and removes backward atomics.
- **Liger FLCE (`gemma4` registration):** registers `gemma4` with fused linear cross-entropy in chunks of at most 2,048 tokens to avoid materializing full `[B, S, V]` logits; this changes CE rounding relative to base.

## Result

Pending official `compare.py` sweep on 2× B300 (`gemma4-26b-a4b-sft-ep2`) across all required row points including `16384x1`. Prior diagnostic on `8b75dd63` passed all checks except step-2 `loss_band` at `1024x16` (`step1_loss` and `loss_mean` passed; step 2 on this row moves with any bf16 rounding change and is covered by the Dec 5 FAQ exception).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 16384x1
```

2× B300 GPUs; runtime to be recorded from the official sweep.

## What it builds on

- `linkedin/Liger-Kernel` (BSD-2-Clause, https://github.com/linkedin/Liger-Kernel): `apply_liger_kernel_to_gemma4` chunked fused linear cross-entropy (chunks of at most 2,048 tokens).

## Limits

Wide-head (`head_dim=512`) and sliding-window TMA attention target Blackwell (`SM100`/`SM103`) bf16 causal training and fall back to base's sdpa path on Hopper (`SM90`), CPU, or unsupported shapes. Fused proportional RoPE and atomic-free router kernels run on both Hopper and Blackwell CUDA; at `1024x16`, step 2 on this row moves with any bf16 rounding change and can trip step-2 `loss_band` alone.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
