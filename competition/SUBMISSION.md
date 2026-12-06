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

At base (`db5cca3f`), Gemma 4 26B-A4B's `sdpa_flex_sliding` path ran sliding layers with `head_dim=256` on compiled FlexAttention past the 1,024-token window and on memory-efficient SDPA with a dense mask at it. Its `head_dim=512` global layers ran matmul attention with an fp32 softmax while saved scores fit 2 GiB per layer (`1024x1`, `1024x16`, `2048x1`, `4096x1`). Past 2 GiB (`2048x8`, `4096x5`, `8192`, `16384x1`), global layers fell back to PyTorch's SM80 Cutlass memory-efficient SDPA. QK-norm/proportional-RoPE, the MoE router, and the logit head also ran unfused or unchunked paths. On Blackwell (`SM100`/`SM103`), we replaced global and sliding attention with TMA Triton kernels (`wide_head_attention.py`, `sliding_window_attention.py`). We also added CUDA Triton kernels for QK-norm/proportional-RoPE and atomic-free MoE routing (`gemma4_rope.py`, `gemma4_router.py`) and enabled chunked Liger fused linear cross-entropy.

### Differences from base

- **Blackwell TMA attention (`wide_head_attention.py`, `sliding_window_attention.py`):** computes online fp32 softmax, which changes fp32 reduction order relative to base's matmul attention for global scores up to 2 GiB, memory-efficient SDPA for global past 2 GiB and sliding up to 1,024 tokens, and compiled FlexAttention for sliding past 1,024 tokens. Accuracy stays at or below memory-efficient SDPA's error against fp64. Sliding-window backward is bitwise deterministic; wide-head backward accumulates with fp32 atomics, so Halo keeps it off under `use_deterministic_algorithms`. Host TMA descriptor creation binds the CUDA stream context defensively.
- **Fused QK-norm + proportional RoPE (`gemma4_rope.py`) and MoE router (`gemma4_router.py`):** fuses norm, rotary application, and router scaling/top-k without bf16 FMA contraction differences (`NO_FMA_ASM`) and removes backward atomics.
- **Liger FLCE (`gemma4` registration):** registers `gemma4` with fused linear cross-entropy in chunks of at most 2,048 tokens to avoid materializing full `[B, S, V]` logits; this changes CE rounding relative to base.

## Result

Pending official `compare.py` sweep on 2× B300 (`gemma4-26b-a4b-sft-ep2`) across all required row points including `16384x1`. Prior diagnostic on `8b75dd63` passed all checks except step-2 `loss_band` at `1024x16`, while `step1_loss` and `loss_mean` passed. Step 2 is the first loss shaped by an update. Base's `AdamWBF16` lands this row's `1e-5` update only through stochastic rounding because one step moves most bf16 weights by less than half a bf16 step (White Circle, "How we made Gemma 4 training 1.7x faster"). Injecting `1.3e-3` attention-output noise into unmodified base trips step-2 `loss_band` in 4 of 4 noise arms (3 seeds) at `1024x16`, which is covered by the Dec 5 FAQ exception.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 16384x1
```

2× B300 GPUs; runtime to be recorded from the official sweep.

## What it builds on

- `linkedin/Liger-Kernel` (BSD-2-Clause, https://github.com/linkedin/Liger-Kernel): `apply_liger_kernel_to_gemma4` chunked fused linear cross-entropy (chunks of at most 2,048 tokens).

## Limits

Wide-head `head_dim=512` and sliding-window TMA attention target Blackwell `SM100`/`SM103` bf16 causal training. They fall back to base's `sdpa_flex_sliding` dispatch (matmul attention, FlexAttention, or memory-efficient SDPA) on Hopper `SM90`, on masked or packed global rows, on sliding rows that are not one unpadded causal window, under `use_deterministic_algorithms` for wide-head only, or with `HALO_WIDE_HEAD_ATTN=0` or `HALO_SLIDING_WINDOW_ATTN=0`. Fused proportional RoPE and atomic-free router kernels run on both Hopper and Blackwell CUDA. At `1024x16`, stochastic rounding in base's `AdamWBF16` causes any bf16 rounding change to move step-2 loss and can trip step-2 `loss_band` alone.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
