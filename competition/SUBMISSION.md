# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/gemma4-compress

## What changed and why

At base (`db5cca3f`), Gemma 4 26B-A4B ran `head_dim=256` sliding layers (1,024-token window) on dense-mask SDPA or compiled FlexAttention, `head_dim=512` global layers on matmul attention up to 2 GiB and Cutlass memory-efficient SDPA past 2 GiB, and unfused QK-norm/RoPE, router, and logit CE. On Blackwell (`SM100`/`SM103`), we replaced global and sliding attention with TMA Triton kernels (`wide_head_attention.py`, `sliding_window_attention.py`), added CUDA Triton QK-norm/proportional-RoPE and atomic-free router kernels (`gemma4_rope.py`, `gemma4_router.py`), and enabled chunked Liger FLCE.

### Differences from base

- **TMA attention:** online fp32 softmax (at or below memory-efficient SDPA's fp64 error); sliding backward is bitwise deterministic, wide-head backward uses fp32 atomics (off under `use_deterministic_algorithms`).
- **Fused RoPE and router:** no bf16 FMA contraction differences (`NO_FMA_ASM`); atomic-free backward.
- **Liger FLCE:** chunks of at most 2,048 tokens avoid full `[B, S, V]` logits, changing CE rounding.

## Result

2× B300 against `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (25 steps, 1 warm-up, 3 repeats/side, seed 42): **10,130.5 to 16,571.6 tokens/s/GPU (1.6358×, +63.58%)** geomean over all 9 fitting points (seq 32k OOM both sides), 9/9 outside noise, lower peak VRAM at every point, and 6/9 passing all 7 checks. Measured at `701eea19`; `halo/`, `tests/`, and `agent-docs/` are byte-identical (`competition/` only).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak mem base/head (GiB) |
|---|---:|---:|---:|
| seq 1k, batch 1 | 4,193.8 | 4,806.5 | 101.8 / 100.5 |
| seq 1k, largest batch (16) | 16,525.8 | 27,381.1 | 231.0 / 188.8 |
| seq 2k, batch 1 | 7,710.1 | 9,230.1 | 101.9 / 100.5 |
| seq 2k, largest batch (8) | 16,853.5 | 26,064.8 | 225.1 / 188.9 |
| seq 4k, batch 1 | 11,517.3 | 14,939.4 | 122.0 / 107.6 |
| seq 4k, largest batch (5) | 10,956.2 | 25,437.8 | 261.9 / 216.0 |
| seq 8k, batch 1 | 10,392.6 | 18,923.5 | 151.6 / 134.8 |
| seq 8k, largest batch (2) | 11,633.5 | 22,267.6 | 225.1 / 189.0 |
| seq 16k, batch 1 (= largest batch 1) | 8,179.2 | 18,589.0 | 225.2 / 188.9 |

### Note on the step-2 loss and step-1 gradient checks

- Step 2 alone sits outside `loss_band` at `1024x16` (`2.3531 / 2.3517 / 2.3481` vs `[2.4357, 2.6953]`), `2048x1` (`2.2056 / 2.1996 / 2.2139` vs `[2.2699, 2.5097]`), and `16384x1` (`1.9862 / 1.9888 / 1.9853` vs `[1.6932, 1.8738]`), with zero failures on steps `3..25`. Step 2 follows the first `AdamWBF16` update (both sides); shifts are systematic across all 9 points, with means `0.009` to `0.214` apart, `1.7` to `59×` the wider side's repeat range (`0.0034` to `0.0144`). Separately, injecting `1.3e-3` attention-output noise into unmodified base moved step 2 by `-6.2%` to `-9.3%` at `1024x16` (4 of 4 arms outside band; head `-8.4%`).
- At `2048x1`, `loss_mean` (`1.11442` vs `1.12892`, `-0.01450` vs `0.01351`) misses by `0.00099`; step 2 alone (`2.20639` vs `2.38974`) contributes `-0.00764`. In our re-evaluation over steps `3..25` with the kit's `check_loss_mean`, `2048x1` is `-0.00716` vs `0.01399` (`1.06695` vs `1.07410`), and all 9 pass (at most `51.2%` of allowance).
- Printed (unjudged) step-1 grad norms have head/base medians `22,602 / 569` (`16384x1`), `678 / 348` (`8192x2`), and `357 / 1,201` (`1024x16`). At `16384x1`, disabling any one of the four kernels gives `477` to `1,074`, so it needs all four (`competition/artifacts/opt-gemma-16k-grad-bisect.json`). On rank 1 layers 8 and 7 (`15×` growth/layer), a plain-PyTorch fp64 re-implementation on the run's inputs matches the run's backward within `1.4%` and `0.7%` vs `1.1%` and `1.5%` for bf16 (`competition/artifacts/opt-gemma-16k-grad-fp64-proof.json`, `competition/artifacts/opt_gemma_l07_l08_fp64_proof.py`; per-param bounds in `submission.yaml`). Head's `16384x1` step-1 norm repeats 3 of 3 (`22,290` to `22,610`), while both sides show single-repeat spikes after step 1 (base `8192x2` repeat 2: `6,890` at step 2 vs `36.0 / 36.6`, step-3 loss `1.724` vs `1.374`; head `8192x1` repeat 1: `8,005` at step 10). What sets head's step 2 at `16384x1` (`0.203` above base) is not established.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 16384x1
```

2× B300 GPUs; ~1.3 min (head) / ~1.8 min (base) per warm launch on cached model/data; cold download not timed.

## What it builds on

- `linkedin/Liger-Kernel` (BSD-2-Clause, https://github.com/linkedin/Liger-Kernel): `apply_liger_kernel_to_gemma4` chunked FLCE (at most 2,048 tokens).

## Limits

TMA attention targets Blackwell `SM100`/`SM103` bf16 causal training and falls back to `sdpa_flex_sliding` on Hopper `SM90`, masked/packed global rows, non-causal/padded sliding rows, under `use_deterministic_algorithms` (wide-head), or `HALO_WIDE_HEAD_ATTN=0` / `HALO_SLIDING_WINDOW_ATTN=0`. Fused RoPE/router run on Hopper and Blackwell CUDA. Under Liger FLCE, an empty-supervised micro-batch logs `mean_token_accuracy` as `NaN` in Halo's `sft.py` (loss/grads stay finite). See the note above for step-2 loss behavior and printed step-1 grad norms.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
