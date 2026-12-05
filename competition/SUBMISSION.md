# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: work

## What changed and why

Stock Halo trains Inkling-2 with FlexAttention on relative-bias/sink attention and eager PyTorch ops for attention residuals, short and dynamic causal convolutions, L2 clipping, unweighted RMSNorm, output gates, softcapped SwiGLU, and an unaligned 200,058-row softcapped LM head, leaving TensorCore GEMMs as a small share of step time and materializing large intermediate activations. We replaced these CUDA hot paths with dedicated Triton kernels in `halo/kernels/relative_attention.py`, `halo/kernels/inkling2_residuals.py`, `halo/kernels/inkling2_conv.py`, `halo/kernels/inkling2_norms.py`, `halo/kernels/fused_glu.py`, `halo/kernels/inkling2_lm_head.py`, and `halo/kernels/triton_launch.py`, wired via `halo/models/families/inkling2.py`, `halo/models/attention/inkling2_relative_flex.py`, and `halo/distributed/expert_parallel/families/inkling2.py`. Together they eliminate `[q_len, kv_len]` attention score planes, stacked `[B, T, K, H]` residual buffers, transposed 5D convolution unfolds, `[B, S, V]` logits materialization, and per-launch Triton Python binder overhead, with all kernels pre-warmed at model load.

## Result

Measured at `8995727f` against `db5cca3f2f529557a50dc9c76d116469dfbbdb32` on 1× B300 (`inkling2-mini-sft-lora-1gpu`, `thinkingmachines/Inkling-2-Mini`, 25 steps, 1 discarded warm-up launch + 3 interleaved repeats per side, seed 42): **3,478.6 → 11,124.6 tokens/s/GPU (3.1980×, +219.80%)** geometric mean across all 11 points both sides fit, with all 7 kit checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passing on every repeat and lower peak memory and launch-to-step-1 time at every point:

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak mem base/head (GiB) |
|---|---:|---:|---:|
| seq 1k, batch 1 | 2,019.3 | 3,063.8 | 53.6 / 50.9 |
| seq 1k, largest batch (32) | 3,369.1 | 15,469.8 | 189.0 / 101.5 |
| seq 2k, batch 1 | 3,382.9 | 6,185.9 | 58.0 / 52.5 |
| seq 2k, largest batch (16) | 3,814.4 | 15,152.5 | 189.0 / 101.5 |
| seq 4k, batch 1 | 3,900.3 | 10,853.0 | 66.7 / 55.7 |
| seq 4k, largest batch (12) | 3,885.8 | 14,979.9 | 258.9 / 127.6 |
| seq 8k, batch 1 | 3,930.5 | 13,130.8 | 84.2 / 62.3 |
| seq 8k, largest batch (6) | 3,911.6 | 14,589.1 | 258.9 / 127.6 |
| seq 16k, batch 1 | 3,700.8 | 13,359.3 | 119.1 / 75.3 |
| seq 16k, largest batch (3) | 3,689.6 | 13,844.4 | 258.9 / 127.6 |
| seq 32k, batch 1 (= largest batch 1) | 3,231.1 | 12,619.9 | 189.0 / 101.5 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

1× B300 GPU; ~3 minutes (including cold model download and data build).

## What it builds on

nothing

## Limits

Applies to Inkling-2 CUDA bf16/fp16 training paths; CPU, fp64, KV-cache single-token decode, and dynamic convolutions with `head_dim > 256` keep eager PyTorch. Fused softcap CE requires a bias-free plain `nn.Linear` bf16 `lm_head` with Liger CE enabled, labels present, and no label smoothing, `logits_to_keep`, TP, CP, or PP (falling back to aligned split logits otherwise); relative attention caps `head_dim` at 64; short convolutions isolate packed `[1, N]` rows and refuse multi-row `B > 1` mid-row `position_ids` restarts.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
