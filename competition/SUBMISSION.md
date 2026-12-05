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

At base (`db5cca3f`), FlexAttention ran per-row calls with rows under 129 tokens padded to 129, contiguous `q`/`k`/`v` copies, an eager sink epilogue, and atomic fp32 bias gradients. Static short convolutions wrapped `causal-conv1d` in eager fp32 glue; dynamic convolutions ran an eager 5D unfold; residuals, clipping, norms, gates, and the LM head ran eagerly. We replaced them with tiled TMA attention, fused Triton kernels for residuals, convolutions, clipping, norms, SwiGLU, and message gates (norms, concat, tanh, and mix), and split 16-aligned cuBLAS GEMMs plus Triton softcap-CE, cutting HBM traffic and launches.

### Differences from base

- Like base, each op computes in fp32 and casts once at its output, changing fp32 reduction order, transcendentals, and analytic backwards. Three intermediate bf16 roundings are removed: `LogScaledL2Clip`'s cast before log scaling, the attention-sink rescale of the rounded output where the sink folds into fp32 softmax, and attention backward's `Delta`, read from an fp32 output copy (`keep_fp32=True`).
- The LM head splits `lm_head` into two 16-aligned cuBLAS GEMMs, `[V_align, H]` plus a `<16`-row tail, into a padded-stride buffer. Non-fused calls return non-contiguous logits with a chunked backward, while fused softcap CE projects only supervised rows in chunks, runs overflow-safe `tanh`/`sech^2`, forms gradients during forward (`logits=None`, omitting `entropy`), and rounds `dX` once when loss grad scale is a power of two or twice otherwise, whereas base ran Liger CE on full fp32 logits.
- The static short convolution masks document-crossing taps in-kernel instead of running the full convolution and subtracting the cross-document taps; relative attention backward is deterministic and atomic-free.
- Load-time warm-ups precompile signatures at load, and `CachedTritonLauncher` dispatches those compiled binaries after guard checks, falling back to Triton's launcher on mismatch.

## Result

Measured at `8995727f` against `db5cca3f2f529557a50dc9c76d116469dfbbdb32` on 1× B300 over 25 steps with 1 warm-up and 3 interleaved repeats/side at seed 42: **3,478.6 to 11,124.6 tokens/s/GPU (3.1980×, +219.80%)** geomean across all 11 points. All 7 kit checks passed every repeat, with lower peak memory and launch-to-step-1 time at every point:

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

1× B300 GPU; ~0.8 min per warm launch on cached model and data; cold download not timed.

## What it builds on

nothing

## Limits

Applies to Inkling-2 CUDA bf16/fp16 training; CPU, KV-cache decode, and dynamic convs with `head_dim > 256` stay eager. Relative attention refuses fp64 (pin `attn_implementation: eager`) and caps `head_dim` at 128 in bf16/fp16 or 64 in fp32. Fused softcap CE requires a bias-free plain `nn.Linear` bf16 `lm_head`, Liger CE, labels, and no label smoothing, `logits_to_keep`, TP, CP, or PP; otherwise it uses aligned split logits. Short convs isolate `[1, N]` packed rows and refuse multi-row `B > 1` restarts.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
