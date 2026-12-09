# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: sft-step-time
- Reference row: inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: work

## What changed and why

At base `db5cca3f`, FlexAttention ran one call per batch row, padded rows under 129 tokens to 129, copied `q`, `k`, and `v` contiguous, applied sinks eagerly, and accumulated relative-bias gradients via atomic fp32 buffers. Short convolutions wrapped `causal-conv1d` in eager fp32 glue; dynamic convolutions ran eager 5D `unfold`. Residuals, message gates, clipping, norms, and output gates ran eagerly. The unaligned `200,058`-row head built full fp32 logits, and all 48 decoder-layer passes recomputed during backward despite free VRAM on B300.

We replaced these paths with tiled TMA relative-bias/sink attention featuring SM103 long full-attention tiles and an atomic-free two-kernel backward. We added single-kernel attention residuals, fused message-mix-RMSNorm, streaming short and dynamic convolutions with fused residual add and cast, L2 clip, RMSNorm, output gates, softcapped SwiGLU, and a `grouped_mm` frozen-weight save fix. We also added a fused `tf32x3` sigmoid MoE router, sync-free DeepGEMM FP8 frozen MoE experts, packed frozen attention linears with LoRA `addmm_`, compacted 16-aligned split cuBLAS plus Triton softcap CE, single-GPU CUDA graphs up to `B * S <= 8192`, and memory-budgeted per-pass selective gradient checkpointing with compact-bias recompute.

### Differences from base

- **Fused Triton kernels and LM head:** Ops compute in fp32 and cast once at output, changing fp32 reduction order, transcendentals such as `tanh.approx.f32`, and analytic backwards. Three intermediate bf16 roundings are removed: `LogScaledL2Clip`, the attention-sink rescale now folded into fp32 softmax, and fp32 attention `Delta`. Fused softcap CE compacts supervised rows, runs chunked 16-aligned GEMMs plus Triton `tanh`/`sech^2` CE, forms gradients during forward with `logits=None` and no `entropy`, and rounds `dX` once when loss grad scale is a power of two or twice otherwise.
- **FP8 frozen MoE experts:** Quantizes frozen expert weights to block-scaled FP8 with `1x128` UE8M0 scales and runs DeepGEMM grouped FP8 GEMMs on SM100+ GPUs with at least 220 GiB VRAM. This adds roughly 24 GiB of weight cache on B300, falls back to BF16 on smaller or older GPUs, and disables via `HALO_INKLING2_FROZEN_FP8_MOE=0`.
- **Per-pass selective checkpointing and compact-bias recompute:** On single-GPU training with all decoder layers checkpointed, step 0 calibrates under full checkpointing. Step 1 reads live free VRAM via `torch.cuda.mem_get_info` and stops recomputing the highest FLOPs-per-byte passes, taking full-attention and non-message passes first, within a GPU reserve ceiling and a large-point base-peak ceiling for `T >= 24,576`. Uncheckpointed passes recompute `bias = rel_states @ rel_proj` in backward instead of keeping the `48 KiB/tok` bias tensor. On B300 this skips recompute on `48/48` passes at `1k` to `8k`, `32/48` at `16k x 1`, and `6` to `7/48` at `32k` and `49k` tokens per step. Peak memory rises above base on the five points of `1k` to `16k` tokens per step (`+36.3` to `+75.9 GiB`, within the `267.7 GiB` B300) and stays `24.5` to `70.2 GiB` below base on the six points of `32k` and `49k` tokens per step. Tight free VRAM or any `torch.OutOfMemoryError` automatically and permanently falls back to full `48/48` checkpointing. Disable via `HALO_INKLING2_PER_PASS_GC=0` and `HALO_INKLING2_RECOMPUTE_BIAS=0`.

## Result

Measured at `f43efea9` against `db5cca3f2f529557a50dc9c76d116469dfbbdb32` on 1x B300 over 25 steps, 1 discarded warm-up, and 3 interleaved repeats per side at seed 42: **3,388.3 to 17,313.5 tokens/s/GPU, a 5.1097x or +410.97% geometric mean across all 11 points.** Earlier runs measured `3.1980x` at `8995727f` and `4.9662x` over `10/11` points at `23947066`. All 7 kit checks passed on every repeat, `11/11` points fell outside noise, `240/240` stepped parameters matched base, and every large point stayed below base memory:

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak mem base/head (GiB) |
|---|---:|---:|---:|
| seq 1k, batch 1 | 1,637.3 | 8,901.7 | 53.6 / 89.9 |
| seq 1k, largest batch (32) | 3,370.9 | 20,408.8 | 189.0 / 164.5 |
| seq 2k, batch 1 | 3,139.7 | 13,694.2 | 58.0 / 99.9 |
| seq 2k, largest batch (16) | 3,820.4 | 19,892.4 | 189.0 / 164.5 |
| seq 4k, batch 1 | 3,836.2 | 18,030.1 | 66.7 / 120.0 |
| seq 4k, largest batch (12) | 3,894.0 | 19,473.9 | 258.9 / 188.7 |
| seq 8k, batch 1 | 3,926.2 | 20,841.1 | 84.2 / 160.1 |
| seq 8k, largest batch (6) | 3,921.5 | 18,956.7 | 258.9 / 188.7 |
| seq 16k, batch 1 | 3,706.2 | 19,856.7 | 119.1 / 186.1 |
| seq 16k, largest batch (3) | 3,698.1 | 18,190.9 | 258.9 / 191.8 |
| seq 32k, batch 1 (= largest batch 1) | 3,238.7 | 16,897.0 | 189.0 / 159.3 |

Trajectories are not submitted.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

1x B300 GPU; about 0.6 min per warm head launch and 1.8 min base on cached model and data; cold download not timed.

## What it builds on

nothing

## Limits

Applies to Inkling-2 CUDA bf16/fp16 training; CPU, KV-cache decode, and dynamic convs with `head_dim > 256` stay eager. FP8 frozen MoE activates only on SM100+ GPUs with at least 220 GiB VRAM and plain frozen experts. Per-pass selective checkpointing runs only on single-GPU training with all decoder layers checkpointed, never overrides explicit `every_n_layers > 1` or `gradient_checkpointing=False`, and falls back to full checkpointing on low VRAM or OOM. Relative attention rejects fp64 and caps `head_dim` at 128 in bf16/fp16 or 64 in fp32. Fused softcap CE requires a bias-free plain `nn.Linear` bf16 `lm_head`, Liger CE, labels, and no label smoothing, `logits_to_keep`, TP, CP, or PP. Short convs isolate `[1, N]` packed rows and reject multi-row `B > 1` restarts.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
