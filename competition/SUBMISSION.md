# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/opt-nemotron-mamba2

## What changed and why

Stock Halo trains `nemotron-3.5-lightning-offline-grpo-ep8` (EP=8 full fine-tune, `6144x8`, chunked log-probs) on padded `[B=8, L]` micro-batches under SDPA, eager fp32 PyTorch Mamba-2 chunk scans with host-syncing document loops, eager grouped gated RMSNorm, unfused MoE `ReLU^2`, single-tensor Hopper `AdamWBF16` launches, per-parameter replicated EP gradient all-reduces, and sequential shared-expert MLPs. We keep the training math unchanged and replace each bottleneck end to end:

- **Packed offline GRPO + Hopper FlashAttention-3 (`G1` + `FA3`):** `halo/entrypoints/model_setup.py` allows Hopper `flash_attention_3` on packed offline GRPO rows (leaving SFT and non-packed rows untouched), and `halo/trainers/grpo/offline/trainer.py` enables flattened varlen `_packed_logps` micro-batch scoring (`HALO_OFFLINE_GRPO_PACK`, default on) with load-time kernel warm-up, removing ~2-3× batch padding across all 23 Mamba-2, 6 attention, and 23 MoE layers while isolating documents identically (`test_family_packing_isolation --family nemotron_h --attn flash_attention_3`: 7/7 pass, `0.000e+00` drift).
- **Fused Triton Mamba-2 SSD & grouped gated RMSNorm:** 14 atomic-free zero-spill Triton kernels in `halo/kernels/mamba2_ssd.py`, wired in `halo/models/families/nemotron_h.py` (`HALO_NEMOTRON_MAMBA_KERNELS`, default on) with RNG-isolated warm-ups (`halo/models/kernel_warmups.py`). Hybrid exact native-dtype `C @ B^T` + TF32 fp32-operand intermediate contractions, native canonical `seq_idx`, double-float `(da_hi, da_lo)` decays, subtraction-free folded `dA`, and SM10x-only `maxnreg` caps (0 spills verified on H200 SM90, B300 SM103 22/22, RTX PRO 6000 SM120, and offline `ptxas` 12.9-13.3).
- **Fused Triton `ReLU^2` (`C6`) & strict memory-bounded SAC (`C3`):** `halo/kernels/nemotron_relu2.py` fuses `relu(x)^2` fwd/bwd for routed and shared MoE experts (bitwise `torch.equal` on H200, 0 spills SM90/SM103); `halo/models/families/nemotron_h.py` saves FA3 `O+LSE` (cutting FA3 calls 2→1, bit-exact fwd) and shared-MLP `z` under reentrant checkpointing while keeping peak VRAM strictly below base.
- **Multi-tensor Hopper `AdamWBF16` (`C1`), coalesced EP grad sync (`C5`), and shared-expert overlap (`C7`):** enables multi-tensor `AdamWBF16` launches (up to 256 params/launch on Hopper, bitwise `torch.equal`), coalesces replicated EP param grad hooks into pipelined buckets (`HALO_EP_BUCKETED_GRAD_SYNC`, default on), and defaults Nemotron-H multi-rank EP shared-expert overlap on with input `record_stream` and a cross-stream bucket flush barrier (bitwise `torch.equal` 5/5 steps on H200 CUDA). Also includes bounded adaptive FLCE chunk sizing (`HALO_FLCE_CHUNK_MB`, unused by chunked offline GRPO).

### Sensitive paths modified (5 paths, all reviewed and approved)

- `halo/entrypoints/model_setup.py`
- `halo/trainers/grpo/offline/trainer.py`
- `halo/distributed/expert_parallel/moe_layer/layer.py`
- `halo/distributed/expert_parallel/moe_layer/grad_sync.py`
- `halo/distributed/expert_parallel/families/nemotron_h.py`

### Differences from base

- **Mamba-2 SSD precision (`halo/kernels/mamba2_ssd.py`):** exact native-dtype `C @ B^T` + TF32 fp32-operand intermediate/gradient contractions (fp32 accumulation), double-float `(da_hi, da_lo)` decay differences, single-rounding `ddt` with fp32 `dt_bias`/`D` accumulation, and `tl.rsqrt` grouped gated RMSNorm. Direct fp32 calls stay on the eager path.
- **Packed varlen FA3 & strict SAC:** switches padded SDPA offline GRPO to packed varlen `flash_attention_3` with `O+LSE` reuse across reentrant recompute (`0.000e+00` forward diff; backward within FA3 atomic variance).
- **RNG-isolated warm-ups (`halo/models/kernel_warmups.py`):** forks CUDA RNG around load-time kernel warm-up so training RNG state is unchanged.

## Result (Provisional 1-Repeat Preview — Judged 3-Repeat Run Pending)

> **Provisional evidence only:** the numbers below come from a 1-repeat preview (`5380b0a5` vs `f954f04c`) on 8× H200 (`halo:hopper-1.3.0`, 100 steps, seed 42, 1 warm-up + 1 measured repeat per side, `kit_modified: false`) and will be replaced by the official 3-repeat `compare.py run` result block on the final frozen tip before `final_review: true`.

- **Throughput (`seq 6k, batch 8`):** **4.9953 → 18.6550 samples/s/GPU (3.7345×, +273.45%; 1,601.51 → 428.84 ms/step)**; warm-ups `4.9996 → 18.6486 samples/s/GPU` (`3.7300×`).
- **Memory & checks:** peak allocated VRAM **44.15 → 36.13 GiB (-8.02 GiB)**, reserved **54.32 → 49.46 GiB (-4.86 GiB)**; `finite_loss`, `batch_digests`, and `step1_loss` all PASS (`stepped_parameters`: 378/378 across all 8 ranks × 100 steps; `loss_mean` skipped at 1 repeat).
- **Real-weights loss parity:** `step1_loss` `-0.120644 → -0.120700` (`abs -0.000057`, `0.0470%` vs `1.00%` bar; `step1_grad_norm` `0.5297 → 0.5304`; unclamped `negative/logps_unclamped_mean` `-1.92 → -1.92`, `positive/logps_mean` `-1.363 → -1.364`). Single-pair `loss_mean[2..100]` is `-0.159942 → -0.158453` (`+0.001489`, `0.931%`), while the 2-launch means including warm-ups (`-0.159352` base [self-spread `0.738%`] vs `-0.158908` head [self-spread `0.569%`]) differ by `+0.000443` (`0.278%`, half the `0.50%` floor; steps 2..60 `< 0.06%`).
- **SFT rows status:** not measured on this tip (`nemotron-3.5-lightning-sft-ep8` full 11-point sweep is not planned; an earlier 3-repeat sweep of `nemotron-3.5-lightning-sft-lora-ep8` at commit `dd167d74` scored `1.4776×` / `+47.76%`, archived in `competition/artifacts/nemotron-3.5-lightning-sft-lora-ep8_h200_result.json`).

| Point | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Peak alloc base/head (GiB) |
|---|---:|---:|---:|---:|
| seq 6k, batch 8 (provisional 1-repeat preview) | 4.9953 | 18.6550 | 3.7345× | 44.15 / 36.13 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

8× H200 GPUs; ~1.9 min (head, 114.5 s) / ~3.8 min (base, 230.2 s) per warm launch on cached model and data; cold download not timed.

## What it builds on

- `state-spaces/mamba` (`mamba_ssm`, Apache-2.0, https://github.com/state-spaces/mamba): Mamba-2 SSD chunked decomposition and stage naming; all Triton kernels in `halo/kernels/mamba2_ssd.py` are written from scratch for Halo with native `seq_idx` isolation, double-float `(da_hi, da_lo)` decay differences, subtraction-free `dA` gradients, and hybrid exact `C @ B^T` + TF32 intermediate dots.

## Limits

Scoped to Nemotron-H on CUDA bf16/fp16 (fp32 Mamba scans stay on the eager per-group path and log once on global rank 0), Hopper FlashAttention-3 packed micro-batch scoring for chunked multi-row non-CP/non-PP offline GRPO (SFT attention and collation are unchanged), and multi-rank Nemotron-H EP shared-expert overlap.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
