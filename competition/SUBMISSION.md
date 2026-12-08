# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Hardware: 8x NVIDIA H100 (H100)
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/opt-nemotron-mamba2

## What changed and why

Stock Halo trains `nemotron-3.5-lightning-offline-grpo-ep8` on padded batch-8 micro-batches under SDPA with eager Mamba-2 scans, eager gated RMSNorm, unfused `ReLU^2`, single-tensor Hopper `AdamWBF16`, per-parameter EP all-reduces, and sequential shared-expert MLPs. We replace each bottleneck without skipping recompute:

- **Packed offline GRPO, Hopper FA3, and varlen memoization:** `halo/entrypoints/model_setup.py` enables Hopper `flash_attention_3` on packable offline GRPO models (`attention_reads_row_positions` and `reject_multi_document_rows` keep unpackable families like Mistral Small 4 MLA on `sdpa`). `halo/trainers/grpo/offline/trainer.py` runs flattened varlen `_packed_logps` scoring (`HALO_OFFLINE_GRPO_PACK`, default on) with static rank-uniform bin capping (single bin up to 56,320 max tokens; larger batches split into `<= 32,768`-token bins). `halo/models/families/nemotron_h.py` memoizes packed varlen kwargs on `position_ids._version` across attention layers and recomputes. `test_family_packing_isolation --family nemotron_h --attn flash_attention_3` passes 7/7 (`0.000e+00` drift).
- **Fused Triton Mamba-2 SSD mixer and direct-bf16 grouped gated RMSNorm:** 14 atomic-free zero-spill Triton kernels in `halo/kernels/mamba2_ssd.py` plus `_FusedCausalConv1dMamba2Path` in `halo/models/families/nemotron_h.py` (`HALO_NEMOTRON_MAMBA_KERNELS`, default on) fuse `split -> causal_conv1d -> mamba2_ssd -> grouped_gated_rmsnorm` with single-buffer in-place backward outputs, removing backward concatenation and `fp32` copies. Non-`dA` kernels (`_chunk_scan_fwd_kernel`, `_bwd_db_kernel`) use split-dot BF16 off-block and TF32 intra-chunk dots with fp32 accumulation; all `dA`-bearing contractions stay in matched TF32 with double-float `(da_hi, da_lo)` decays and subtraction-free folded `dA`. Under `fp32_non_ep_params` with bf16 autocast, `_FusedCausalConv1dMamba2Path` casts fp32 `conv1d` weights to bf16 to match `in_proj`/`out_proj` (`3.85e-3` rel L2 on fp32+autocast; `0.000e+00` bit-exact across 4/4 bf16 cases including LoRA). Official `test_mamba2_ssd` (3/3) and `test_nemotron_mamba_mixer` (12/12, `0.335/0.348` MB/token `<= 0.85`) pass on H200; offline `ptxas` verifies 0 spills and SMEM under hardware limits on `sm_90`, `sm_100`, `sm_103`, and `sm_120`.
- **128-bit `ReLU^2`, multi-tensor `AdamWBF16`, and pipelined EP8:** `halo/kernels/nemotron_relu2.py` uses 128-bit `v4.b32` loads/stores (`torch.equal` across 5/5 shapes on H200, 0 spills on `sm_90/100/103/120`). Hopper `AdamWBF16` launches up to 256 tensors per call (`torch.equal` 4/4 modes). `halo/distributed/expert_parallel/moe_layer/grad_sync.py` and `families/nemotron_h.py` coalesce replicated EP gradient hooks into pipelined buckets and overlap Nemotron-H shared experts with DeepEP dispatch (`torch.equal` across 5/5 H200 steps).
- **Selective activation checkpointing off by default:** `HALO_NEMOTRON_STRICT_SAC` (`halo/models/families/nemotron_h_sac.py`) defaults to off (opt-in `=1`) pending an organizer ruling under `gradient_checkpointing: true`. Earlier selective MoE checkpointing experiments are shelved off-branch.
- **Sensitive paths modified (`f954f04c..HEAD`, 5 files):** `halo/entrypoints/model_setup.py`, `halo/trainers/grpo/offline/trainer.py`, `halo/distributed/expert_parallel/moe_layer/layer.py`, `halo/distributed/expert_parallel/moe_layer/grad_sync.py`, and `halo/distributed/expert_parallel/families/nemotron_h.py` (`halo/kernels/head_logprobs.py` untouched).

## Result

We ran unmodified `scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-offline-grpo-ep8 --base f954f04cc568610049f7ce008da531ad5d620661 --repeats 3` on **8x NVIDIA H100** 80GB HBM3 (`halo:hopper-1.3.0`, 100 steps, seed 42, 1 warm-up launch, 3 interleaved repeats per side) at measured commit `6b3bc948` (`kit_modified: false`, `head_changed_during_run: false`, `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8_h100_result.json`). Branch tip `9ba4a2e2` adds only defensive guards (reverts SFT-only Liger FLCE chunking, guards Hopper FA3 for unpackable families, adds `> 56,320`-token bin capping where `6144x8` max is `53,248`, and adds an `sm_120`-only scan override) leaving the measured Hopper `6144x8` path unchanged.

- **Throughput (H100):** 4.48 to 18.2 samples/s/GPU at `seq 6k, batch 8`, a gain of **4.0580x (+305.80%, 1 of 1 points outside noise)**. Exact medians rose from 4.4835 to 18.1939 samples/s/GPU (1,784.3 to 439.7 ms/step; base `4.4845 / 4.4835 / 4.4803`, head `18.1939 / 18.1484 / 18.2711`).
- **Memory and checks:** peak allocated VRAM fell from 44.1 to 35.9 GiB (44.13 to 35.85 GiB, `-8.28 GiB`); median reserved VRAM fell from 56.17 to 45.81 GiB (max 58.92 to 45.82 GiB). All four checks passed on every repeat: `finite_loss`, `batch_digests`, `step1_loss` (`-0.120644` vs `-0.120627`, `0.0139%` vs `1.00%` band; `step1_grad_norm` 0.5 / 0.5), and `loss_mean` (`-0.158877` vs `-0.158316`, abs `0.000561` vs `0.006215` allowed, 11.1x inside band), stepping 378/378 parameters matching base repeat 1.
- **Superseded and earlier runs:** the earlier 8x H200 run at `813ad23d` (3.7467x, +274.67%, 4.99 to 18.7 samples/s/GPU, strict SAC on) is superseded (`competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8_h200_result.json`). SFT rows are unmeasured on this tip (earlier `dd167d74` SFT LoRA: 1.4776x, +47.76%).

| Point (8x H100) | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Peak alloc base/head (GiB) | Checks |
|---|---:|---:|---:|---:|---|
| seq 6k, batch 8 | 4.48 | 18.2 | 4.0580x | 44.1 / 35.9 | finite_loss, batch_digests, step1_loss, loss_mean: all PASS |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Runs on 8x NVIDIA H100 GPUs on cached model and data: warm launches take about 1.9 min on head (114.0 to 116.3 s) and about 4.1 min on base (247.1 to 248.0 s); cold download was not timed. Trajectories are not submitted.

## What it builds on and limits

Builds on `state-spaces/mamba` (`mamba_ssm`, Apache-2.0, https://github.com/state-spaces/mamba) for Mamba-2 SSD decomposition and stage naming; all Triton kernels in `halo/kernels/mamba2_ssd.py` are written from scratch. Scoped to Nemotron-H CUDA bf16/fp16 (fp32 scans use eager), packed Hopper FA3 offline GRPO on packable families, and multi-rank Nemotron-H EP shared-expert overlap.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
