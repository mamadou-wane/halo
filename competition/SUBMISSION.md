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

Stock Halo trains `nemotron-3.5-lightning-offline-grpo-ep8` on padded batch-8 micro-batches under SDPA with eager Mamba-2 scans, eager gated RMSNorm, unfused `ReLU^2`, single-tensor `AdamWBF16`, per-parameter EP all-reduces, sequential shared experts, and full recompute:

- **Packed offline GRPO, Hopper FA3, varlen memoization:** `halo/entrypoints/model_setup.py` enables Hopper `flash_attention_3` on packable models (unpackable families stay on `sdpa`). `halo/trainers/grpo/offline/trainer.py` runs flattened `_packed_logps` (`HALO_OFFLINE_GRPO_PACK`, default on) with static rank-uniform bin capping (single bin `<= 56,320` max tokens; larger batches split into `<= 32,768`-token bins). `nemotron_h.py` memoizes varlen kwargs on `position_ids._version`. `test_family_packing_isolation` passes 7/7 (`0.000e+00` drift).
- **Fused Triton Mamba-2 SSD mixer and direct-bf16 grouped gated RMSNorm:** 14 atomic-free zero-spill Triton kernels in `halo/kernels/mamba2_ssd.py` plus `_FusedCausalConv1dMamba2Path` in `halo/models/families/nemotron_h.py` (`HALO_NEMOTRON_MAMBA_KERNELS`, default on) fuse `split -> causal_conv1d -> mamba2_ssd -> grouped_gated_rmsnorm` with in-place backward buffers. Non-`dA` kernels use BF16 off-block / TF32 intra-chunk dots (fp32 accum); `dA` contractions use matched TF32 with `(da_hi, da_lo)` double-float decays and subtraction-free `dA`. Under `fp32_non_ep_params` + bf16 autocast, `conv1d` weights cast to bf16 (`3.85e-3` rel L2; `0.000e+00` on 4/4 bf16 cases). `test_mamba2_ssd` (3/3) and `test_nemotron_mamba_mixer` (12/12, `0.335/0.348` MB/token `<= 0.85`) pass on H200; offline `ptxas` verifies 0 spills and SMEM limits on `sm_90/100/103/120`.
- **128-bit `ReLU^2`, multi-tensor `AdamWBF16`, pipelined EP8:** `halo/kernels/nemotron_relu2.py` uses 128-bit `v4.b32` loads/stores (`torch.equal` 5/5 shapes, 0 spills `sm_90/100/103/120`). Hopper `AdamWBF16` launches up to 256 tensors/call (`torch.equal` 4/4 modes). `grad_sync.py` and `families/nemotron_h.py` coalesce EP replicated grad hooks and overlap shared experts with DeepEP dispatch (`torch.equal` 5/5 H200 steps).
- **Bounded selective MoE gradient checkpointing (difference from base):** `NemotronHModel.forward` (`halo/models/families/nemotron_h.py`) skips recompute on all 23 MoE layers while keeping all 23 Mamba-2 and 6 attention layers checkpointed. `halo/entrypoints/script.py` arms it only on single-bin packed non-CP/non-PP chunked `OfflineGRPOTrainer` configs (`<= 56,320` config tokens/rank), and each forward enforces a rank-uniform world-MAX real token cap of 7,168. SFT, LoRA, CP/PP, multi-bin, non-packed, and `> 7,168`-token steps stay on full checkpointing (`0.00` GiB extra). On 8x H100 `6144x8` (worst step `T=6,503`), it adds `+10.93` GiB alloc (`35.85` to `46.78` GiB; `+2.64` GiB vs base `44.14` GiB) and `+16.95` GiB max reserved (`45.82` to `62.77` GiB, 16.3 GiB free; `3.32` MiB/token marginal, `~48.9` alloc / `~65` GiB reserved at 7,168). `HALO_NEMOTRON_SELECTIVE_GC=0` restores full checkpointing on all 52 layers.
- **Sensitive paths (`f954f04c..HEAD`, 5 files):** `halo/entrypoints/model_setup.py`, `halo/trainers/grpo/offline/trainer.py`, `halo/distributed/expert_parallel/moe_layer/layer.py`, `halo/distributed/expert_parallel/moe_layer/grad_sync.py`, and `halo/distributed/expert_parallel/families/nemotron_h.py` (`head_logprobs.py` untouched).

## Result

Unmodified `compare.py run nemotron-3.5-lightning-offline-grpo-ep8 --base f954f04cc568610049f7ce008da531ad5d620661 --repeats 3` on **8x NVIDIA H100** 80GB HBM3 (`halo:hopper-1.3.0`, 100 steps, seed 42, 1 warm-up + 3 repeats/side) at measured commit `b81800b1` (`kit_modified: false`, `head_changed_during_run: false`, `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8_h100_result.json`). This commit updates only `competition/`.

- **Throughput (H100):** 4.47 to 19.9 samples/s/GPU at `seq 6k, batch 8`, gain **4.4589x (+345.89%, 1 of 1 outside noise)**. Medians: 4.4657 to 19.9121 samples/s/GPU (1,791.4 to 401.8 ms/step; base `4.4635 / 4.4657 / 4.4664`, head `19.7478 / 19.9159 / 19.9121`).
- **Memory and checks:** peak allocated 44.1 to 46.8 GiB (44.14 to 46.78 GiB, `+2.64` GiB); reserved median 56.81 to 62.74 GiB (max 57.26 to 62.77 GiB, 16.3 GiB free). All four checks pass: `finite_loss`, `batch_digests`, `step1_loss` (`-0.120644` vs `-0.120627`, `0.0139%` vs `1.00%` band; `step1_grad_norm` 0.5 / 0.5), `loss_mean` (`-0.159524` vs `-0.159108`, abs `0.000416` vs `0.003533`, 8.5x inside band), stepping 378/378 parameters matching base repeat 1.
- **Earlier runs (superseded):** 8x H100 `6b3bc948` (no selective MoE GC: 4.0580x, +305.80%, 4.48 to 18.2 samples/s/GPU, 44.13 to 35.85 GiB, `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8_h100_6b3bc948_result.json`); 8x H200 `813ad23d` (3.7467x, +274.67%, 4.99 to 18.7, `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8_h200_result.json`); SFT rows unmeasured (earlier `dd167d74` SFT LoRA: 1.4776x, +47.76%).

| Point (8x H100) | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Peak alloc base/head (GiB) | Checks |
|---|---:|---:|---:|---:|---|
| seq 6k, batch 8 | 4.47 | 19.9 | 4.4589x | 44.1 / 46.8 | finite_loss, batch_digests, step1_loss, loss_mean: all PASS |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Runs on 8x NVIDIA H100 on cached model/data: warm launches take ~1.9 min head (111.3 to 112.8 s) and ~4.1 min base (248.1 to 248.7 s); cold download untimed. Trajectories are not submitted.

## What it builds on and limits

Builds on `state-spaces/mamba` (`mamba_ssm`, Apache-2.0, https://github.com/state-spaces/mamba) for Mamba-2 SSD decomposition; all Triton kernels in `halo/kernels/mamba2_ssd.py` are written from scratch. Scoped to Nemotron-H CUDA bf16/fp16, packed Hopper FA3 offline GRPO on packable families, multi-rank Nemotron-H EP shared-expert overlap, and bounded selective MoE GC (`<= 56,320` config tokens and `<= 7,168` real tokens/forward; `HALO_NEMOTRON_SELECTIVE_GC=0` disables it).

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
