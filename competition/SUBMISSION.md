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

Stock Halo trains `nemotron-3.5-lightning-offline-grpo-ep8` on padded micro-batches under SDPA with eager Mamba-2 scans, eager gated RMSNorm, unfused `ReLU^2`, single-tensor `AdamWBF16`, per-parameter EP all-reduces, sequential shared experts, and full recompute:

- **Packed offline GRPO, Hopper FA3, varlen memoization:** `halo/entrypoints/model_setup.py` enables Hopper `flash_attention_3` on packable models (unpackable families stay on `sdpa`). `halo/trainers/grpo/offline/trainer.py` runs flattened `_packed_logps` (`HALO_OFFLINE_GRPO_PACK`, default on) with static rank-uniform bin capping (single bin `<= 56,320` max tokens; larger batches split into `<= 32,768`-token bins). `nemotron_h.py` memoizes varlen kwargs on `position_ids._version`. `test_family_packing_isolation` passes 7/7 (`0.000e+00` drift).
- **Fused Triton Mamba-2 SSD mixer and gated RMSNorm:** 14 atomic-free zero-spill Triton kernels in `halo/kernels/mamba2_ssd.py` plus `_FusedCausalConv1dMamba2Path` in `halo/models/families/nemotron_h.py` (`HALO_NEMOTRON_MAMBA_KERNELS`, default on) fuse `split -> causal_conv1d -> mamba2_ssd -> grouped_gated_rmsnorm` with in-place backward buffers. Non-`dA` kernels use BF16 off-block / TF32 intra-chunk dots (fp32 accum); `dA` contractions use matched TF32 with `(da_hi, da_lo)` decays and subtraction-free `dA`. Under `fp32_non_ep_params` + bf16 autocast, `conv1d` weights cast to bf16 (`3.85e-3` rel L2; `0.000e+00` on 4/4 bf16 cases). `test_mamba2_ssd` (3/3) and `test_nemotron_mamba_mixer` (12/12, `0.335/0.348` MB/token `<= 0.85`) pass on H200; offline `ptxas` verifies 0 spills on `sm_90/100/103/120`.
- **128-bit `ReLU^2`, multi-tensor `AdamWBF16`, pipelined EP8:** `halo/kernels/nemotron_relu2.py` uses 128-bit `v4.b32` loads/stores (`torch.equal` 5/5 shapes, 0 spills `sm_90/100/103/120`). Hopper `AdamWBF16` launches up to 256 tensors/call (`torch.equal` 4/4 modes). `grad_sync.py` and `families/nemotron_h.py` coalesce EP replicated grad hooks and overlap shared experts with DeepEP dispatch (`torch.equal` 5/5 H200 steps).
- **Tiered selective gradient checkpointing (difference from base):** `NemotronHModel.forward` (`nemotron_h.py`) skips recompute in ROI order (`full_attention -> linear_attention -> moe`) when `script.py` arms single-bin packed chunked `OfflineGRPOTrainer` (`<= 56,320` config tokens, `<= 52` layers, `hidden_size <= 2,688`, VRAM `>= 75 GiB`). A rank-uniform world-MAX real-token check selects: `<= 5,632` skips all 52 layers; `5,633-6,656` skips 45 (7 MoE checkpointed); `6,657-8,192` skips 29 attn+Mamba-2 (23 MoE checkpointed); `> 8,192` keeps full checkpointing. SFT, LoRA, CP/PP, multi-bin, non-packed, larger models, smaller GPUs, and `> 8,192` steps keep full checkpointing (`0.00` GiB extra). On 8x H100 `6144x8`, alloc rises from `35.85` (`6b3bc948`) to `55.62` GiB (`+11.50` GiB vs base `44.12`; max reserved `69.13` GiB, `10.0` GiB free); `HALO_NEMOTRON_SELECTIVE_GC=0` restores full checkpointing on all 52 layers.
- **Sensitive paths (`f954f04c..HEAD`, 5 files):** `model_setup.py`, `trainer.py`, `moe_layer/layer.py`, `moe_layer/grad_sync.py`, and `families/nemotron_h.py` (`head_logprobs.py` untouched).

## Result

Unmodified `compare.py run nemotron-3.5-lightning-offline-grpo-ep8 --base f954f04cc568610049f7ce008da531ad5d620661 --repeats 3` on **8x NVIDIA H100** 80GB HBM3 (`halo:hopper-1.3.0`, 100 steps, seed 42, 1 warm-up + 3 repeats/side) at measured commit `f51af5e2` (`kit_modified: false`, `head_changed_during_run: false`, `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8_h100_result.json`). This commit updates only `competition/`.

- **Throughput (H100):** 4.46 to 21.5 samples/s/GPU at `seq 6k, batch 8`, gain **4.8183x (+381.83%, 1 of 1 outside noise)**. Medians: 4.4647 to 21.5122 samples/s/GPU (1,791.8 to 371.9 ms/step; base `4.4643 / 4.4660 / 4.4647`, head `21.5193 / 21.5122 / 21.5085`).
- **Memory and checks:** peak allocated 44.1 to 55.6 GiB (44.12 to 55.62 GiB, `+11.50` GiB); reserved median 56.09 to 68.88 GiB (max 57.02 to 69.13 GiB, 10.0 GiB free). All four checks pass: `finite_loss`, `batch_digests`, `step1_loss` (`-0.120644` vs `-0.120627`, `0.0139%` vs `1.00%` band; `step1_grad_norm` 0.5 / 0.5), `loss_mean` (`-0.157845` vs `-0.160207`, abs `0.002361` vs `0.005451`, 2.3x inside band), stepping 378/378 parameters matching base repeat 1.
- **Earlier runs (superseded):** H100 `b81800b1` (MoE-only GC: 4.4589x, +345.89%, 4.47 to 19.9, 44.14 to 46.78 GiB); H100 `6b3bc948` (full GC: 4.0580x, +305.80%, 4.48 to 18.2, 44.13 to 35.85 GiB); H200 `813ad23d` (3.7467x, +274.67%, 4.99 to 18.7); SFT unmeasured (earlier `dd167d74` SFT LoRA: 1.4776x, +47.76%).

| Point (8x H100) | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Peak alloc base/head (GiB) | Checks |
|---|---:|---:|---:|---:|---|
| seq 6k, batch 8 | 4.46 | 21.5 | 4.8183x | 44.1 / 55.6 | finite_loss, batch_digests, step1_loss, loss_mean: all PASS |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Runs on 8x NVIDIA H100 on cached model/data: warm launches take ~1.8 min head (108.4 to 109.1 s) and ~4.2 min base (249.6 to 250.6 s); cold download untimed. Trajectories are not submitted.

## What it builds on and limits

Builds on `state-spaces/mamba` (`mamba_ssm`, Apache-2.0, https://github.com/state-spaces/mamba) for SSD decomposition; all Triton kernels in `mamba2_ssd.py` are written from scratch. Scoped to Nemotron-H CUDA bf16/fp16, packed Hopper FA3 offline GRPO on packable families, multi-rank Nemotron-H EP shared-expert overlap, and tiered selective GC (`<= 56,320` config tokens, `<= 52` layers / `hidden_size <= 2,688`, VRAM `>= 75 GiB`, ceilings 5,632 / 6,656 / 8,192; `HALO_NEMOTRON_SELECTIVE_GC=0` disables it).

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
