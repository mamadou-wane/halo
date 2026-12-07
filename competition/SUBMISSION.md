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

Stock Halo trains `nemotron-3.5-lightning-offline-grpo-ep8` on padded batch-8 micro-batches under SDPA. It runs eager fp32 PyTorch Mamba-2 chunk scans with host-syncing document loops, eager grouped gated RMSNorm, unfused MoE `ReLU^2`, single-tensor Hopper `AdamWBF16` launches, per-parameter replicated EP gradient all-reduces, and sequential shared-expert MLPs. We keep the training math unchanged and replace each bottleneck:

- **Packed offline GRPO and Hopper FlashAttention-3:** `halo/entrypoints/model_setup.py` enables Hopper `flash_attention_3` on packed offline GRPO rows while leaving SFT untouched. `halo/trainers/grpo/offline/trainer.py` adds flattened varlen `_packed_logps` micro-batch scoring (`HALO_OFFLINE_GRPO_PACK`, default on) with load-time kernel warm-up, cutting about 2 to 3x batch padding across Mamba-2, attention, and MoE layers. Unmodified `test_family_packing_isolation --family nemotron_h --attn flash_attention_3` passes 7/7 with `0.000e+00` drift.
- **Fused Triton Mamba-2 SSD and grouped gated RMSNorm:** 14 atomic-free zero-spill Triton kernels live in `halo/kernels/mamba2_ssd.py`, wired in `halo/models/families/nemotron_h.py` (`HALO_NEMOTRON_MAMBA_KERNELS`, default on) with RNG-isolated warm-ups in `halo/models/kernel_warmups.py`. They pair exact native-dtype `C @ B^T` with TF32 fp32-operand intermediate contractions, native `seq_idx` isolation, double-float `(da_hi, da_lo)` decays, subtraction-free folded `dA`, and SM10x-only `maxnreg` caps. Register spills are 0 on H200 SM90, B300 SM103 (22/22), RTX PRO 6000 SM120, and offline `ptxas` 12.9 to 13.3.
- **Fused Triton `ReLU^2` and memory-bounded SAC:** `halo/kernels/nemotron_relu2.py` fuses forward and backward `relu(x)^2` for routed and shared MoE experts with bitwise `torch.equal` parity on H200 and 0 spills on SM90 and SM103. Under reentrant checkpointing, `halo/models/families/nemotron_h.py` saves FA3 `O+LSE`, cutting FA3 calls from 2 to 1 with bit-exact forward output, and saves shared-MLP `z` while staying below base VRAM.
- **Multi-tensor Hopper `AdamWBF16`, coalesced EP gradient sync, and shared-expert overlap:** Hopper `AdamWBF16` launches up to 256 tensors per call with bitwise `torch.equal` parity. `halo/distributed/expert_parallel/moe_layer/grad_sync.py` coalesces replicated EP gradient hooks into pipelined buckets (`HALO_EP_BUCKETED_GRAD_SYNC`, default on). `halo/distributed/expert_parallel/families/nemotron_h.py` enables Nemotron-H multi-rank shared-expert overlap with DeepEP dispatch using input `record_stream` and a cross-stream bucket flush barrier. That overlap passes bitwise `torch.equal` across 5/5 H200 steps.

### Sensitive paths modified

Across `f954f04c..HEAD`, 5 paths listed in `.github/sensitive-paths` are modified, all reviewed and approved:

- `halo/entrypoints/model_setup.py`
- `halo/trainers/grpo/offline/trainer.py`
- `halo/distributed/expert_parallel/moe_layer/layer.py`
- `halo/distributed/expert_parallel/moe_layer/grad_sync.py`
- `halo/distributed/expert_parallel/families/nemotron_h.py`

### Differences from base

- **Mamba-2 SSD precision:** `halo/kernels/mamba2_ssd.py` pairs exact native-dtype `C @ B^T` with TF32 fp32-operand intermediate and gradient contractions using fp32 accumulation, double-float `(da_hi, da_lo)` decay differences, single-rounding `ddt`, and `tl.rsqrt` grouped gated RMSNorm. Direct fp32 inputs stay on the eager path.
- **Packed varlen FA3 and strict SAC:** packed offline GRPO uses varlen `flash_attention_3` with `O+LSE` reuse across reentrant recompute. Forward diff is `0.000e+00` and backward stays within FA3 atomic variance.
- **RNG-isolated warm-ups:** `halo/models/kernel_warmups.py` forks CUDA RNG around load-time warm-ups so training RNG state is unchanged.

### Tried and dropped

- **G2 head log-probs fusion:** `halo/kernels/head_logprobs.py` measured `14.41 ms` per step, or 3.36% of the 8x H200 step, so it stayed untouched.
- **C2-BF16-SSD:** 16k `dA` gradient error hit 5.78x base against fp64 with SM90 spills, so we reverted to the zero-spill TF32-dot kernels.
- **C8 selective MoE checkpointing:** bitwise `torch.equal` held on all 378/378 parameters, but skipping all 23 MoE layers added +12.03 GiB allocated and +10.07 GiB reserved at worst-case `T = 6,503`, while the memory-safe `LAST 8` subset saved 2.65%.

## Result

We ran unmodified `scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-offline-grpo-ep8 --base f954f04cc568610049f7ce008da531ad5d620661 --repeats 3` on 8x NVIDIA H200 (`halo:hopper-1.3.0`). The run used 100 steps, seed 42, 1 warm-up launch, and 3 interleaved repeats per side at commit `813ad23d`, whose code matches this manifest commit, with `kit_modified: false` and `head_changed_during_run: false`. The full JSON is in `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8_h200_result.json`.

- **Throughput:** 4.99 to 18.7 samples/s/GPU at `seq 6k, batch 8`, a gain of 3.7467x (+274.67%, 1 of 1 points outside noise). Exact medians rose from 4.9908 to 18.6988 samples/s/GPU, or 1,602.96 to 427.84 ms/step and 2,440.5 to 9,143.8 tok/s/GPU. Base repeats were `4.9908 / 4.9870 / 4.9935` and head repeats were `18.6988 / 18.7356 / 18.6828`.
- **Memory and checks:** peak allocated VRAM dropped from 44.1 to 36.1 GiB, an 8.00 GiB reduction from 44.13 to 36.13 GiB. Median reserved VRAM dropped from 54.24 to 49.44 GiB, with max dropping from 56.73 to 49.45 GiB. All four checks passed on every repeat: `finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean`. `step1_loss` was `-0.120644` on all 3 base repeats and `-0.120700` on all 3 head repeats (`0.0470%` against the `1.00%` band; `step1_grad_norm` 0.5 and 0.5). `loss_mean` was `-0.158930` on base and `-0.159938` on head (absolute diff `0.001008` against `0.002986` allowed, 3.0x inside band). Every repeat stepped 378/378 parameters matching base repeat 1.
- **SFT rows status:** not measured on this tip, and no full SFT sweep is planned. An earlier 3-repeat sweep of `nemotron-3.5-lightning-sft-lora-ep8` at commit `dd167d74` scored 1.4776x (+47.76%), archived in `competition/artifacts/nemotron-3.5-lightning-sft-lora-ep8_h200_result.json`.

| Point | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Peak alloc base/head (GiB) | Checks |
|---|---:|---:|---:|---:|---|
| seq 6k, batch 8 | 4.99 | 18.7 | 3.7467x | 44.1 / 36.1 | finite_loss, batch_digests, step1_loss, loss_mean: all PASS |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

This runs on 8x H200 GPUs on cached model and data. Each warm launch takes about 1.9 min on head, from 114.4 to 115.3 s, and about 3.9 min on base, from 230.6 to 231.2 s. Cold download was not timed.

## What it builds on

- `state-spaces/mamba` (`mamba_ssm`, Apache-2.0, https://github.com/state-spaces/mamba): Mamba-2 SSD chunked decomposition and stage naming. All Triton kernels in `halo/kernels/mamba2_ssd.py` are written from scratch for Halo with native `seq_idx` isolation, double-float `(da_hi, da_lo)` decay differences, subtraction-free `dA` gradients, and hybrid exact `C @ B^T` plus TF32 intermediate dots.

## Limits

This submission is scoped to Nemotron-H on CUDA bf16 and fp16, while fp32 Mamba scans stay on the eager per-group path and log once on rank 0. Packed Hopper FlashAttention-3 micro-batch scoring applies to chunked multi-row non-CP, non-PP offline GRPO; SFT collation and attention are unchanged. Multi-rank shared-expert overlap applies to Nemotron-H EP.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
