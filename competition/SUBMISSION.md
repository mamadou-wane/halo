# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-lora-ep8
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/opt-nemotron-mamba2

## What changed and why

Stock Halo runs Nemotron-H's Mamba-2 chunk scan on eager fp32 PyTorch einsums with a host-syncing document-split loop on packed `seq_idx` rows, and runs `NemotronHRMSNormGated` eagerly. We added 14 atomic-free zero-spill Triton kernels in `halo/kernels/mamba2_ssd.py`, wired in `halo/models/families/nemotron_h.py` via `HALO_NEMOTRON_MAMBA_KERNELS` (default on) with RNG-isolated warm-ups in `halo/models/kernel_warmups.py`. Zero register spills across all 14 kernels are verified on H200 SM90 device, on B300 SM103 device (`22/22` pass in `halo:blackwell-1.3.0` CUDA 13.2 via SM10x-only `maxnreg` caps in `_SM10X_MAXNREG` leaving SM90 PTX unchanged from `7e74208b`), and across offline `ptxas` `sm_90a`/`sm_103a` `12.9` through `13.3`.

- **Fused Mamba-2 SSD chunk scan:** computes exact native-dtype `C @ B^T` dots and TF32 fp32-operand contractions on the 11 intermediate/gradient dots, with `num_stages=1` on `_chunk_scan_fwd_kernel` and `_bwd_db_kernel` so SM90 TTGIR emits `warp_group_dot_wait {pendings = 0}`. Uses native in-kernel canonical `seq_idx` isolation with zero host sync, double-float `(da_hi, da_lo)` decay differences, subtraction-free `dA` gradients folded into `_chunk_cumsum_bwd_kernel`, strided zero-copy reads when last stride is unit, and recomputed intra-chunk `CB` to cut activation peak memory.
- **Fused grouped gated RMSNorm:** fuses SiLU gating, per-group variance/rsqrt, and weight multiply in forward and backward with strided reads of the split `gate` slice.

### Differences from base

- **Hybrid TensorCore dot precision in `halo/kernels/mamba2_ssd.py`:** base `_grouped_chunk_scan` runs all contractions in fp32. On CUDA bf16/fp16 inputs, raw `C @ B^T` runs in exact input dtype with fp32 accumulation while the 11 fp32-intermediate/gradient contractions run in TF32 (`input_precision="tf32"`, fp32 accumulation) to keep fp32 dynamic range so fp16 states cannot overflow. On 4,096-token release-shape bf16 inputs at `H=64` and `H=128` unpacked and packed on H200, fused-vs-base relative L2 distance is `3.74e-4` to `5.52e-4` (`out`), `2.45e-4` to `6.14e-4` (`dA`; `7.48e-4` on B300), `1.11e-3` to `2.02e-3` (`dx`/`dB`/`dC`), and `<= 3.93e-3` (`ddt`/`dD`/`dbias`). Direct fp32 calls use IEEE fp32.
- **Single-rounding `dt`-chain and fp32 `dt_bias`/`D` accumulation:** `_chunk_cumsum_bwd_kernel` rounds `ddt` once at output and accumulates `dt_bias` and `dD` in fp32 across chunks and documents where base's packed path adds per-batch bf16 `dD`.
- **Double-float decay differences and analytic norm backward:** chunk `cumsum(dt * A)` accumulates in 1D fp64 and splits into `(da_hi, da_lo)` fp32 pairs; `_chunk_cumsum_{fwd,bwd}` use stable fp32 softplus matching `dt_bias.to(dt.dtype)` rounding; `_grouped_gated_rmsnorm_{fwd,bwd}` use `tl.rsqrt` and deterministic CTA-strided fp32 `dw` reductions.
- **RNG-isolated warm-ups in `halo/models/kernel_warmups.py`:** wraps `warm_registered_kernels` in `torch.random.fork_rng` on CUDA so load-time compilation preserves training RNG state.

## Result

On 8× H200 (`halo:hopper-1.3.0`) against `f954f04cc568610049f7ce008da531ad5d620661` over 25 steps with 1 warm-up and 3 repeats/side at seed 42: **6,444.5 to 9,522.2 tokens/s/GPU (1.4776×, +47.76%)** geomean over all 11 points, with 11 of 11 points outside noise, all 7 kit checks passing on every repeat (0 failed), lower peak allocated VRAM at every point, and matching step-1 gradient norms (`0.7/0.7` and `0.6/0.6`) across all 11 points. The sweep was measured at `dd167d74`, and `halo/`, `tests/`, and `agent-docs/` at this tip are byte-identical to `dd167d74` (this commit updates only `competition/`).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak mem base/head (GiB) |
|---|---:|---:|---:|
| seq 1k, batch 1 | 2,389.8 | 2,868.2 | 13.5 / 13.4 |
| seq 1k, largest batch (32) | 7,850.2 | 12,326.7 | 54.8 / 52.6 |
| seq 2k, batch 1 | 4,791.7 | 5,705.9 | 14.8 / 14.7 |
| seq 2k, largest batch (20) | 7,877.5 | 12,281.5 | 65.5 / 62.8 |
| seq 4k, batch 1 | 6,791.8 | 10,190.1 | 17.5 / 17.3 |
| seq 4k, largest batch (11) | 7,808.2 | 12,172.3 | 70.9 / 68.0 |
| seq 8k, batch 1 | 7,283.5 | 11,220.5 | 22.8 / 22.4 |
| seq 8k, largest batch (6) | 7,642.2 | 11,948.4 | 76.2 / 73.2 |
| seq 16k, batch 1 | 7,328.4 | 11,379.7 | 33.5 / 32.6 |
| seq 16k, largest batch (3) | 7,388.6 | 11,546.2 | 76.3 / 73.3 |
| seq 32k, batch 1 (= largest batch 1) | 7,035.7 | 10,781.1 | 54.9 / 53.2 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-lora-ep8 --point 8192x1
```

8× H200 GPUs; ~1.0 min (head) / ~1.1 min (base) per warm launch on cached model and data; cold download not timed.

## What it builds on

- `state-spaces/mamba` (`mamba_ssm`, Apache-2.0, https://github.com/state-spaces/mamba): Mamba-2 SSD chunked decomposition and stage naming; all Triton kernels in `halo/kernels/mamba2_ssd.py` are written from scratch for Halo with native `seq_idx` isolation, double-float `(da_hi, da_lo)` decay differences, subtraction-free `dA` gradients, and hybrid exact `C @ B^T` + TF32 intermediate dots.

## Limits

Scoped to Nemotron-H Mamba-2 mixers on CUDA bf16/fp16; fp32 scan calls stay on the eager per-group path and log once on global rank 0, and `causal_conv1d`, MoE, and attention layers are unchanged.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
