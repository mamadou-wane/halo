# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category: pending row selection
- Reference row: pending row selection
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/opt-nemotron-mamba2

## What changed and why

Stock Halo runs Nemotron-H's Mamba-2 chunk scan on eager fp32 PyTorch einsums with a host-syncing document-split loop on packed `seq_idx` rows, and runs `NemotronHRMSNormGated` eagerly. We added 14 atomic-free zero-spill Triton kernels in `halo/kernels/mamba2_ssd.py`, wired in `halo/models/families/nemotron_h.py` via `HALO_NEMOTRON_MAMBA_KERNELS`, default on, with RNG-isolated warm-ups in `halo/models/kernel_warmups.py`. Zero register spills across all 14 kernels are verified on H200 SM90 device here, at `7e74208b`, and at PTX-equivalent `625d14ee`, and by offline `ptxas` on `sm_90a` and `sm_103a` from `12.9` through `13.3`. On B300 SM103 device inside `halo:blackwell-1.3.0` CUDA 13.2, `22/22` checks pass with zero spills via SM10x-only `maxnreg` caps in `_SM10X_MAXNREG` through `_resolve_launch_cfg`, leaving SM90 PTX byte-identical to `7e74208b`. Earlier `7e74208b` without SM10x caps spilled on B300 CUDA 13.2 `ptxas` in unpacked `_chunk_scan_bwd_dstates_kernel` with `spills=6`, and in fp32 `_bwd_db_kernel` with `spills=2` under `--regAllocOptLevel=2` once `dstates` was capped.

- **Fused Mamba-2 SSD chunk scan:** computes exact native-dtype `C @ B^T` dots and TF32 fp32-operand contractions on the 11 intermediate/gradient dots, with `num_stages=1` on `_chunk_scan_fwd_kernel` and `_bwd_db_kernel` so SM90 TTGIR emits `warp_group_dot_wait {pendings = 0}`. SM10x-only `maxnreg` caps (`dstates: 255`, `bwd_dcb: 255`, `bwd_db: 128`) eliminate Blackwell `ptxas` spills while keeping H200 SM90 PTX unchanged. It uses native in-kernel canonical `seq_idx` isolation with zero host sync, double-float `(da_hi, da_lo)` decay differences, subtraction-free `dA` gradients with backward intra/off/state/D reductions folded into `_chunk_cumsum_bwd_kernel`, strided zero-copy reads when last stride is unit, and recomputed intra-chunk `CB` to cut activation peak memory.
- **Fused grouped gated RMSNorm:** fuses SiLU gating, per-group variance/rsqrt, and weight multiply in forward and backward with strided reads of the split `gate` slice.

### Differences from base

- **Hybrid TensorCore dot precision in `halo/kernels/mamba2_ssd.py`:** base `_grouped_chunk_scan` runs all contractions in fp32. On CUDA bf16/fp16 inputs, raw `C @ B^T` runs in exact input dtype with fp32 accumulation while the 11 fp32-intermediate/gradient contractions run in TF32 via `input_precision="tf32"` with fp32 accumulation, preserving fp32 dynamic range so fp16 states cannot overflow. On 4,096-token release-shape bf16 inputs at `H=64` and `H=128` unpacked and packed on H200, fused-vs-base relative L2 distance is `3.74e-4` to `5.52e-4` on `out`, `2.45e-4` to `6.14e-4` on `dA`, `1.11e-3` to `2.02e-3` on `dx`/`dB`/`dC`, and `<= 3.93e-3` on `ddt`/`dD`/`dbias`; on B300, `dA` reached `7.48e-4`. Direct fp32 calls use IEEE fp32.
- **Single-rounding `dt`-chain and fp32 `dt_bias`/`D` accumulation:** `_chunk_cumsum_bwd_kernel` rounds `ddt` once at output and accumulates `dt_bias` and `dD` in fp32 across chunks and documents where base's packed path adds per-batch bf16 `dD`.
- **Double-float decay differences and analytic norm backward:** chunk `cumsum(dt * A)` accumulates in 1D fp64 and splits into `(da_hi, da_lo)` fp32 pairs to prevent fp32 cancellation; `_chunk_cumsum_{fwd,bwd}` use stable fp32 softplus matching `dt_bias.to(dt.dtype)` rounding; `_grouped_gated_rmsnorm_{fwd,bwd}` use `tl.rsqrt` and deterministic CTA-strided fp32 `dw` reductions.
- **RNG-isolated warm-ups in `halo/models/kernel_warmups.py`:** wraps `warm_registered_kernels` in `torch.random.fork_rng` on CUDA so load-time compilation preserves training RNG state.

## Result

Pending official 8× H200 `compare.py` sweep on HF Jobs against `f954f04cc568610049f7ce008da531ad5d620661`. On 1× H200 at `625d14ee`, PTX-equivalent on `sm_90`, we ran a custom 14-layer unpacked 25-step LoRA SFT script against the kernels-off path, not a kit result. At `seq=4096`, it passed all three `compare.py` loss bars: `step1` `0.022%`, max band `0.358%`, and mean `0.022%`, at `1.440×` (`173.69 ms` to `120.64 ms`). At `seq=1024`, `step1` is `0.008%` at `1.14×` to `1.32×`, with base `70.6` to `95.4 ms` vs fused `61.6` to `72.6 ms`. Across five pairings in two jobs, fused-vs-base `loss_mean` differs `0.013%` to `1.12%` and max band `1.10%` to `6.50%`, exceeding both the `0.5%` mean bar at `1.12%` and the `5%` band bar at `6.50%` in `6b14ae07`. Two unmodified base runs differ by `0.591%` mean and `4.15%` max band, under `5%`, so this script cannot resolve the `0.5%` bar at `seq=1024`.

## How to reproduce

Pending official 8× H200 reference row selection.

## What it builds on

- `state-spaces/mamba` (`mamba_ssm`, Apache-2.0, https://github.com/state-spaces/mamba): Mamba-2 SSD chunked decomposition and stage naming; all Triton kernels in `halo/kernels/mamba2_ssd.py` are written from scratch for Halo with native `seq_idx` isolation, double-float `(da_hi, da_lo)` decay differences, subtraction-free `dA` gradients, and hybrid exact `C @ B^T` + TF32 intermediate dots.

## Limits

Scoped to Nemotron-H Mamba-2 mixers on CUDA bf16/fp16; fp32 scan calls stay on the eager per-group path and log once on global rank 0, and `causal_conv1d`, MoE, and attention layers are unchanged.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
