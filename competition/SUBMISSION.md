# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): pending row selection
- Reference row (optimization tracks): pending row selection
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/opt-nemotron-mamba2

## What changed and why

Stock Halo runs Nemotron-H's Mamba-2 chunk scan on eager fp32 PyTorch einsums (with a host-syncing document-split loop on packed `seq_idx` rows) and runs `NemotronHRMSNormGated` as unfused eager ops. We added 14 atomic-free Triton kernels (zero spills on B300 / SM103, measured) in `halo/kernels/mamba2_ssd.py`, wired for `nemotron_h` in `halo/models/families/nemotron_h.py` (gated by `HALO_NEMOTRON_MAMBA_KERNELS`, default on) with RNG-isolated load-time warm-ups in `halo/models/kernel_warmups.py`:

- **Fused Mamba-2 SSD chunk scan (forward + backward):** computes exact native-dtype `C @ B^T` dots and TF32 fp32-operand TensorCore contractions (with fp32 accumulation) on the 11 intermediate-state/gradient dots, native in-kernel `seq_idx` document isolation (canonicalized split-on-change, zero host sync on training rows), double-float `(da_hi, da_lo)` decay differences, subtraction-free `dA` gradients, strided input reads (zero-copy when inputs have unit last stride as emitted by `in_proj` and CUDA `causal_conv1d_fn`, falling back to `.contiguous()` otherwise), and recomputed intra-chunk `CB` to cut forward activation peak memory.
- **Fused grouped gated RMSNorm:** fuses SiLU gating, per-group variance/rsqrt, and weight multiply in forward and backward with strided reads of the split `gate` slice (zero-copy when unit last stride).

### Differences from base

- **Hybrid TensorCore dot precision (`halo/kernels/mamba2_ssd.py`):** base `_grouped_chunk_scan` runs all contractions in full-precision fp32. On CUDA bf16/fp16 inputs, the fused scan computes raw `C @ B^T` in exact input dtype (bf16/fp16) with fp32 accumulation and runs the 11 fp32-intermediate/gradient contractions (`states`, `CB * L`, decay-scaled `x`, `dout`, `dCB`, `dcs`) in TF32 (`input_precision="tf32"`, fp32 accumulation), preserving fp32 dynamic range (no fp16 state overflow) while changing per-layer contraction rounding vs IEEE fp32. On identical 4,096-token release-shape bf16 inputs (Lightning `H=64` and Super-VL `H=128`, unpacked and packed), fused-vs-base relative L2 distance is `4.2e-4–5.3e-4` on output, `4.4e-4–7.5e-4` on `dA`, `1.2e-3–2.0e-3` on `dx`/`dB`/`dC`, and `<= 3.35e-3` on `ddt`/`dD`/`dbias`. Direct fp32 calls to `fused_mamba2_chunk_scan` use IEEE fp32.
- **Single-rounding `dt`-chain and fp32 `dt_bias`/`D` gradient accumulation:** `_chunk_cumsum_bwd_kernel` rounds `ddt` once at output and accumulates `dt_bias` and `D` gradients in fp32, whereas the base path rounds intermediate steps through bf16 autograd.
- **Double-float decay differences and subtraction-free `dA` gradients:** chunk `cumsum(dt * A)` accumulates in fp64 (1D per chunk) and splits into `(da_hi, da_lo)` fp32 pairs, avoiding fp32 cancellation that occurs in base `_grouped_chunk_scan` at extreme decay scales; `dA` is assembled without catastrophic subtraction.
- **Stable softplus and analytic norm backward:** `_chunk_cumsum_{fwd,bwd}` use an overflow/underflow-stable fp32 softplus (matching `dt_bias.to(dt.dtype)` rounding before addition); `_grouped_gated_rmsnorm_{fwd,bwd}` use `tl.rsqrt` and deterministic CTA-strided partial-sum fp32 `dw` reductions.
- **RNG-isolated load-time warm-ups (`halo/models/kernel_warmups.py`):** wraps `warm_registered_kernels` in `torch.random.fork_rng` on the active CUDA device so load-time compilation leaves training RNG state unchanged.

## Result

Pending official 8× B300 `compare.py` sweep against `f954f04cc568610049f7ce008da531ad5d620661`.

## How to reproduce

Pending official 8× B300 reference row selection.

## What it builds on

- `state-spaces/mamba` (`mamba_ssm`, Apache-2.0, https://github.com/state-spaces/mamba): standard Mamba-2 SSD chunked state-space decomposition (`chunk_cumsum`, `chunk_state`, `state_passing`, `chunk_scan` stage structure and naming). All Triton kernels in `halo/kernels/mamba2_ssd.py` are written from scratch for Halo with native canonicalized `seq_idx` document isolation, double-float `(da_hi, da_lo)` decay differences, atomic-free subtraction-free `dA` gradients, and hybrid native-dtype `C @ B^T` + TF32 intermediate contractions.

## Limits

Scoped to Nemotron-H Mamba-2 mixers on CUDA bf16/fp16 (fp32 scan calls stay on the eager per-group path and log once on global rank 0); `causal_conv1d`, MoE, and attention layers are unchanged.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
