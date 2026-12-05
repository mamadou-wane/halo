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

Nemotron-H's Mamba-2 layers account for ~58% of Lightning's and ~65% of Super-VL's forward+backward step time on B300 because Halo's per-group scan runs eager fp32 PyTorch einsums (plus a host-syncing document-split loop on packed `seq_idx` rows) and `NemotronHRMSNormGated` executes unfused eager ops. We added 14 atomic-free, 0-spill Triton kernels in `halo/kernels/mamba2_ssd.py`, wired for `nemotron_h` in `halo/models/families/nemotron_h.py` (gated by `HALO_NEMOTRON_MAMBA_KERNELS`, default on) with RNG-isolated load-time warm-ups in `halo/models/kernel_warmups.py`:

- **Fused Mamba-2 SSD chunk scan (forward + backward):** runs bf16/fp16 TensorCore contractions with fp32 accumulation, native in-kernel `seq_idx` document isolation (zero host sync on training rows), double-float `(da_hi, da_lo)` decay differences, subtraction-free `dA` gradients, strided input reads directly off the split `projected_states`/`conv1d` views, and recomputed intra-chunk `CB` so forward activation peak memory drops sharply.
- **Fused grouped gated RMSNorm:** fuses SiLU gating, per-group variance/rsqrt, and weight multiply in forward and backward with zero-copy strided reads of the split `gate` slice.

## Result

Pending official 8× B300 `compare.py` sweep against `f954f04cc568610049f7ce008da531ad5d620661`.

## How to reproduce

Pending official 8× B300 reference row selection.

## What it builds on

nothing

## Limits

Scoped to Nemotron-H Mamba-2 mixers on CUDA bf16/fp16 (fp32 scan calls stay on the eager per-group path and log once on global rank 0); `causal_conv1d`, MoE, and attention layers are unchanged.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
