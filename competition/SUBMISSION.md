# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/opt-meta-muse-glimmer

## What changed and why

Muse Glimmer 30B runs with `use_liger_kernel: false`, leaving its centered `(1 + w)` sandwich RMSNorms, residual adds, weightless QK-norm + RoPE/NoPE, SwiGLU/attention-gate elementwise ops, LoRA dropout masks, and 4-pass logit softcap as unfused eager PyTorch ops. We added dedicated Triton kernels in `halo/kernels/muse_glimmer.py` and `halo/kernels/fused_lora.py`, wired only for `muse_glimmer` via `halo/models/families/muse_glimmer.py` (with `HALO_MUSE_GLIMMER_KERNELS` and `HALO_FUSED_LORA` switches), plus RNG-isolated load-time kernel warm-ups in `halo/models/kernel_warmups.py`. The kernels fuse the sandwich RMSNorms + residuals, QK-norm + query scaling + RoPE/NoPE in coalesced `[B, S, H, D]` layout, shared-input 2/3-way LoRA projections and SwiGLU/sigmoid-gate + stateless Philox4x32-10 LoRA dropout, and in-place bf16/fp16 logit softcap without touching any sensitive path or non-Muse model.

## Result

Pending official 3-repeat `compare.py` sweep against `f954f04cc568610049f7ce008da531ad5d620661` on 1× B300 (`muse-glimmer-30b-sft-lora-1gpu`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 8192x1
```

1× B300 GPU; runtime to be recorded from the `compare.py` sweep.

## What it builds on

nothing

## Limits

Scoped to Muse Glimmer (`muse_glimmer`); in-place logit softcap runs on bf16/fp16 only (fp32 logits stay eager to stay compatible with Liger CE's in-place backward); fused LoRA uses stateless Philox4x32-10 dropout masks when `lora_dropout > 0`, which are statistically equivalent to `nn.Dropout` at the same probability but draw different individual drop masks than PyTorch's eager dropout.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
