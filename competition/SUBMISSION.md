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

Muse Glimmer 30B runs with `use_liger_kernel: false`, leaving its centered `(1 + w)` sandwich RMSNorms, residual adds, weightless QK-norm + RoPE/NoPE, SwiGLU/sigmoid gates, LoRA dropout, and 4-pass logit softcap as eager PyTorch ops. We added Triton kernels in `halo/kernels/muse_glimmer.py` and `halo/kernels/fused_lora.py`, wired only for `muse_glimmer` in `halo/models/families/muse_glimmer.py` (`HALO_MUSE_GLIMMER_KERNELS` / `HALO_FUSED_LORA` switches) with RNG-isolated warm-ups in `halo/models/kernel_warmups.py`.

### Differences from base

- **Stateless Philox4x32-10 LoRA dropout (`halo/kernels/fused_lora.py`):** the row inherits TRL's `lora_dropout: 0.05` default, so this path is live. Seeds come from `torch.randint` on the CPU RNG (advancing CPU RNG per LoRA layer while leaving CUDA RNG unchanged) and produce statistically equivalent masks that differ element-by-element from `nn.Dropout`.
- **RNG-isolated warm-ups (`halo/models/kernel_warmups.py`):** wraps `warm_registered_kernels` in `torch.random.fork_rng` on the active CUDA device so load-time compilation preserves training RNG state.
- **LoRA `addmm_` epilogue and shared-input `dx` (`halo/kernels/fused_lora.py`):** folds LoRA outputs via `out.addmm_` and accumulates shared-input `dx` via `dx.addmm_` (plus fused fp32 masked addition when `lora_dropout > 0`).
- **Fused SwiGLU and sigmoid attention gate (`halo/kernels/fused_lora.py`):** runs in every layer on the row, computing `silu(gate) * up` and `sigmoid(gate) * attn` in fp32 with one cast (eager rounds the activation first) and both input grads in fp32 from one upstream grad.
- **Single-rounding fp32 QK-norm + RoPE (`halo/kernels/muse_glimmer.py`):** runs QK RMSNorm, query scaling, and rotary math in fp32 with one cast on store, and computes `dq`/`dk` in fp32 with one rounding.
- **Logit softcap (`halo/kernels/muse_glimmer.py`):** evaluates `tanh` via `2 * sigmoid(2 * x * mult / cap) - 1` in fp32, overwrites bf16/fp16 logits in-place, and derives backward from stored `y` (`t = y / cap`).
- **Fused centered RMSNorm + residual sandwich (`halo/kernels/muse_glimmer.py`):** forward keeps eager's rounding points (norm then add) with different reduction order and `tl.rsqrt`; backward keeps the residual grad in fp32 across the sandwich (one rounding vs two bf16 adds), and on the LoRA row, the post-attention norm backward reads that unrounded fp32 residual gradient.
- **Full-FT sandwich norm weight grads (`halo/kernels/muse_glimmer.py`):** when norm weights require grads (unused on the LoRA row), backward runs deterministic CTA-strided fp32 reductions via `_centered_rmsnorm_bwd_kernel`.

## Result

Pending official 3-repeat `compare.py` sweep against `f954f04cc568610049f7ce008da531ad5d620661` on 1× B300 (`muse-glimmer-30b-sft-lora-1gpu`). The result was measured at `cedee18c`. The later trim commit leaves every kernel source and launch on the row unchanged: it removes comments, tests, doc wording, the unused standalone centered-norm patch, and Python checks the row always passes or never takes.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 8192x1
```

1× B300 GPU; runtime to be recorded from the `compare.py` sweep.

## What it builds on

nothing

## Limits

Scoped to Muse Glimmer (`muse_glimmer`); in-place logit softcap runs on bf16/fp16 only (fp32 logits stay eager for Liger CE's in-place backward).

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
