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

Muse Glimmer 30B runs with `use_liger_kernel: false`, leaving its centered `(1 + w)` sandwich RMSNorms, residual adds, weightless QK-norm + RoPE/NoPE, SwiGLU/sigmoid gates, LoRA dropout, and 4-pass logit softcap as eager PyTorch ops. We added Triton kernels in `halo/kernels/muse_glimmer.py` and `halo/kernels/fused_lora.py`, wired only for `muse_glimmer` in `halo/models/families/muse_glimmer.py` with `HALO_MUSE_GLIMMER_KERNELS` and `HALO_FUSED_LORA` switches plus RNG-isolated warm-ups in `halo/models/kernel_warmups.py`.

### Differences from base

- **Stateless Philox4x32-10 LoRA dropout (`halo/kernels/fused_lora.py`):** the row inherits TRL's `lora_dropout: 0.05` default, so this path is live. Seeds come from `torch.randint` on the CPU RNG, advancing CPU RNG per LoRA layer while leaving CUDA RNG unchanged, and produce statistically equivalent masks that differ element-by-element from `nn.Dropout`.
- **RNG-isolated warm-ups (`halo/models/kernel_warmups.py`):** wraps `warm_registered_kernels` in `torch.random.fork_rng` on the active CUDA device so load-time compilation preserves training RNG state.
- **LoRA `addmm_` epilogue and shared-input `dx` (`halo/kernels/fused_lora.py`):** folds LoRA outputs via `out.addmm_` and accumulates shared-input `dx` via `dx.addmm_`, adding fused fp32 masked addition when `lora_dropout > 0`.
- **Fused SwiGLU and sigmoid attention gate (`halo/kernels/fused_lora.py`):** runs in every layer on the row, computing `silu(gate) * up` and `sigmoid(gate) * attn` in fp32 with one cast where eager rounds the activation first, and computes both input gradients in fp32 from one upstream gradient.
- **Single-rounding fp32 QK-norm + RoPE (`halo/kernels/muse_glimmer.py`):** runs QK RMSNorm, query scaling, and rotary math in fp32 with one cast on store, and computes `dq`/`dk` in fp32 with one rounding.
- **Logit softcap (`halo/kernels/muse_glimmer.py`):** evaluates `tanh` via `2 * sigmoid(2 * x * mult / cap) - 1` in fp32, overwrites bf16/fp16 logits in-place, and derives backward from stored `y` via `t = y / cap`.
- **Fused centered RMSNorm + residual sandwich (`halo/kernels/muse_glimmer.py`):** forward keeps eager's rounding points, norm then add, with different reduction order and `tl.rsqrt`. Backward keeps the residual gradient in fp32 across the sandwich with one rounding instead of two bf16 adds, and on the LoRA row, the post-attention norm backward reads that unrounded fp32 residual gradient.
- **Full-FT sandwich norm weight gradients (`halo/kernels/muse_glimmer.py`):** when norm weights require gradients (unused on the LoRA row), backward runs deterministic CTA-strided fp32 reductions via `_centered_rmsnorm_bwd_kernel`.

## Result

On 1× B300 against `f954f04cc568610049f7ce008da531ad5d620661` over 25 steps with 1 warm-up and 3 repeats/side at seed 42: **4,297.8 to 6,373.9 tokens/s/GPU (1.4831×, +48.31%)** geomean over all 11 points, with all 7 kit checks passing every repeat and equal peak memory at every point. The result was measured at `cedee18c`. The later trim commit leaves all 19 `@triton.jit` functions AST-identical (8 signatures reformatted) and every launch on the row unchanged. It removes only comments, tests, doc wording, the unused standalone centered-norm patch, and Python checks the row always passes or never takes.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak mem base/head (GiB) |
|---|---:|---:|---:|
| seq 1k, batch 1 | 2,997.7 | 4,270.4 | 61.0 / 61.0 |
| seq 1k, largest batch (32) | 4,680.0 | 7,167.6 | 165.9 / 165.9 |
| seq 2k, batch 1 | 3,962.0 | 5,747.9 | 64.4 / 64.4 |
| seq 2k, largest batch (16) | 4,649.3 | 7,073.7 | 165.9 / 165.9 |
| seq 4k, batch 1 | 4,331.3 | 6,362.2 | 71.2 / 71.2 |
| seq 4k, largest batch (12) | 4,568.4 | 6,924.9 | 220.0 / 220.0 |
| seq 8k, batch 1 | 4,445.1 | 6,556.0 | 84.7 / 84.7 |
| seq 8k, largest batch (7) | 4,533.7 | 6,843.0 | 247.1 / 247.1 |
| seq 16k, batch 1 | 4,514.0 | 6,633.1 | 111.8 / 111.8 |
| seq 16k, largest batch (3) | 4,505.5 | 6,710.9 | 220.0 / 220.0 |
| seq 32k, batch 1 (= largest batch 1) | 4,409.4 | 6,442.9 | 165.9 / 165.9 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 8192x1
```

1× B300 GPU; ~1.1 min per warm launch on cached model and data; cold download not timed.

## What it builds on

nothing

## Limits

Scoped to Muse Glimmer (`muse_glimmer`); in-place logit softcap runs on bf16/fp16 only, while fp32 logits stay eager for Liger CE's in-place backward.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
