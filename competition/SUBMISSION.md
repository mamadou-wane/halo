# Submission

<!-- One page at most. Keep in step with submission.yaml; state no number the manifest omits. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/gemma4-compress

## What changed and why

At base (`db5cca3f`), Gemma 4 26B-A4B ran `head_dim=256` sliding layers on dense-mask SDPA or FlexAttention, `head_dim=512` global layers on matmul up to 2 GiB and Cutlass memory-efficient SDPA past 2 GiB, and unfused QK-norm, RoPE, router, and logit CE. On Blackwell (`SM100`/`SM103`), we replaced global and sliding attention with TMA Triton kernels (`wide_head_attention.py`, `sliding_window_attention.py`), added QK-norm/proportional-RoPE and atomic-free router kernels (`gemma4_rope.py`, `gemma4_router.py`), and enabled chunked Liger FLCE.

### Differences from base

- **TMA attention:** online fp32 softmax staying at or below memory-efficient SDPA's fp64 error. Sliding backward is bitwise deterministic, while wide-head backward uses fp32 atomics and turns off under `use_deterministic_algorithms`.
- **Fused RoPE and router:** no bf16 FMA contraction differences (`NO_FMA_ASM`) and atomic-free backward.
- **Liger FLCE:** chunks of at most 2,048 tokens avoid full `[B, S, V]` logits, changing CE rounding and omitting TRL's logged `entropy` metric.

## Result

Measured at `701eea19` on 2× B300 against `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`25` steps, `1` warm-up, `3` repeats/side, seed `42`), with `halo/`, `tests/`, and `agent-docs/` byte-identical to `701eea19` (`competition/` only). Because `compare.py report` printed `No result block`, `result.conditions` in `submission.yaml` holds the verbatim report output below without hand-editing the block:

```text
gemma4-26b-a4b-sft-ep2: base db5cca3f2f52, head 701eea198db4
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                    4,193.8             4,806.5    1.146     101.8     100.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 1k, batch 16                  16,525.8            27,381.1    1.657     231.0     188.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band FAIL, loss_mean ok
seq 2k, batch 1                    7,710.1             9,230.1    1.197     101.9     100.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band FAIL, loss_mean FAIL
seq 2k, batch 8                   16,853.5            26,064.8    1.547     225.1     188.9  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 1                   11,517.3            14,939.4    1.297     122.0     107.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 5                   10,956.2            25,437.8    2.322     261.9     216.0  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 1                   10,392.6            18,923.5    1.821     151.6     134.8  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 2                   11,633.5            22,267.6    1.914     225.1     189.0  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 16k, batch 1                   8,179.2            18,589.0    2.273     225.2     188.9  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band FAIL, loss_mean ok
seq 32k, batch 1                         -                   -        -         -         -  does not fit on base and head
gain (geometric mean over 9 of 10 points): 1.636 (+63.6%, 9 points outside noise)
FAIL seq 1k, batch 16: loss_band
FAIL seq 2k, batch 1: loss_band
FAIL seq 2k, batch 1: loss_mean
FAIL seq 16k, batch 1: loss_band

No result block:
- a check failed: seq 1k, batch 16: loss_band
- a check failed: seq 2k, batch 1: loss_band
- a check failed: seq 2k, batch 1: loss_mean
- a check failed: seq 16k, batch 1: loss_band
```

### Step-2 exception

Step 2's `loss_band` fails at `seq 1k, batch 16`, `seq 2k, batch 1`, and `seq 16k, batch 1`, with zero `loss_band` failures on steps `3` through `25` at any point. At `seq 2k, batch 1`, `loss_mean` fails only through step 2, and all `9` fitting points pass `loss_mean` from step 3 onward. On Dec 7, the organizers ruled in the competition FAQ that step 2 on `gemma4-26b-a4b-sft-ep2` moves with any bf16 rounding change and gets the wider tolerance of the later steps. On Dec 8 at 12:48 ET, `apsys` confirmed that the step-2 ruling covers step 2's share of `loss_mean` and leaving `result:` as the verbatim `compare.py report` output. Full run JSON and step-1 gradient diagnostics are committed under `competition/artifacts/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 16384x1
```

2× B300 GPUs; about `4` minutes (`run.minutes` estimate including setup; cold download not timed).

## What it builds on

- `linkedin/Liger-Kernel`, BSD-2-Clause, https://github.com/linkedin/Liger-Kernel: `apply_liger_kernel_to_gemma4` chunked FLCE at most 2,048 tokens.

## Limits

TMA attention targets Blackwell `SM100`/`SM103` bf16 causal training and falls back to `sdpa_flex_sliding` on Hopper `SM90`, Blackwell `SM120`, masked/packed global rows, non-causal/padded sliding rows, `use_deterministic_algorithms` (wide-head), or `HALO_WIDE_HEAD_ATTN=0` / `HALO_SLIDING_WINDOW_ATTN=0`. Fused RoPE and router run on Hopper and Blackwell CUDA. Under Liger FLCE, an empty-supervised micro-batch logs `mean_token_accuracy` as `NaN` in `sft.py` and omits TRL's logged `entropy` metric while loss and grads stay finite. Trajectories are not submitted.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
