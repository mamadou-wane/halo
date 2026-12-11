# Submission

<!-- One page at most. Keep in step with submission.yaml; state no number the manifest omits. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category: sft-step-time
- Reference row: gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal
- Team lead: @mamadou-wane
- Branch of the public fork that holds the final code: feat/gemma4-dp

## What changed and why

At base `db5cca3f`, Gemma 4 26B-A4B ran `head_dim=256` sliding layers on SDPA/FlexAttention, `head_dim=512` global layers on matmul up to 2 GiB or memory-efficient SDPA past 2 GiB, and unfused QK-norm, RoPE, router, and CE. On Blackwell `SM100`/`SM103`, we added TMA Triton kernels (`wide_head_attention.py`, `sliding_window_attention.py`), fused QK-norm/proportional-RoPE and atomic-free router kernels (`gemma4_rope.py`, `gemma4_router.py`), and chunked Liger FLCE.

For CPU data prep under `halo/data/`, we added a fused C11 SentencePiece BPE worker (`native_bpe_sp_worker.c`, `native_bpe_sp_piece.c`) with per-thread L1 plus lock-free shared L2 caches, fused Snappy Parquet reads, and parallel BFD packing. Training paths outside `halo/data/` stay byte-identical to `701eea19`.

### Differences from base

- **TMA attention:** online fp32 softmax within memory-efficient SDPA's fp64 error; wide-head backward uses fp32 atomics, sliding backward is deterministic.
- **RoPE and router:** `NO_FMA_ASM`, atomic-free backward.
- **Liger FLCE:** chunks up to 2,048 tokens avoid `[B, S, V]` logits, changing CE rounding and omitting `entropy`.
- **Native CPU data prep:** bit-exact IDs and packed rows (`batch_digests` passed); Hugging Face fallback on probe mismatch.

## Result

SFT measured at `701eea19` on 2× B300 vs `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`25` steps, `1` warm-up, `3` repeats, seed `42`). All `6` `sft-ep2` lengths `1024` to `32768` build and load SHA-256 identically to `be7359a3`. `result.conditions` holds the verbatim report:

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

Step 2 fails `loss_band` at `1k×16`, `2k×1`, and `16k×1`, with zero failures on steps `3` to `25`. At `2k×1`, `loss_mean` fails only via step 2, and all `9` points pass from step 3. On Dec 7, the FAQ gave step 2 the later-step tolerance; on Dec 8 at 12:48 ET, `apsys` confirmed that covers step 2's share of `loss_mean` and keeping `result:` verbatim.

### Stacked CPU phases

Measured at `167314ed` vs `db5cca3f` on `16` pinned AMD EPYC `7R13` CPUs, `halo:blackwell-1.3.0`, `gcc 13.3.0`, `3` repeats. All `4` checks passed: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`.

- `gemma4-26b-a4b-data-processing-cpu16`: `2,876.6` to `144,092.2 rows/s`, **50.091x**, `+4,909.1%`, `34.763 s` to `0.694 s` median.
- `gemma4-26b-a4b-tokenization-cpu16`: `3,046,465.9` to `149,037,203.9 text-tokens/s`, **48.921x**, `+4,792.1%`, `33.983 s` to `0.695 s` median.

Artifacts: `competition/artifacts/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 16384x1
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base db5cca3f --repeats 3
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --base db5cca3f --repeats 3
```

SFT: 2× B300, about `4` min. CPU rows: `16` pinned x86 CPUs on `halo:blackwell-1.3.0`.

## What it builds on

- `linkedin/Liger-Kernel`, BSD-2-Clause, https://github.com/linkedin/Liger-Kernel: `apply_liger_kernel_to_gemma4` chunked FLCE up to 2,048 tokens.

## Limits

TMA attention targets Blackwell `SM100`/`SM103` bf16 causal training and falls back to `sdpa_flex_sliding` on `SM90`/`SM120`, masked/packed global rows, non-causal sliding rows, `use_deterministic_algorithms`, or `HALO_WIDE_HEAD_ATTN=0` / `HALO_SLIDING_WINDOW_ATTN=0`. Liger FLCE logs `NaN` `mean_token_accuracy` on empty-supervised batches and omits `entropy`. Native CPU BPE needs `gcc`/`cc` and falls back to Hugging Face on unsupported configs, probe mismatches, or `HALO_NATIVE_BPE=0`. Trajectories are not submitted.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
