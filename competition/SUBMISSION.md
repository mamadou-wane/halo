# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: none
- Team lead: `@mamadou-wane`
- Branch of the public fork that holds the final code: sub/opt-hf-data-processing

## What changed and why

We added a portable, auto-compiled C bulk data-preparation backend (`halo/data/pipeline/bulk_tokenization.py`, `native_bpe_*.c`, `native_parquet.c`, `native_bfd_pack.c`, `unicode_tables.py`) wired into `prepare_dataset_tool.py`, `tokenization.py`, `coordinated_map.py`, and `loading.py`. On supported BPE (byte-level, and SentencePiece-style with byte fallback) tokenizers, the native encoder, direct Parquet text reader, and best-fit-decreasing (BFD) packer replace `tokenizer_backend: hf` while producing bit-identical token IDs and packed training batches (verified by `batch_digests` on every repeat). Unsupported tokenizers or Parquet layouts log one `WARNING` per reason and fall back to stock Hugging Face / Arrow.

## Result

Measured on commit `4a04d427602cb3ef4416836b04bbe34e4ee5ab3e` against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` via `compare.py run --repeats 3` on 16 pinned CPUs (`0-15`, HF Jobs `h200` Xeon Platinum 8581C / 8488C hosts, 1 discarded warm-up + 3 interleaved repeats per side, `HuggingFaceFW/fineweb-edu` `sample-10BT` 100000 rows, rev `87f09149`). Every row below passed all 4 kit checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) on every repeat.

- **Main row (`qwen3-4b-data-processing-cpu16`, job `6b16c527`):** `3531.3 -> 66313.0 rows/s`, **`18.7785x`** (`+1777.85%`); launch-to-exit median `41.5 -> 14.8 s` (warm-up `14.7 s`), saving `26.8 s` in clock and `26.7 s` end-to-end; CPU-s/core/s `0.70 -> 0.35`.

| Reference row (all on commit `4a04d427` vs `db5cca3f`, 16 pinned CPUs) | Unit | Base | Head | Gain |
| --- | --- | ---: | ---: | ---: |
| **Main:** `qwen3-4b-data-processing-cpu16` (`6b16c527`) | `rows/s` | `3531.3` | `66313.0` | **`18.7785x`** |
| Extra: `qwen3-4b-tokenization-cpu16` (`6b10e976`) | `text-tokens/s` | `3635381.9` | `97338511.4` | **`26.7753x`** |
| Extra: `nemotron-3.5-lightning-tokenization-cpu16` (`6b116cbd`) | `text-tokens/s` | `4151018.2` | `49919332.2` | `12.0258x` |
| Extra: `inkling2-small-tokenization-cpu16` (`6b10e976`) | `text-tokens/s` | `4143886.4` | `48118760.5` | `11.6120x` |
| Extra: `gpt-oss-20b-tokenization-cpu16` (`6b116cbd`) | `text-tokens/s` | `3754476.8` | `43553825.6` | `11.6005x` |
| Extra: `mistral-small-4-tokenization-cpu16` (`6b117b10`) | `text-tokens/s` | `3894785.7` | `45120098.0` | `11.5847x` |
| Extra: `gemma4-26b-a4b-tokenization-cpu16` (`6b116cbd`) | `text-tokens/s` | `3085339.2` | `29955813.6` | `9.7091x` |
| Extra: `muse-glimmer-30b-tokenization-cpu16` (`6b13689b`) | `text-tokens/s` | `3943536.7` | `36530144.8` | `9.2633x` |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

CPU-only row (`run.gpus: 1`, `run.hardware: ""` per FAQ); one cold launch runs on 16 pinned CPUs in under `1` minute (~`14.8` s head, ~`41.5` s base). Full base-vs-head comparison (`compare.py run qwen3-4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`) finishes in `308.4` s (`wall_seconds` in the artifact); the HF job that ran it took ~`320` s (`8` launches).

## What it builds on

Nothing (`builds_on: []`). All C and Python code was written from scratch inside Halo.

## Limits

- `Qwen3.5` (`Qwen3_5Tokenizer`, whose regex adds `\p{M}`) declines the native bulk path with one `WARNING` and falls back bit-identically to Hugging Face `AutoTokenizer`.
- Unsupported Parquet encodings/layouts (any compression other than Snappy or none, for example ZSTD or GZIP, non-string, nested, empty, int32 offset overflow) or a missing C compiler warn once and fall back bit-identically to stock Arrow/HF.
- CPU-only data preparation optimization; does not accelerate GPU training steps (eligible for up to `85` of `100` rubric points).
- `run.hardware` is empty per FAQ "What goes in `run.hardware` for a CPU-only row, and where do you rerun it?" ("Leave it empty."); absolute throughput varies with host CPU SKU.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
