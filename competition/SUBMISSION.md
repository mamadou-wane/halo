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

We built a portable, cold-compiled 16-TU C11 bulk data-preparation backend (`halo/data/pipeline/bulk_tokenization.py`, `native_bpe_*.c`, `native_parquet_*.c`, `native_fused_pq_bpe.c`, `native_bfd_pack.c`, `unicode_tables.py`) wired into `prepare_dataset_tool.py`, `preparation.py`, `tokenization.py`, `coordinated_map.py`, and `loading.py`. On supported BPE (byte-level, and SentencePiece-style with byte fallback) tokenizers, `LazyNativeTokenizer` defers `AutoTokenizer` loading on the text fast path, the 16 C translation units compile in parallel inside the cold window, a single-pass fused C pipeline decodes Snappy Parquet pages directly into BPE and deterministic best-fit-decreasing (BFD) packing with a deterministic dataset fingerprint, and an 8-shard parallel Arrow IPC writer emits a standard `datasets` layout. Token IDs and packed training batches remain bit-identical to `tokenizer_backend: hf` (verified by `batch_digests` on every repeat). Unsupported tokenizers or Parquet layouts materialize `AutoTokenizer` or log one `WARNING` per reason and fall back bit-identically to stock Arrow / Hugging Face.

## Result

Measured on commit `e76230594b1067480957270492055a733e7a0ae5` against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` via `compare.py run --repeats 3` on 16 pinned CPUs (`0-15`, HF Jobs `h200` job `6b1713ced4e4160c761c1e60` on Xeon Platinum 8488C, 192 CPUs visible; 1 discarded warm-up + 3 interleaved repeats per side, `HuggingFaceFW/fineweb-edu` `sample-10BT` 100000 rows, rev `87f09149`). Every row below passed all 4 kit checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) on every repeat.

- **Main row (`qwen3-4b-data-processing-cpu16`, `e7623059`, job `6b1713ce`):** `3314.7 -> 136425.6 rows/s`, **`41.1583x`** (`+4015.83%`); timed clock median `30.169 -> 0.733 s` (`load 0.311 s`, `fused parquet+tokenize+pack 0.400 s`, `write 0.021 s`; warm-up `0.733 s`, ratio `1.00`); launch-to-exit median `46.8 -> 17.8 s` (warm-up `17.6 s`), saving `29.4 s` in clock and `29.0 s` end-to-end; CPU-s/core/s `0.71 -> 0.62`.

| Reference row (16 pinned CPUs, vs `db5cca3f`) | Commit | Unit | Base | Head | Gain |
| --- | --- | --- | ---: | ---: | ---: |
| **Main:** `qwen3-4b-data-processing-cpu16` (`6b1713ce`) | `e7623059` | `rows/s` | `3314.7` | `136425.6` | **`41.1583x`** |
| Extra: `qwen3-4b-tokenization-cpu16` (`6b1713ce`) | `e7623059` | `text-tokens/s` | `3579397.4` | `158404447.2` | **`44.2545x`** |
| Extra: `nemotron-3.5-lightning-tokenization-cpu16` (`6b116cbd`) | `4a04d427` | `text-tokens/s` | `4151018.2` | `49919332.2` | `12.0258x` |
| Extra: `inkling2-small-tokenization-cpu16` (`6b10e976`) | `4a04d427` | `text-tokens/s` | `4143886.4` | `48118760.5` | `11.6120x` |
| Extra: `gpt-oss-20b-tokenization-cpu16` (`6b116cbd`) | `4a04d427` | `text-tokens/s` | `3754476.8` | `43553825.6` | `11.6005x` |
| Extra: `mistral-small-4-tokenization-cpu16` (`6b117b10`) | `4a04d427` | `text-tokens/s` | `3894785.7` | `45120098.0` | `11.5847x` |
| Extra: `gemma4-26b-a4b-tokenization-cpu16` (`6b116cbd`) | `4a04d427` | `text-tokens/s` | `3085339.2` | `29955813.6` | `9.7091x` |
| Extra: `muse-glimmer-30b-tokenization-cpu16` (`6b13689b`) | `4a04d427` | `text-tokens/s` | `3943536.7` | `36530144.8` | `9.2633x` |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

CPU-only row (`run.gpus: 1`, `run.hardware: ""` per FAQ); one cold launch runs on 16 pinned CPUs in under `1` minute (~`17.8` s head, ~`46.8` s base). Full base-vs-head comparison (`compare.py run qwen3-4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`) finishes in `305.5` s (`wall_seconds` in the artifact across `8` launches); combined with `qwen3-4b-tokenization-cpu16` (`264.4` s), HF job `6b1713ce` ran `591` s (`~$0.82` est. HF credit).

## What it builds on

Nothing (`builds_on: []`). All C and Python code was written from scratch inside Halo.

## Limits

- `Qwen3.5` (`Qwen3_5Tokenizer`, whose regex adds `\p{M}`), chat/VLM processors, and `trust_remote_code` tokenizers decline the lazy native path and materialize Hugging Face `AutoTokenizer` bit-identically.
- Unsupported Parquet encodings/layouts (any compression other than Snappy or none, for example ZSTD or GZIP, non-string, nested, empty, int32 offset overflow) or a missing C compiler warn once and fall back bit-identically to stock Arrow/HF.
- The two Qwen3-4B rows are frozen at `e7623059`; the six other cross-family tokenization artifacts remain frozen from ancestor `4a04d427`, while all 7 families are verified bit-exact locally on `e7623059`.
- CPU-only data preparation optimization; does not accelerate GPU training steps (eligible for up to `85` of `100` rubric points).
- `run.hardware` is empty per FAQ "What goes in `run.hardware` for a CPU-only row, and where do you rerun it?" ("Leave it empty."); absolute throughput varies with host CPU SKU.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
