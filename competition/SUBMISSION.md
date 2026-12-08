# Submission

<!-- One page at most. Keep in step with submission.yaml; state no number the manifest omits. -->

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: none
- Team lead: `@mamadou-wane`
- Branch of the public fork that holds the final code: sub/opt-hf-data-processing

## What changed and why

We built a portable, cold-compiled 16-TU C11 bulk data-preparation backend (`halo/data/pipeline/bulk_tokenization.py`, `native_bpe_*.c`, `native_parquet_*.c`, `native_fused_pq_bpe.c`, `native_bfd_pack.c`, `unicode_tables.py`) wired into `prepare_dataset_tool.py`, `preparation.py`, `tokenization.py`, `coordinated_map.py`, and `loading.py`. On supported BPE (byte-level, and SentencePiece-style with byte fallback) specs, `LazyNativeTokenizer` defers `AutoTokenizer` loading on the text fast path, all 16 C units compile in parallel inside the cold window, a single-pass fused C pipeline decodes Snappy Parquet pages directly into BPE and deterministic best-fit-decreasing (BFD) packing with a tokenizer-scoped deterministic fingerprint, and an 8-shard parallel Arrow IPC writer emits a standard `datasets` layout. Token IDs and packed batches match `tokenizer_backend: hf` bit-identically (`batch_digests` pass every repeat). Unsupported tokenizers or Parquet layouts materialize `AutoTokenizer` or warn once and fall back bit-identically.

## Result

All 12 rows below were measured on exact commit `a2ef17c712ce87b4c3ee339fdf4bccddb729a3b0` against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` via `compare.py run --repeats 3` on 16 pinned CPUs (`0-15`, `1` warm-up + `3` interleaved repeats/side, `HuggingFaceFW/fineweb-edu` `sample-10BT` 100000 rows, rev `87f09149`). Every row passed all 4 kit checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) every repeat (`halo/`, `tests/`, and `agent-docs/` are byte-identical to `a2ef17c7`).

- **Main row (`qwen3-4b-data-processing-cpu16`, Xeon Platinum 8488C `h200`, `6b1835dc`):** `3387.8 -> 169204.7 rows/s`, **`49.9459x`** (`+4894.59%`); cold clock median `29.518 -> 0.591 s` (warm-up/median `1.00`); launch-to-exit `44.9 -> 16.4 s` (saving `28.9 s` clock / `28.5 s` E2E); CPU-s/core/s `0.72 -> 0.66`.

| Reference row (16 pinned CPUs, commit `a2ef17c7`, vs `db5cca3f`) | Host / Job | Unit | Base | Head | Gain |
| --- | --- | --- | ---: | ---: | ---: |
| **Main:** `qwen3-4b-data-processing-cpu16` | Xeon (`6b1835dc`) | `rows/s` | `3387.8` | `169204.7` | **`49.9459x`** |
| Extra: `qwen3-4b-tokenization-cpu16` | Xeon (`6b1835dc`) | `text-tokens/s` | `3652073.9` | `181585565.6` | **`49.7212x`** |
| Extra: `inkling2-small-data-processing-cpu16` | EPYC (`6b1835dd`) | `rows/s` | `3161.2` | `47081.0` | `14.8936x` |
| Extra: `gpt-oss-20b-data-processing-cpu16` | EPYC (`6b1835dd`) | `rows/s` | `3214.9` | `47125.4` | `14.6583x` |
| Extra: `nemotron-3.5-lightning-data-processing-cpu16` | EPYC (`6b1835dd`) | `rows/s` | `3212.3` | `42211.9` | `13.1406x` |
| Extra: `mistral-small-4-data-processing-cpu16` | EPYC (`6b1835dd`) | `rows/s` | `3463.6` | `32226.9` | `9.3045x` |
| Extra: `muse-glimmer-30b-tokenization-cpu16` | EPYC (`6b1835dd`) | `text-tokens/s` | `3164486.8` | `45744331.7` | `14.4555x` |
| Extra: `inkling2-small-tokenization-cpu16` | EPYC (`6b1835dd`) | `text-tokens/s` | `3515019.5` | `49966282.0` | `14.2151x` |
| Extra: `gemma4-26b-a4b-tokenization-cpu16` | EPYC (`6b1835dd`) | `text-tokens/s` | `3016660.6` | `42116683.7` | `13.9614x` |
| Extra: `gpt-oss-20b-tokenization-cpu16` | EPYC (`6b1835dd`) | `text-tokens/s` | `3291016.4` | `43872684.0` | `13.3310x` |
| Extra: `nemotron-3.5-lightning-tokenization-cpu16` | EPYC (`6b1835dd`) | `text-tokens/s` | `3727426.8` | `41026108.2` | `11.0065x` |
| Extra: `mistral-small-4-tokenization-cpu16` | EPYC (`6b1835dd`) | `text-tokens/s` | `3594855.1` | `31803416.3` | `8.8469x` |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

CPU-only row (`run.gpus: 1`, `run.hardware: ""` per FAQ); one cold launch runs on 16 pinned CPUs in under `1` minute (~`16.4` s head, ~`44.9` s base). Full 3-repeat comparison (`compare.py run qwen3-4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`) took `320.4` s (`wall_seconds`); combined with `qwen3-4b-tokenization-cpu16` (`259.2` s), HF job `6b1835dc` ran `601` s (`~$0.83` est. HF credit).

## What it builds on

Nothing (`builds_on: []`). All C and Python code was written from scratch inside Halo.

## Limits

- `Qwen3.5` (`Qwen3_5Tokenizer`), chat/VLM processors, and `trust_remote_code` tokenizers decline the lazy native path and materialize Hugging Face `AutoTokenizer` bit-identically.
- Unsupported Parquet layouts (compressions other than Snappy/none, non-string/nested/empty columns, int32 offset overflow, invalid UTF-8) or a missing C compiler warn once and fall back bit-identically.
- CPU-only optimization (does not speed up GPU steps; capped at `85` of `100` rubric points). `run.hardware` is empty per FAQ because throughput varies with host CPU SKU. Trajectories are not submitted.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
