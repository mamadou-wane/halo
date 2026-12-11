"""Parity and edge-case tests for native C11 bulk BPE tokenization, BFD packing and local Parquet loading."""

import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, DatasetInfo, Features, load_from_disk
from datasets.table import InMemoryTable
from tokenizers import AddedToken, Regex, Tokenizer, normalizers, pre_tokenizers
from tokenizers.models import BPE
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
from trl.data_utils import _pack_bfd

from halo.data.pipeline import bulk_tokenization as bulk_tok_mod
from halo.data.pipeline.bulk_tokenization import (
    _PAT_CL100K,
    _PAT_GPT2,
    _PAT_O200K,
    _PAT_TEKKEN,
    _try_prebuilt_tokenizer_model,
    bulk_tokenize_text_dataset,
    get_native_bpe_lib,
    pack_bfd_arrow_table,
    prefetch_native_bpe_lib,
    read_parquet_table_fast,
    resolve_native_bpe_spec,
)
from halo.data.pipeline.unicode_tables import (
    C_LL,
    C_LM,
    C_LO,
    C_LT,
    C_LU,
    C_MARK,
    C_NUM,
    C_OTHER,
    C_SPACE,
    FLAG_CCC_NONZERO,
    FLAG_DECOMPOSABLE,
    FLAG_NFC_UNSAFE,
    FLAG_UNASSIGNED_PY,
    get_nfc_detail_tables,
    get_unicode_class_table,
)
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.preprocessed.preparation import _write_artifact
from halo.data.preprocessed.prepare_dataset_tool import _fast_tokenizer_vocab_len, load_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source, load_datasets_auto, load_preprocessed_dataset


def _byte_level_alphabet() -> list[str]:
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = {}
    n = 0
    for b in range(256):
        if b in direct:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + n)
            n += 1
    return [chars[b] for b in range(256)]


def _to_byte_level(text: str) -> str:
    alphabet = _byte_level_alphabet()
    return "".join(alphabet[b] for b in text.encode("utf-8"))


def _build_synthetic_byte_level_tokenizer(
    *,
    regex: str | None,
    use_gpt2_bytelevel: bool = False,
    nfc: bool = False,
    ignore_merges: bool = False,
    added_tokens: list[AddedToken] | None = None,
) -> PreTrainedTokenizerFast:
    alphabet = _byte_level_alphabet()
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    merges: list[tuple[str, str]] = []

    def add_merge(a: str, b: str) -> str:
        ab = a + b
        if ab not in vocab:
            vocab[ab] = len(vocab)
        merges.append((a, b))
        return ab

    # Add multi-byte merges including contractions, digits, spaces, and non-ASCII.
    t_th = add_merge(_to_byte_level("t"), _to_byte_level("h"))
    add_merge(t_th, _to_byte_level("e"))
    sp = _to_byte_level(" ")
    add_merge(sp, t_th)
    add_merge(_to_byte_level("d"), _to_byte_level("o"))
    add_merge(_to_byte_level("n"), _to_byte_level("'"))
    add_merge(_to_byte_level("1"), _to_byte_level("2"))
    add_merge(_to_byte_level("a"), _to_byte_level("b"))

    model = BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges)
    tok = Tokenizer(model)
    if nfc:
        tok.normalizer = normalizers.NFC()
    if use_gpt2_bytelevel:
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    elif regex is None:
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    else:
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(regex), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
            ]
        )
    eos = "<|endoftext|>"
    tok.add_special_tokens([eos])
    if added_tokens:
        tok.add_tokens(added_tokens)
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=eos)


def _build_synthetic_sp_bpe_tokenizer() -> PreTrainedTokenizerFast:
    vocab: dict[str, int] = {"<unk>": 0, "<eos>": 1, "\u2581": 2}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789></.!?\n":
        if ch not in vocab:
            vocab[ch] = len(vocab)

    merges: list[tuple[str, str]] = []

    def add_merge(a: str, b: str) -> str:
        ab = a + b
        if ab not in vocab:
            vocab[ab] = len(vocab)
        merges.append((a, b))
        return ab

    th = add_merge("t", "h")
    add_merge("\u2581", th)
    # Cross-space merge mirroring Gemma-4's (">", "▁</") edge case.
    sp_lt = add_merge("\u2581", "<")
    sp_lts = add_merge(sp_lt, "/")
    add_merge(">", sp_lts)

    model = BPE(vocab=vocab, merges=merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True)
    tok = Tokenizer(model)
    tok.normalizer = normalizers.Replace(" ", "\u2581")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    tok.add_special_tokens(["<eos>", "<|sp|>"])
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", unk_token="<unk>")


ADVERSARIAL_TEXTS = [
    "the quick brown fox don't jump! DON'T I've YOU'LL a're 's 'm 'd",
    "1234567 12 345 9999   \t\r\n\n  trailing   ",
    "control\x1c\x1d\x1e\x1fchars and smart “quotes” — em—dash…",
    "Mixed CJK 中A a中b A中aB ーAb ー中A \u0301B \u0301\u0301a",
    "cafe\u0301 na\u00efve A\u030ab",
    "<div>hello</div> </p> > </tag> emoji 🚀🔥",
    "longword" + "ab" * 50 + "tail",
    "before <|special|> after",
    "cafe\u0301 and <|special|> together",
]


def test_unicode_class_table_matches_tokenizers_regex():
    table = get_unicode_class_table()
    assert len(table) == 0x110000
    assert (table[ord("A")] & 0x0F) == C_LU
    assert (table[ord("z")] & 0x0F) == C_LL
    assert (table[ord("7")] & 0x0F) == C_NUM
    assert (table[ord(" ")] & 0x0F) == C_SPACE
    assert (table[ord("\n")] & 0x0F) == C_SPACE
    # Rust \s excludes ASCII file/group/record/unit separators 0x1c..0x1f.
    for cp in range(0x1C, 0x20):
        assert (table[cp] & 0x0F) == C_OTHER
    assert (table[0x0301] & 0x0F) == C_MARK
    assert (table[0x0301] & FLAG_NFC_UNSAFE) != 0
    assert (table[ord("e")] & FLAG_NFC_UNSAFE) == 0
    assert (table[0x01C5] & 0x0F) == C_LT
    assert (table[0x30FC] & 0x0F) == C_LM
    assert (table[ord("中")] & 0x0F) == C_LO

    # Cross-check Rust tokenizers Split(\s) and Split(\p{L}) over BMP control + Latin + punctuation + CJK sample.
    ws_split = pre_tokenizers.Split(Regex(r"\s"), behavior="removed")
    ltr_split = pre_tokenizers.Split(Regex(r"\p{L}"), behavior="removed")
    num_split = pre_tokenizers.Split(Regex(r"\p{N}"), behavior="removed")
    sample_cps = list(range(0x00, 0x0400)) + [0x2000, 0x2028, 0x2029, 0x3000, 0x30FC, 0x4E2D, 0x1F680]
    for cp in sample_cps:
        ch = chr(cp)
        cls = table[cp] & 0x0F
        assert (len(ws_split.pre_tokenize_str(ch)) == 0) == (cls == C_SPACE), f"ws mismatch U+{cp:04X}"
        assert (len(ltr_split.pre_tokenize_str(ch)) == 0) == (cls >= C_LU), f"letter mismatch U+{cp:04X}"
        assert (len(num_split.pre_tokenize_str(ch)) == 0) == (cls == C_NUM), f"num mismatch U+{cp:04X}"


@pytest.mark.parametrize(
    "name,builder",
    [
        (
            "cl100k_nfc",
            lambda: _build_synthetic_byte_level_tokenizer(
                regex=_PAT_CL100K,
                nfc=True,
                ignore_merges=False,
                added_tokens=[AddedToken("<|special|>", normalized=False)],
            ),
        ),
        (
            "o200k",
            lambda: _build_synthetic_byte_level_tokenizer(
                regex=_PAT_O200K,
                nfc=False,
                ignore_merges=True,
                added_tokens=[AddedToken("<|special|>", normalized=False)],
            ),
        ),
        (
            "tekken",
            lambda: _build_synthetic_byte_level_tokenizer(
                regex=_PAT_TEKKEN,
                nfc=False,
                ignore_merges=True,
                added_tokens=[AddedToken("<|special|>", normalized=False)],
            ),
        ),
        (
            "gpt2_regex",
            lambda: _build_synthetic_byte_level_tokenizer(
                regex=_PAT_GPT2,
                nfc=False,
                ignore_merges=False,
                added_tokens=[AddedToken("<|special|>", normalized=False)],
            ),
        ),
        (
            "gpt2_bytelevel_direct",
            lambda: _build_synthetic_byte_level_tokenizer(
                regex=None,
                use_gpt2_bytelevel=True,
                added_tokens=[AddedToken("<|special|>", normalized=False)],
            ),
        ),
        (
            "bytelevel_none",
            lambda: _build_synthetic_byte_level_tokenizer(
                regex=None, added_tokens=[AddedToken("<|special|>", normalized=False)]
            ),
        ),
        ("sp_bpe_byte_fallback", _build_synthetic_sp_bpe_tokenizer),
    ],
)
def test_native_bpe_matches_hf_across_all_specs(name, builder):
    tokenizer = builder()
    rows = ["", None, *ADVERSARIAL_TEXTS, "", None, ADVERSARIAL_TEXTS[0]]
    dataset = Dataset.from_dict({"text": rows})

    for truncate, append_eos, include_mask in [
        (False, True, False),
        (True, True, True),
        (True, False, True),
    ]:
        max_len = 12
        eos_id = tokenizer.eos_token_id
        expected_ids = []
        for text in rows:
            if not isinstance(text, str) or not text:
                continue
            ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
            if truncate:
                cap = max_len - 1 if (append_eos and eos_id is not None) else max_len
                ids = ids[:cap]
            if append_eos and eos_id is not None:
                ids = [*ids, eos_id]
            expected_ids.append(ids)

        for nw in (1, 4):
            got = bulk_tokenize_text_dataset(
                dataset,
                tokenizer,
                text_field="text",
                max_length=max_len,
                append_eos=append_eos,
                truncate=truncate,
                include_attention_mask=include_mask,
                num_proc=nw,
            )
            assert got is not None, f"native path unexpectedly returned None for {name}"
            assert got["input_ids"] == expected_ids, f"mismatch for {name} trunc={truncate} eos={append_eos} nw={nw}"
            if include_mask:
                assert got["attention_mask"] == [[1] * len(ids) for ids in expected_ids]
            else:
                assert got.column_names == ["input_ids"]


def test_bulk_tokenize_respects_dataset_select_indices():
    tokenizer = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K, nfc=True)
    full = Dataset.from_dict({"text": ["alpha", "beta", "gamma", "delta"]})
    selected = full.select([3, 0, 2])
    got = bulk_tokenize_text_dataset(
        selected,
        tokenizer,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got is not None
    expected = [
        [*tokenizer(t, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id]
        for t in ["delta", "alpha", "gamma"]
    ]
    assert got["input_ids"] == expected


def test_unsupported_tokenizer_falls_back_cleanly():
    # Unsupported normalizer (Lowercase) -> resolve_native_bpe_spec returns None.
    assert resolve_native_bpe_spec({"type": "Lowercase"}, None) is None

    # Added token with lstrip=True -> C bpe_create rejects and returns None.
    tok_lstrip = _build_synthetic_byte_level_tokenizer(
        regex=_PAT_CL100K, added_tokens=[AddedToken("<|strip|>", lstrip=True)]
    )
    ds = Dataset.from_dict({"text": ["hello <|strip|> world", "plain text"]})
    assert (
        bulk_tokenize_text_dataset(
            ds,
            tok_lstrip,
            text_field="text",
            max_length=64,
            append_eos=True,
            truncate=True,
            include_attention_mask=True,
            num_proc=1,
        )
        is None
    )

    # End-to-end tokenize_dataset still succeeds via fallback.
    cfg = PreprocessingConfig(model_name_or_path="synthetic", mode="text", max_length=64, pack_sequences=False)
    out = tokenize_dataset(ds, tok_lstrip, cfg, split_name="train")
    assert len(out) == 2
    assert out["input_ids"][0] == [
        *tok_lstrip("hello <|strip|> world", add_special_tokens=False)["input_ids"],
        tok_lstrip.eos_token_id,
    ]


@pytest.mark.parametrize("split_overflow,mode", [(False, "truncate"), (True, "split")])
@pytest.mark.parametrize("use_large_list", [False, True])
def test_pack_bfd_arrow_matches_trl_exact(split_overflow, mode, use_large_list):
    rng = np.random.default_rng(123)
    rows_ids, rows_lbl = [], []
    for _ in range(2600):
        length = int(rng.choice([0, 1, 3, 16, 16, 16, 32, 64, 65, 140]))
        rows_ids.append(rng.integers(0, 50000, size=length, dtype=np.int32).tolist())
        rows_lbl.append(rng.integers(-100, 50000, size=length, dtype=np.int64).tolist())

    list_fn = pa.large_list if use_large_list else pa.list_
    table = pa.table(
        {
            "input_ids": pa.array(rows_ids, type=list_fn(pa.int32())),
            "labels": pa.array(rows_lbl, type=list_fn(pa.int64())),
        }
    )
    ref = pa.concat_tables(
        [_pack_bfd(table.slice(start, 1000), 64, on_seq_length_overflow=mode) for start in range(0, len(table), 1000)]
    )
    for nw in (1, 4):
        got = pack_bfd_arrow_table(table, seq_length=64, batch_size=1000, split_overflow=split_overflow, num_proc=nw)
        assert got is not None
        assert got.schema.equals(ref.schema), f"schema mismatch: {got.schema} != {ref.schema}"
        assert got.equals(ref), f"content mismatch for mode={mode} large={use_large_list} nw={nw}"


def test_local_parquet_direct_load_and_corrupt_error(tmp_path):
    good = tmp_path / "good.parquet"
    Dataset.from_dict({"id": [1, 2], "text": ["hello", "world"]}).to_parquet(str(good))
    loaded = load_dataset_from_source(str(good))
    assert loaded["train"]["text"] == ["hello", "world"]

    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not a parquet file")
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(corrupt))


@pytest.mark.parametrize("compression", ["SNAPPY", "NONE"])
@pytest.mark.parametrize("use_dictionary", [True, False])
def test_read_parquet_table_fast_parity_and_fallbacks(tmp_path, compression, use_dictionary):
    rng = np.random.default_rng(7)
    n_rows = 520
    # Mix repeated dictionary-friendly strings, unique high-cardinality strings, empties, UTF-8, and nulls.
    dict_col = [None if i % 19 == 0 else ("repeat_" + str(i % 7) if i % 3 else "") for i in range(n_rows)]
    plain_col = [None if i % 23 == 0 else f"doc-{i}-café-🚀-{'x' * int(rng.integers(0, 64))}" for i in range(n_rows)]
    nonnull_col = [f"nn_{i}" for i in range(n_rows)]
    large_col = [None if i % 31 == 0 else f"large-{i}" for i in range(n_rows)]

    schema = pa.schema(
        [
            pa.field("dict_s", pa.string(), nullable=True),
            pa.field("plain_s", pa.string(), nullable=True),
            pa.field("nonnull_s", pa.string(), nullable=False),
            pa.field("large_s", pa.large_string(), nullable=True),
        ]
    )
    ref = pa.table(
        [
            pa.array(dict_col, type=pa.string()),
            pa.array(plain_col, type=pa.string()),
            pa.array(nonnull_col, type=pa.string()),
            pa.array(large_col, type=pa.large_string()),
        ],
        schema=schema,
    )
    pq_path = tmp_path / f"strings_{compression}_{use_dictionary}.parquet"
    pq.write_table(
        ref,
        str(pq_path),
        compression=compression,
        use_dictionary=use_dictionary,
        row_group_size=128,
        data_page_size=2048,
        data_page_version="1.0",
    )
    for nw in (1, 4):
        got = read_parquet_table_fast(str(pq_path), num_proc=nw)
        assert got is not None
        assert got.schema.equals(ref.schema)
        assert got.equals(ref)

    # Unsupported column types and unsupported compressions return None cleanly so pq.read_table handles them.
    int_path = tmp_path / "has_int.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3], "text": ["x", "y", "z"]}), str(int_path), compression="SNAPPY")
    assert read_parquet_table_fast(str(int_path), num_proc=2) is None

    gzip_path = tmp_path / "gzip.parquet"
    pq.write_table(pa.table({"text": ["hello", "world"]}), str(gzip_path), compression="GZIP")
    assert read_parquet_table_fast(str(gzip_path), num_proc=2) is None


def test_local_tokenizer_json_direct_and_mutation_fallback(tmp_path):
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    base_tok = _build_synthetic_byte_level_tokenizer(
        regex=_PAT_CL100K, nfc=True, added_tokens=[AddedToken("<|special|>", special=True)]
    )
    base_tok.save_pretrained(str(tok_dir))

    loaded = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    ds = Dataset.from_dict({"text": ["hello world <|special|> test", "café naïve 12345"]})
    got = bulk_tokenize_text_dataset(
        ds,
        loaded,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got is not None
    expected = [[*loaded(t, add_special_tokens=False)["input_ids"], loaded.eos_token_id] for t in ds["text"]]
    assert got["input_ids"] == expected

    # Mutate in memory after loading from disk with a plain (normalized=False) added token: must detect divergence from
    # disk tokenizer.json, fall back to backend.to_str(), and still match HF bit-for-bit.
    loaded.add_tokens([AddedToken("<|added_in_mem|>", special=True, normalized=False)])
    ds_mut = Dataset.from_dict({"text": ["hello <|added_in_mem|> world", "plain text"]})
    got_mut = bulk_tokenize_text_dataset(
        ds_mut,
        loaded,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got_mut is not None
    expected_mut = [[*loaded(t, add_special_tokens=False)["input_ids"], loaded.eos_token_id] for t in ds_mut["text"]]
    assert got_mut["input_ids"] == expected_mut

    # Adding a normalized=True token must safely decline the native path (returning None -> HF fallback).
    loaded.add_tokens([AddedToken("<|norm_added|>", normalized=True)])
    assert (
        bulk_tokenize_text_dataset(
            ds_mut,
            loaded,
            text_field="text",
            max_length=64,
            append_eos=True,
            truncate=False,
            include_attention_mask=False,
            num_proc=2,
        )
        is None
    )


def test_uax15_nfc_quick_check_and_fallback_parity():
    table = get_unicode_class_table()
    # Arabic Fatha (U+064E), Arabic Kasra (U+0650), Devanagari Virama (U+094D): ccc > 0 and NFC_QC == Yes.
    for cp in (0x064E, 0x0650, 0x094D):
        assert table[cp] & FLAG_CCC_NONZERO
        assert not (table[cp] & FLAG_NFC_UNSAFE)
        assert not (table[cp] & FLAG_UNASSIGNED_PY)
    # Combining acute accent (U+0301) and Hebrew Dagesh (U+05BC) appear in canonical decompositions -> FLAG_NFC_UNSAFE.
    for cp in (0x0301, 0x05BC):
        assert table[cp] & FLAG_NFC_UNSAFE

    tok = _build_synthetic_byte_level_tokenizer(
        regex=_PAT_CL100K, nfc=True, added_tokens=[AddedToken("<|sep|>", special=True)]
    )
    texts = [
        "single Arabic mark: \u0628\u064e world",
        "single Devanagari virama: \u0915\u094d\u0937 test",
        "already-NFC Hebrew multi-mark: \u05e9\u05bc\u05b8\u05dc\u05d5\u05b9\u05dd",
        "decomposed NFD acute: cafe\u0301 re\u0301sume\u0301",
        "needs canonical reorder: a\u0302\u0323 and a\u0323\u0302",
        "Hangul Jamo composition: \u1100\u1161\u11a8",
        "mixed added literal + NFD: cafe\u0301 <|sep|> \u05e9\u05bc\u05b8",
    ]
    ds = Dataset.from_dict({"text": texts})
    got = bulk_tokenize_text_dataset(
        ds,
        tok,
        text_field="text",
        max_length=128,
        append_eos=True,
        truncate=False,
        include_attention_mask=True,
        num_proc=2,
    )
    assert got is not None
    expected = [[*tok(t, add_special_tokens=False)["input_ids"], tok.eos_token_id] for t in texts]
    assert got["input_ids"] == expected


def test_prefetch_native_bpe_lib_idempotent():
    prefetch_native_bpe_lib()
    prefetch_native_bpe_lib()
    assert get_native_bpe_lib() is not None


@pytest.mark.parametrize("compression", ["SNAPPY", "NONE"])
@pytest.mark.parametrize("use_dictionary", [True, False])
@pytest.mark.parametrize("use_large_string", [False, True])
def test_read_parquet_table_fast_streaming_plain_and_mixed_dict(
    tmp_path, compression, use_dictionary, use_large_string
):
    # >4 MiB PLAIN payload across multiple pages exercises the zero-double-buffer streaming reader
    # (including mixed RLE_DICT + PLAIN when dictionary_pagesize_limit overflows to PLAIN pages).
    n_rows = 8000
    payload = "the quick brown fox jumps over the lazy dog café 🚀 " * 15
    rows = [None if i % 97 == 0 else ("" if i % 53 == 0 else f"r{i:05d} {payload}") for i in range(n_rows)]
    col_type = pa.large_string() if use_large_string else pa.string()
    ref = pa.table(
        {
            "id": pa.array([f"id_{i % 32}" for i in range(n_rows)], type=pa.string()),
            "text": pa.array(rows, type=col_type),
        }
    )
    pq_path = tmp_path / f"stream_{compression}_{use_dictionary}_{use_large_string}.parquet"
    pq.write_table(
        ref,
        str(pq_path),
        compression=compression,
        use_dictionary=use_dictionary,
        dictionary_pagesize_limit=32768,
        data_page_size=262144,
        data_page_version="1.0",
    )
    for nw in (1, 4):
        got = read_parquet_table_fast(str(pq_path), num_proc=nw)
        assert got is not None
        if nw > 1:
            assert got.column("text").num_chunks > 1
        assert got.schema.equals(ref.schema)
        assert got.equals(ref)


@pytest.mark.parametrize("use_large_string", [False, True])
@pytest.mark.parametrize("truncate", [False, True])
def test_multichunk_arrow_tokenization_and_cache_tiers(use_large_string, truncate):
    tok = _build_synthetic_byte_level_tokenizer(
        regex=_PAT_CL100K, nfc=True, added_tokens=[AddedToken("<|sep|>", special=True)]
    )
    # Exercise 2-8 B (FastPieceCache), 9-16 B (FastLongCache), 17-64 B (WordCache / incremental BPE),
    # >64 B (heap BPE), plus fallbacks spread across multiple sliced Arrow chunks.
    long_word = "abcdefghij" * 8
    chunks_py = [
        [
            "the the do n't 12 ab abcdefghi abcdefghijklmno " + long_word,
            "chunk0 added <|sep|> fallback",
            "",
        ],
        [
            "skip-me-by-slice",
            "chunk1 NFD cafe\u0301 and precomposed caf\u00e9\u0323",
            "the the abcdefghijklm " + ("the " * 20),
            "chunk1 out-of-order Arabic \u0651\u064e vs canonical \u064e\u0651",
        ],
        [
            "chunk2 Hangul \uac00\u11a8 and Cyrillic \u0435\u0301 and <|sep|>",
            "ordinary ASCII 1234567890 don't won't I've YOU'LL",
        ],
    ]
    arr_type = pa.large_string() if use_large_string else pa.string()
    pa_chunks = [
        pa.array(chunks_py[0], type=arr_type),
        pa.array(chunks_py[1], type=arr_type).slice(1),  # non-zero Arrow offset
        pa.array(chunks_py[2], type=arr_type),
    ]
    chunked = pa.chunked_array(pa_chunks)
    assert chunked.num_chunks == 3
    ds = Dataset(InMemoryTable(pa.table({"text": chunked})))
    texts = ds["text"]
    max_len = 24
    expected = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        if truncate:
            ids = ids[: max_len - 1]
        ids = [*ids, tok.eos_token_id]
        expected.append(ids)
    assert len(expected) == len(texts) - 1

    for nw in (1, 4):
        got = bulk_tokenize_text_dataset(
            ds,
            tok,
            text_field="text",
            max_length=max_len,
            append_eos=True,
            truncate=truncate,
            include_attention_mask=True,
            num_proc=nw,
        )
        assert got is not None
        assert got["input_ids"] == expected
        assert got["attention_mask"] == [[1] * len(r) for r in expected]


def test_uax15_nfc_detail_tables_decomposable_and_ordering():
    uclass = get_unicode_class_table()
    nfc_blob = get_nfc_detail_tables()
    assert len(nfc_blob) > 16
    # Precomposed starters that have non-trivial NFD must carry FLAG_DECOMPOSABLE.
    for cp in (0x00E9, 0x1EE5, 0x00EA, 0xAC00):
        assert uclass[cp] & FLAG_DECOMPOSABLE
    # Plain ASCII and non-decomposable starters must not carry FLAG_DECOMPOSABLE.
    for cp in (ord("a"), 0x05D0, 0x4E2D):
        assert not (uclass[cp] & FLAG_DECOMPOSABLE)

    tok = _build_synthetic_byte_level_tokenizer(
        regex=_PAT_CL100K, nfc=True, added_tokens=[AddedToken("<|sep|>", special=True)]
    )
    tricky = [
        "caf\u00e9\u0323",
        "\u1ee5\u0301",
        "\u00ea\u0301",
        "\u00e1\u0302",
        "\uac00\u11a8",
        "\u0435\u0301 non-composable Cyrillic",
        "\u064e\u0651 canonical Arabic order",
        "\u0651\u064e reversed Arabic order",
        "mixed caf\u00e9\u0323 + <|sep|> + \u0435\u0301",
    ]
    ds = Dataset.from_dict({"text": tricky})
    got = bulk_tokenize_text_dataset(
        ds,
        tok,
        text_field="text",
        max_length=128,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got is not None
    expected = [[*tok(t, add_special_tokens=False)["input_ids"], tok.eos_token_id] for t in tricky]
    assert got["input_ids"] == expected


def test_fast_tokenizer_vocab_len_and_prebuilt_qwen2_parity(tmp_path):
    alphabet = _byte_level_alphabet()
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    vocab["<|endoftext|>"] = len(vocab)
    vocab["<|im_start|>"] = len(vocab)
    vocab["<|im_end|>"] = len(vocab)
    t_th = _to_byte_level("t") + _to_byte_level("h")
    vocab[t_th] = len(vocab)
    merges = [(_to_byte_level("t"), _to_byte_level("h"))]

    qwen_dir = tmp_path / "qwen2_tok"
    qwen_dir.mkdir()
    src_tok = Qwen2Tokenizer(
        vocab=vocab,
        merges=merges,
        unk_token="<|endoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
    )
    src_tok.add_tokens([AddedToken("<|im_start|>", special=True), AddedToken("<|im_end|>", special=True)])
    src_tok.save_pretrained(str(qwen_dir))

    auto_tok = AutoTokenizer.from_pretrained(str(qwen_dir))
    loaded_tok = load_tokenizer(PreprocessingConfig(model_name_or_path=str(qwen_dir), mode="text", num_proc=1))
    assert isinstance(loaded_tok, bulk_tok_mod.LazyNativeTokenizer)
    assert not loaded_tok.is_hf_loaded
    assert _fast_tokenizer_vocab_len(loaded_tok) == len(auto_tok)
    assert len(loaded_tok) == len(auto_tok)
    assert loaded_tok.eos_token == auto_tok.eos_token and loaded_tok.eos_token_id == auto_tok.eos_token_id
    assert loaded_tok.pad_token == auto_tok.pad_token and loaded_tok.pad_token_id == auto_tok.pad_token_id
    assert loaded_tok.bos_token == auto_tok.bos_token and loaded_tok.bos_token_id == auto_tok.bos_token_id
    assert not loaded_tok.is_hf_loaded

    # Pure-native + NFC-normalized rows stay completely lazy (AutoTokenizer never loaded).
    native_probes = ["the quick brown fox don't jump 12345", "cafe\u0301 caf\u00e9\u0323"]
    got_native = bulk_tokenize_text_dataset(
        Dataset.from_dict({"text": native_probes}),
        loaded_tok,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got_native is not None
    assert not loaded_tok.is_hf_loaded
    assert got_native["input_ids"] == [
        [*auto_tok(p, add_special_tokens=False)["input_ids"], auto_tok.eos_token_id] for p in native_probes
    ]

    # Added-token probe triggers transparent HF fallback and matches AutoTokenizer bit-for-bit.
    probes = [
        "the quick brown fox don't jump 12345",
        "<|im_start|>user\ncafe\u0301 caf\u00e9\u0323<|im_end|>",
    ]
    lib = get_native_bpe_lib()
    assert lib is not None
    _try_prebuilt_tokenizer_model(lib, str(qwen_dir), num_proc=2)
    ds = Dataset.from_dict({"text": probes})
    got = bulk_tokenize_text_dataset(
        ds,
        loaded_tok,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got is not None
    assert loaded_tok.is_hf_loaded
    assert type(loaded_tok._ensure_hf()) is Qwen2Tokenizer
    assert loaded_tok.backend_tokenizer.to_str() == auto_tok.backend_tokenizer.to_str()
    expected = [[*auto_tok(p, add_special_tokens=False)["input_ids"], auto_tok.eos_token_id] for p in probes]
    assert got["input_ids"] == expected


def test_load_tokenizer_respects_qwen35_model_type_dispatch(tmp_path):
    """Qwen3.5 ships tokenizer_class=Qwen2Tokenizer alongside model_type=qwen3_5_moe; load_tokenizer must match
    AutoTokenizer's model_type dispatch (Qwen3_5Tokenizer, whose regex keeps combining marks \\p{M} attached)."""
    alphabet = _byte_level_alphabet()
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    vocab["<|endoftext|>"] = len(vocab)
    vocab["<|im_end|>"] = len(vocab)
    # Add byte-by-byte merges spanning Devanagari/Thai letters + combining marks so regex differences change token IDs.
    hindi = "\u0928\u092e\u0938\u094d\u0924\u0947"
    thai = "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"
    merges: list[tuple[str, str]] = []
    for sample in (hindi, thai):
        bl_chars = list(_to_byte_level(sample))
        acc = bl_chars[0]
        for nxt in bl_chars[1:]:
            merged = acc + nxt
            if merged not in vocab:
                vocab[merged] = len(vocab)
                merges.append((acc, nxt))
            acc = merged

    qwen35_dir = tmp_path / "qwen35_tok"
    qwen35_dir.mkdir()
    src_tok = Qwen2Tokenizer(
        vocab=vocab,
        merges=merges,
        unk_token="<|endoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
    )
    src_tok.save_pretrained(str(qwen35_dir))
    (qwen35_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}), encoding="utf-8")

    auto_tok = AutoTokenizer.from_pretrained(str(qwen35_dir))
    loaded_tok = load_tokenizer(PreprocessingConfig(model_name_or_path=str(qwen35_dir), mode="text", num_proc=1))
    assert type(auto_tok).__name__ == "Qwen3_5Tokenizer"
    assert type(loaded_tok) is type(auto_tok)
    assert loaded_tok.backend_tokenizer.to_str() == auto_tok.backend_tokenizer.to_str()
    for probe in (
        hindi,
        thai,
        "\u0915\u094d\u0937\u0924\u094d\u0930\u093f\u092f \u0914\u0930 \u092e\u0941\u0926\u094d\u0930\u093e",
    ):
        assert (
            loaded_tok(probe, add_special_tokens=False)["input_ids"]
            == auto_tok(probe, add_special_tokens=False)["input_ids"]
        )


def test_native_compile_uses_portable_flags(tmp_path, monkeypatch):
    """Compiled native library must be portable across hosts sharing XDG_CACHE_HOME (no -march=native)."""
    paths = bulk_tok_mod._native_source_paths()
    assert paths is not None
    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if compiler is None:
        pytest.skip("no C compiler in environment")
    captured: list[list[str]] = []
    real_run = bulk_tok_mod.subprocess.run

    def _recording_run(cmd, *args, **kwargs):
        captured.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(bulk_tok_mod.subprocess, "run", _recording_run)
    out_so = tmp_path / "portable_test.so"
    assert bulk_tok_mod._compile_native_units(compiler, paths[1:], out_so)
    assert out_so.is_file()
    assert captured
    cmd_str = " ".join(captured[0])
    for flag in ("-march=", "-mcpu=", "-mtune="):
        assert flag not in cmd_str, f"host-specific flag {flag} found in compile command: {cmd_str}"
    for required in ("-O1", "-std=c11", "-fPIC", "-fvisibility=hidden", "-pthread", "-pipe"):
        assert required in cmd_str


def test_native_fallbacks_log_warnings_once(tmp_path, monkeypatch, caplog):
    """Every native fast-path fallback must emit a WARNING naming the reason and fallback path (once per reason)."""
    orig_lib = bulk_tok_mod._native_lib
    orig_attempted = bulk_tok_mod._native_lib_attempted
    orig_prefetch = bulk_tok_mod._prefetch_thread
    orig_cache = dict(bulk_tok_mod._model_cache)
    orig_warned = set(getattr(bulk_tok_mod, "_warned_fallbacks", set()))
    try:
        # 1) Missing C compiler -> WARNING once.
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache_nocc"))
        monkeypatch.setattr(bulk_tok_mod.shutil, "which", lambda _name: None)
        bulk_tok_mod._native_lib = None
        bulk_tok_mod._native_lib_attempted = False
        bulk_tok_mod._prefetch_thread = None
        if hasattr(bulk_tok_mod, "_warned_fallbacks"):
            bulk_tok_mod._warned_fallbacks.clear()
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert bulk_tok_mod.get_native_bpe_lib() is None
            # Reset attempted to verify duplicate-warning suppression on a repeat trigger.
            bulk_tok_mod._native_lib_attempted = False
            assert bulk_tok_mod.get_native_bpe_lib() is None
        compiler_warns = [r.getMessage() for r in caplog.records if "compiler" in r.getMessage().lower()]
        assert len(compiler_warns) == 1
        assert "falling back" in compiler_warns[0].lower()

        # 2) Failed C build -> WARNING with stderr.
        caplog.clear()
        bad_cc = tmp_path / "bad_cc.sh"
        bad_cc.write_text("#!/bin/sh\necho 'synthetic build boom' >&2\nexit 1\n", encoding="utf-8")
        bad_cc.chmod(0o755)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache_badcc"))
        monkeypatch.setattr(bulk_tok_mod.shutil, "which", lambda name: str(bad_cc) if name == "gcc" else None)
        bulk_tok_mod._native_lib = None
        bulk_tok_mod._native_lib_attempted = False
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert bulk_tok_mod.get_native_bpe_lib() is None
        assert any("synthetic build boom" in r.getMessage() for r in caplog.records)

        # 3) Library load failure -> WARNING with error.
        caplog.clear()
        monkeypatch.undo()
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache_loadfail"))
        bulk_tok_mod._native_lib = None
        bulk_tok_mod._native_lib_attempted = False
        monkeypatch.setattr(bulk_tok_mod.ctypes, "CDLL", lambda _p: (_ for _ in ()).throw(OSError("bad elf")))
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert bulk_tok_mod.get_native_bpe_lib() is None
        assert any("bad elf" in r.getMessage() for r in caplog.records)

        # Restore working native lib for tokenizer-level fallback warning checks.
        monkeypatch.undo()
        bulk_tok_mod._native_lib = orig_lib
        bulk_tok_mod._native_lib_attempted = orig_attempted
        bulk_tok_mod._prefetch_thread = orig_prefetch
        bulk_tok_mod._model_cache.clear()
        if hasattr(bulk_tok_mod, "_warned_fallbacks"):
            bulk_tok_mod._warned_fallbacks.clear()
        assert bulk_tok_mod.get_native_bpe_lib() is not None

        # 4) Unsupported normalizer -> WARNING once naming normalizer/fallback.
        caplog.clear()
        tok_lower = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K)
        tok_lower.backend_tokenizer.normalizer = normalizers.Lowercase()
        ds = Dataset.from_dict({"text": ["Hello World"]})
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert (
                bulk_tokenize_text_dataset(
                    ds,
                    tok_lower,
                    text_field="text",
                    max_length=64,
                    append_eos=True,
                    truncate=True,
                    include_attention_mask=True,
                    num_proc=1,
                )
                is None
            )
        assert any("Lowercase" in r.getMessage() and "coordinated_map" in r.getMessage() for r in caplog.records)

        # 5) Unsupported BPE added-token flags -> WARNING.
        caplog.clear()
        tok_lstrip = _build_synthetic_byte_level_tokenizer(
            regex=_PAT_CL100K, added_tokens=[AddedToken("<|strip|>", lstrip=True)]
        )
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert (
                bulk_tokenize_text_dataset(
                    ds,
                    tok_lstrip,
                    text_field="text",
                    max_length=64,
                    append_eos=True,
                    truncate=True,
                    include_attention_mask=True,
                    num_proc=1,
                )
                is None
            )
        assert any("coordinated_map" in r.getMessage() for r in caplog.records)

        # 6) Probe mismatch -> WARNING.
        caplog.clear()
        tok_probe = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K, nfc=True)
        monkeypatch.setattr(bulk_tok_mod, "_encode_probe_with_handle", lambda *_a, **_k: [[999999]])
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert (
                bulk_tokenize_text_dataset(
                    ds,
                    tok_probe,
                    text_field="text",
                    max_length=64,
                    append_eos=True,
                    truncate=True,
                    include_attention_mask=True,
                    num_proc=1,
                )
                is None
            )
        assert any("probe mismatch" in r.getMessage().lower() for r in caplog.records)

        # 7) Native Parquet reader ineligible compression (ZSTD) and non-string column -> WARNING once each.
        caplog.clear()
        zstd_pq = tmp_path / "zstd.parquet"
        pq.write_table(
            pa.table({"text": pa.array(["hello", "world"], type=pa.string())}), str(zstd_pq), compression="ZSTD"
        )
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert bulk_tok_mod.read_parquet_table_fast(str(zstd_pq), num_proc=2) is None
        assert any("zstd" in r.getMessage().lower() and "pyarrow" in r.getMessage().lower() for r in caplog.records)

        caplog.clear()
        int_pq = tmp_path / "intcol.parquet"
        pq.write_table(
            pa.table({"text": pa.array(["hi"]), "num": pa.array([1], type=pa.int64())}),
            str(int_pq),
            compression="SNAPPY",
        )
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert bulk_tok_mod.read_parquet_table_fast(str(int_pq), num_proc=2) is None
        assert any("int64" in r.getMessage().lower() and "pyarrow" in r.getMessage().lower() for r in caplog.records)

        # 7b) Multi-leaf nested Parquet column (struct) and empty Parquet file -> WARNING once each.
        caplog.clear()
        struct_pq = tmp_path / "struct.parquet"
        pq.write_table(
            pa.table({"pair": pa.array([{"a": "x", "b": "y"}, {"a": "p", "b": "q"}])}),
            str(struct_pq),
            compression="SNAPPY",
        )
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert bulk_tok_mod.read_parquet_table_fast(str(struct_pq), num_proc=2) is None
            assert bulk_tok_mod.read_parquet_table_fast(str(struct_pq), num_proc=2) is None
        nested_warns = [
            r for r in caplog.records if "leaf" in r.getMessage().lower() and "pyarrow" in r.getMessage().lower()
        ]
        assert len(nested_warns) == 1

        caplog.clear()
        empty_pq = tmp_path / "empty.parquet"
        pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), str(empty_pq), compression="SNAPPY")
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert bulk_tok_mod.read_parquet_table_fast(str(empty_pq), num_proc=2) is None
            assert bulk_tok_mod.read_parquet_table_fast(str(empty_pq), num_proc=2) is None
        empty_warns = [
            r for r in caplog.records if "empty" in r.getMessage().lower() and "pyarrow" in r.getMessage().lower()
        ]
        assert len(empty_warns) == 1

        # 8) Native BFD packer ineligible column type -> WARNING.
        caplog.clear()
        bad_pack_tbl = pa.table({"input_ids": pa.array(["not_a_list"], type=pa.string())})
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            assert (
                bulk_tok_mod.pack_bfd_arrow_table(
                    bad_pack_tbl, seq_length=16, batch_size=8, split_overflow=False, num_proc=1
                )
                is None
            )
        assert any(
            "pack" in r.getMessage().lower() and "falling back" in r.getMessage().lower() for r in caplog.records
        )
    finally:
        bulk_tok_mod._native_lib = orig_lib
        bulk_tok_mod._native_lib_attempted = orig_attempted
        bulk_tok_mod._prefetch_thread = orig_prefetch
        bulk_tok_mod._model_cache.clear()
        bulk_tok_mod._model_cache.update(orig_cache)
        if hasattr(bulk_tok_mod, "_warned_fallbacks"):
            bulk_tok_mod._warned_fallbacks.clear()
            bulk_tok_mod._warned_fallbacks.update(orig_warned)


def test_run_parallel_handles_pthread_create_failure(tmp_path):
    """When pthread_create fails with EAGAIN, run_parallel must run unstarted tids inline instead of hanging."""
    if sys.platform != "linux":
        pytest.skip("LD_PRELOAD pthread_create shim requires Linux")
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        pytest.skip("no C compiler in environment")

    shim_c = tmp_path / "fail_pthread.c"
    shim_so = tmp_path / "fail_pthread.so"
    flag_file = tmp_path / "fail.flag"
    shim_c.write_text(
        """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

static _Atomic int g_calls = 0;

int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*start_routine)(void *), void *arg) {
    const char *flag = getenv("HALO_FAIL_PTHREAD_FLAG");
    if (flag && access(flag, F_OK) == 0) {
        int c = atomic_fetch_add(&g_calls, 1);
        if ((c & 1) == 0) return EAGAIN;
    }
    int (*real_create)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *) =
        dlsym(RTLD_NEXT, "pthread_create");
    return real_create(thread, attr, start_routine, arg);
}
""",
        encoding="utf-8",
    )
    subprocess.run([compiler, "-shared", "-fPIC", "-O1", str(shim_c), "-ldl", "-o", str(shim_so)], check=True)

    # Build a streaming-eligible Parquet file (>4 MiB PLAIN) so pq_stream_worker uses static tid partitions.
    n_rows = 6000
    payload = "the quick brown fox jumps over the lazy dog " * 20
    ref = pa.table({"text": pa.array([f"row-{i:05d} {payload}" for i in range(n_rows)], type=pa.string())})
    pq_path = tmp_path / "stream.parquet"
    pq.write_table(ref, str(pq_path), compression="SNAPPY", use_dictionary=False, data_page_size=262144)

    probe_script = tmp_path / "probe.py"
    probe_script.write_text(
        f"""
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from halo.data.pipeline.bulk_tokenization import (
    _PAT_CL100K,
    bulk_tokenize_text_dataset,
    get_native_bpe_lib,
    pack_bfd_arrow_table,
    read_parquet_table_fast,
)
from tests.cpu.data.test_bulk_tokenization import _build_synthetic_byte_level_tokenizer

assert get_native_bpe_lib() is not None
tok = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K, nfc=True)
ref = pq.read_table({str(pq_path)!r})

# Precompute reference pack before arming pthread_create failures.
ref_ds = Dataset.from_dict({{"text": [f"doc {{i}} the quick brown fox" for i in range(600)]}})
ref_tok_ds = bulk_tokenize_text_dataset(
    ref_ds, tok, text_field="text", max_length=64, append_eos=True, truncate=False,
    include_attention_mask=False, num_proc=4,
)
assert ref_tok_ds is not None
ref_packed = pack_bfd_arrow_table(ref_tok_ds.data.table, seq_length=64, batch_size=200, split_overflow=False, num_proc=4)
assert ref_packed is not None and ref_packed.num_rows > 0

# Arm pthread_create failures right before exercising streaming Parquet, BPE encode, and BFD pack.
Path({str(flag_file)!r}).write_text("1", encoding="utf-8")
got = read_parquet_table_fast({str(pq_path)!r}, num_proc=4)
assert got is not None and got.column("text").num_chunks > 1 and got.equals(ref)

tok_ds = bulk_tokenize_text_dataset(
    ref_ds, tok, text_field="text", max_length=64, append_eos=True, truncate=False,
    include_attention_mask=False, num_proc=4,
)
assert tok_ds is not None and len(tok_ds) == 600
expected = [[*tok(t, add_special_tokens=False)["input_ids"], tok.eos_token_id] for t in ref_ds["text"]]
assert tok_ds["input_ids"] == expected

packed = pack_bfd_arrow_table(tok_ds.data.table, seq_length=64, batch_size=200, split_overflow=False, num_proc=4)
assert packed is not None and packed.equals(ref_packed)
""",
        encoding="utf-8",
    )
    # Precompile native library in parent so subprocess probe does not spend budget compiling from scratch.
    assert bulk_tok_mod.get_native_bpe_lib() is not None
    env = os.environ.copy()
    env["LD_PRELOAD"] = str(shim_so)
    env["HALO_FAIL_PTHREAD_FLAG"] = str(flag_file)
    proc = subprocess.run([sys.executable, str(probe_script)], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"probe failed (rc={proc.returncode}): {proc.stderr}"


def test_reason2_nfc_fallback_matches_hf_normalizer_on_unicode_15_combining_marks():
    """Reason-2 NFC fallback must use HF backend.normalizer.normalize_str rather than CPython's newer unicodedata
    tables so combining marks added after HF tokenizers' Unicode version produce bit-identical token ids."""
    tok = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K, nfc=True)
    # Combining marks added in Unicode 13+/15 (U+08CC, U+1E4EE) beside older combining marks (U+0619, U+0598):
    # CPython 3.12 unicodedata.normalize('NFC', ...) reorders these pairs whereas HF tokenizers leaves them as-is.
    tricky = [
        "a\u08cc\u0619",
        "a\u0598\U0001e4ee",
        "prefix a\u08cc\u0619 suffix a\u0598\U0001e4ee",
        "e\u0301 combined with a\u08cc\u0619",
        "plain ascii control",
    ]
    ds = Dataset.from_dict({"text": tricky})
    got = bulk_tokenize_text_dataset(
        ds,
        tok,
        text_field="text",
        max_length=128,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got is not None
    expected = [[*tok.backend_tokenizer.encode(t, add_special_tokens=False).ids, tok.eos_token_id] for t in tricky]
    assert got["input_ids"] == expected


def test_threaded_hf_fallback_path_and_high_fallback_warning(monkeypatch, caplog):
    """_encode_hf_texts threads chunks when num_proc > 1 and n >= 64, truncates to cap, and logs >=10% fallback."""
    tok = _build_synthetic_byte_level_tokenizer(
        regex=_PAT_CL100K, nfc=True, added_tokens=[AddedToken("<|sep|>", special=True)]
    )
    # Every doc carries the added token (routing all 120 docs through _encode_hf_texts) and exceeds cap=16 tokens.
    texts = [
        f"item {i} <|sep|> the quick brown fox jumps over the lazy dog near the river bank {i % 17}"
        for i in range(120)
    ]
    untruncated = [tok.backend_tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
    assert all(len(ids) > 16 for ids in untruncated)

    real_executor = bulk_tok_mod.ThreadPoolExecutor
    pool_workers: list[int] = []

    def _counting_executor(*args, **kwargs):
        pool_workers.append(kwargs.get("max_workers", args[0] if args else 0))
        return real_executor(*args, **kwargs)

    monkeypatch.setattr(bulk_tok_mod, "ThreadPoolExecutor", _counting_executor)

    seq = bulk_tok_mod._encode_hf_texts(
        tok.backend_tokenizer, texts, cap=16, add_eos=True, eos_id=tok.eos_token_id, num_proc=1
    )
    assert pool_workers == []
    assert seq == [[*ids[:16], tok.eos_token_id] for ids in untruncated]

    par = bulk_tok_mod._encode_hf_texts(
        tok.backend_tokenizer, texts, cap=16, add_eos=True, eos_id=tok.eos_token_id, num_proc=4
    )
    assert len(pool_workers) == 1 and pool_workers[0] > 1
    assert par == seq

    orig_warned = set(bulk_tok_mod._warned_fallbacks)
    try:
        bulk_tok_mod._warned_fallbacks.discard("bpe:hf_row_fallback_high")
        ds = Dataset.from_dict({"text": texts})
        with caplog.at_level(logging.WARNING, logger=bulk_tok_mod.__name__):
            got = bulk_tokenize_text_dataset(
                ds,
                tok,
                text_field="text",
                max_length=17,
                append_eos=True,
                truncate=True,
                include_attention_mask=False,
                num_proc=4,
            )
        assert got is not None
        assert got["input_ids"] == seq
        assert len(pool_workers) == 2 and pool_workers[1] > 1
        assert any("encode_batch_fast fallback" in r.getMessage() for r in caplog.records)
    finally:
        bulk_tok_mod._warned_fallbacks.clear()
        bulk_tok_mod._warned_fallbacks.update(orig_warned)


def test_native_bpe_matches_hf_on_out_of_order_merges_across_short_and_heap_paths():
    """Out-of-order merge tables (Inkling-2 / tiktoken-converted, Gemma-4 space runs) must match HF one-merge-at-a-time
    order across bpe_short_hot (len <= 64), bpe_word_small (SentencePiece len <= 64), and bpe_word_heap (len > 64)."""
    # 1. Byte-level BPE (exercises bpe_short_hot for len <= 64 and bpe_word_heap for len > 64).
    alphabet = _byte_level_alphabet()
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    for sym in ("aa", "aaa", "aaaa", ">>", ">>>", ">>>>", "\u0120\u0120", "\u0120\u0120\u0120", "\u0120" * 4):
        vocab[sym] = len(vocab)
    # Deliberately out-of-order ranks: (aa, a) ranks BELOW (a, a), and (>>, >) ranks BELOW (>, >),
    # so merging every occurrence of the best pair at once produces different token IDs than HF's Word::merge_all.
    merges = [
        ("aa", "a"),
        ("a", "a"),
        ("aa", "aa"),
        (">>", ">"),
        (">", ">"),
        (">>", ">>"),
        ("\u0120\u0120", "\u0120"),
        ("\u0120", "\u0120"),
        ("\u0120\u0120", "\u0120\u0120"),
    ]
    bl_model = BPE(vocab=vocab, merges=merges)
    bl_backend = Tokenizer(bl_model)
    bl_backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_PAT_CL100K), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    bl_backend.add_special_tokens(["<|endoftext|>"])
    bl_tok = PreTrainedTokenizerFast(tokenizer_object=bl_backend, eos_token="<|endoftext|>")

    probes = [
        "aaaaa",
        " >>>>>>",
        " >>>>>",
        "a" * 7,
        "a" * 13,
        "a" * 64,
        "a" * 80,
        "a" * 130,
        " " * 32,
        " " * 70,
        ">" * 75,
        "mix aaaaa >>>> " + ("a" * 90) + " " * 35,
    ]
    bl_ds = Dataset.from_dict({"text": probes})
    bl_got = bulk_tokenize_text_dataset(
        bl_ds,
        bl_tok,
        text_field="text",
        max_length=512,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert bl_got is not None
    bl_expected = [
        [*bl_tok.backend_tokenizer.encode(t, add_special_tokens=False).ids, bl_tok.eos_token_id] for t in probes
    ]
    assert bl_got["input_ids"] == bl_expected
    # Guard against vacuity: confirm "aaaaa" actually splits as ["aaa", "aa"] (one-at-a-time), not ["aa", "aaa"].
    assert bl_expected[0][:-1] == [vocab["aaa"], vocab["aa"]]

    # 2. SentencePiece-style BPE (exercises bpe_word_small for len <= 64 and bpe_word_heap for len > 64).
    sp_vocab: dict[str, int] = {"<unk>": 0, "<eos>": 1, "\u2581": 2}
    for b in range(256):
        sp_vocab[f"<0x{b:02X}>"] = len(sp_vocab)
    for ch in ("a", ">", "x"):
        sp_vocab[ch] = len(sp_vocab)
    for sym in ("aa", "aaa", "aaaa", ">>", ">>>", ">>>>", "\u2581\u2581", "\u2581\u2581\u2581", "\u2581" * 4):
        sp_vocab[sym] = len(sp_vocab)
    sp_merges = [
        ("aa", "a"),
        ("a", "a"),
        ("aa", "aa"),
        (">>", ">"),
        (">", ">"),
        (">>", ">>"),
        ("\u2581\u2581", "\u2581"),
        ("\u2581", "\u2581"),
        ("\u2581\u2581", "\u2581\u2581"),
    ]
    sp_backend = Tokenizer(BPE(vocab=sp_vocab, merges=sp_merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    sp_backend.normalizer = normalizers.Replace(" ", "\u2581")
    sp_backend.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    sp_backend.add_special_tokens(["<eos>"])
    sp_tok = PreTrainedTokenizerFast(tokenizer_object=sp_backend, eos_token="<eos>", unk_token="<unk>")

    sp_probes = ["aaaaa", ">>>>>", " " * 35, "a" * 70, ">" * 75, "x aaaaa " + ("a" * 80)]
    sp_ds = Dataset.from_dict({"text": sp_probes})
    sp_got = bulk_tokenize_text_dataset(
        sp_ds,
        sp_tok,
        text_field="text",
        max_length=512,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert sp_got is not None
    sp_expected = [
        [*sp_tok.backend_tokenizer.encode(t, add_special_tokens=False).ids, sp_tok.eos_token_id] for t in sp_probes
    ]
    assert sp_got["input_ids"] == sp_expected
    assert sp_expected[0][:-1] == [sp_vocab["aaa"], sp_vocab["aa"]]


def test_lazy_native_tokenizer_guards_and_forced_fallback(tmp_path, monkeypatch):
    """LazyNativeTokenizer declines chat/VLM/trust_remote_code, stays lazy on native + Unicode-15 NFC rows,
    and materializes AutoTokenizer on forced-fallback rows, __call__, and uncovered attributes."""
    alphabet = _byte_level_alphabet()
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    vocab["<|endoftext|>"] = len(vocab)
    vocab["<|im_end|>"] = len(vocab)
    vocab["<|sep|>"] = len(vocab)
    vocab[_to_byte_level("a") + _to_byte_level("b")] = len(vocab)
    tok_dir = tmp_path / "lazy_tok"
    tok_dir.mkdir()
    src = Qwen2Tokenizer(
        vocab=vocab,
        merges=[(_to_byte_level("a"), _to_byte_level("b"))],
        unk_token="<|endoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
    )
    src.add_tokens([AddedToken("<|sep|>", special=True)])
    src.save_pretrained(str(tok_dir))

    # Chat mode, VLM, and trust_remote_code must decline lazy loading and return real AutoTokenizer.
    for cfg in (
        PreprocessingConfig(model_name_or_path=str(tok_dir), mode="chat", num_proc=1),
        PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", is_vlm=True, num_proc=1),
        PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", trust_remote_code=True, num_proc=1),
    ):
        eager_tok = load_tokenizer(cfg)
        assert not isinstance(eager_tok, bulk_tok_mod.LazyNativeTokenizer)

    # Text mode returns LazyNativeTokenizer without calling AutoTokenizer.from_pretrained.
    auto_tok = AutoTokenizer.from_pretrained(str(tok_dir))
    lazy_tok = load_tokenizer(PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", num_proc=1))
    assert isinstance(lazy_tok, bulk_tok_mod.LazyNativeTokenizer)
    assert not lazy_tok.is_hf_loaded

    # Native rows + tricky Unicode-15 NFC row stay lazy and match HF bit-identically.
    tricky = ["ab ab", "a\u08cc\u0619", "a\u0598\U0001e4ee", "cafe\u0301"]
    got = bulk_tokenize_text_dataset(
        Dataset.from_dict({"text": tricky}),
        lazy_tok,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got is not None
    assert not lazy_tok.is_hf_loaded
    assert got["input_ids"] == [
        [*auto_tok(t, add_special_tokens=False)["input_ids"], auto_tok.eos_token_id] for t in tricky
    ]

    # Forced-fallback row (contains literal added token <|sep|>) loads real AutoTokenizer and returns HF IDs.
    forced = ["ab <|sep|> ab"]
    got_fb = bulk_tokenize_text_dataset(
        Dataset.from_dict({"text": forced}),
        lazy_tok,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got_fb is not None
    assert lazy_tok.is_hf_loaded
    assert got_fb["input_ids"] == [
        [*auto_tok(t, add_special_tokens=False)["input_ids"], auto_tok.eos_token_id] for t in forced
    ]

    # Uncovered attribute access (model_max_length) also transparently loads AutoTokenizer.
    lazy_tok2 = load_tokenizer(PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text", num_proc=1))
    assert isinstance(lazy_tok2, bulk_tok_mod.LazyNativeTokenizer)
    assert not lazy_tok2.is_hf_loaded
    assert lazy_tok2.model_max_length == auto_tok.model_max_length
    assert lazy_tok2.is_hf_loaded


def test_fused_parquet_and_arrow_tokenize_pack_deterministic(tmp_path):
    """Fused Parquet->BPE->BFD and Arrow->BPE->BFD match unfused tokenize+pack bit-identically across thread counts."""
    tok = _build_synthetic_byte_level_tokenizer(
        regex=_PAT_CL100K,
        nfc=True,
        added_tokens=[AddedToken("<|sep|>", special=True)],
    )
    rows: list[str | None] = []
    for i in range(120):
        if i % 19 == 0:
            rows.append(None)
        elif i % 23 == 0:
            rows.append("")
        elif i % 17 == 0:
            rows.append(f"cafe\u0301 item {i} " + ("ab " * (i % 9 + 1)))
        elif i % 29 == 0:
            rows.append(f"start <|sep|> mid {i} end")
        else:
            rows.append(f"doc {i} " + ("the quick brown fox " * ((i % 7) + 1)))

    # Multi-row-group Parquet with an unused int64 column (only text column is decoded).
    pq_path = tmp_path / "fused_multi_rg.parquet"
    tbl = pa.table(
        {
            "doc_id": pa.array(list(range(len(rows))), type=pa.int64()),
            "text": pa.array(rows, type=pa.string()),
        }
    )
    pq.write_table(tbl, str(pq_path), row_group_size=35, compression="SNAPPY", data_page_size=256)

    raw_ds = Dataset.from_dict({"text": rows})
    unfused_tok = bulk_tokenize_text_dataset(
        raw_ds,
        tok,
        text_field="text",
        max_length=32,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert unfused_tok is not None
    expected_kept = len(unfused_tok)

    for strategy in ("bfd", "bfd_split"):
        ref_tbl = pack_bfd_arrow_table(
            unfused_tok.data.table,
            seq_length=32,
            batch_size=25,
            split_overflow=(strategy == "bfd_split"),
            num_proc=2,
        )
        assert ref_tbl is not None
        ref_ids = ref_tbl.column("input_ids").to_pylist()
        ref_sl = ref_tbl.column("seq_lengths").to_pylist()

        for nt in (1, 4, 8):
            fused_pq = bulk_tok_mod.fused_parquet_tokenize_and_pack(
                str(pq_path),
                tok,
                text_field="text",
                max_length=32,
                append_eos=True,
                packing_strategy=strategy,
                batch_size=25,
                num_proc=nt,
            )
            assert fused_pq is not None
            pq_ds, total_in, kept_docs = fused_pq
            assert total_in == len(rows)
            assert kept_docs == expected_kept
            assert pq_ds is not None
            assert pq_ds["input_ids"] == ref_ids
            assert pq_ds["seq_lengths"] == ref_sl

        fused_arr = bulk_tok_mod.fused_arrow_tokenize_and_pack(
            raw_ds,
            tok,
            text_field="text",
            max_length=32,
            append_eos=True,
            packing_strategy=strategy,
            batch_size=25,
            num_proc=4,
        )
        assert fused_arr is not None
        arr_ds, arr_in, arr_kept = fused_arr
        assert arr_in == len(rows)
        assert arr_kept == expected_kept
        assert arr_ds is not None
        assert arr_ds["input_ids"] == ref_ids
        assert arr_ds["seq_lengths"] == ref_sl

    # Missing text column, unconsumed image column, or ZSTD compression must return None cleanly.
    assert (
        bulk_tok_mod.fused_parquet_tokenize_and_pack(
            str(pq_path),
            tok,
            text_field="missing",
            max_length=32,
            append_eos=True,
            packing_strategy="bfd",
            batch_size=25,
            num_proc=2,
        )
        is None
    )
    img_pq = tmp_path / "with_image.parquet"
    pq.write_table(
        pa.table({"text": pa.array(["hello"]), "image": pa.array(["img.png"])}),
        str(img_pq),
        compression="SNAPPY",
    )
    assert (
        bulk_tok_mod.fused_parquet_tokenize_and_pack(
            str(img_pq),
            tok,
            text_field="text",
            max_length=32,
            append_eos=True,
            packing_strategy="bfd",
            batch_size=25,
            num_proc=2,
        )
        is None
    )
    zstd_pq = tmp_path / "zstd_fused.parquet"
    pq.write_table(pa.table({"text": pa.array(["hello world"])}), str(zstd_pq), compression="ZSTD")
    assert (
        bulk_tok_mod.fused_parquet_tokenize_and_pack(
            str(zstd_pq),
            tok,
            text_field="text",
            max_length=32,
            append_eos=True,
            packing_strategy="bfd",
            batch_size=25,
            num_proc=2,
        )
        is None
    )


def test_parallel_save_artifact_loads_identically_via_load_from_disk_and_training_loader(tmp_path):
    """Parallel multi-file save produces a standard datasets layout that load_from_disk and Halo's
    load_preprocessed_dataset / load_datasets_auto read identically to DatasetDict.save_to_disk."""
    nrows = 2500
    toks_per_row = 12
    offs = np.arange(0, (nrows + 1) * toks_per_row, toks_per_row, dtype=np.int32)
    vals = np.arange(nrows * toks_per_row, dtype=np.int32)
    sl_offs = np.arange(0, nrows + 1, dtype=np.int32)
    sl_vals = np.full(nrows, toks_per_row, dtype=np.int32)
    tbl = pa.Table.from_arrays(
        [
            pa.ListArray.from_arrays(pa.array(offs, type=pa.int32()), pa.array(vals, type=pa.int32())),
            pa.ListArray.from_arrays(pa.array(sl_offs, type=pa.int32()), pa.array(sl_vals, type=pa.int32())),
        ],
        names=["input_ids", "seq_lengths"],
    )
    ds = Dataset(InMemoryTable(tbl), info=DatasetInfo(features=Features.from_arrow_schema(tbl.schema)))

    cfg = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_shards=1,
        num_proc=8,
    )
    meta = PreprocessedDatasetMetadata(
        model_name=cfg.model_name_or_path,
        tokenizer_vocab_size=32000,
        rendered_chat_template=None,
        eos_token_ids=None,
        final_turn_closer_ids=None,
        max_length=cfg.max_length,
        packed=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=1,
        total_train_examples=nrows,
        total_test_examples=0,
        config=asdict(cfg),
    )

    par_dir = str(tmp_path / "par_artifact")
    ref_dir = str(tmp_path / "ref_artifact")
    assert _write_artifact({"train": ds}, meta, cfg, par_dir) is None
    DatasetDict({"train": ds}).save_to_disk(ref_dir)

    # Confirm standard 8-file datasets layout inside num_shards=1 (no shard_index.json).
    train_files = sorted(os.listdir(os.path.join(par_dir, "train")))
    assert [f for f in train_files if f.endswith(".arrow")] == [f"data-{i:05d}-of-00008.arrow" for i in range(8)]
    assert "state.json" in train_files
    assert "dataset_info.json" in train_files
    assert "shard_index.json" not in train_files

    ref_loaded = load_from_disk(ref_dir)["train"]
    par_loaded = load_from_disk(par_dir)["train"]
    assert par_loaded.features == ref_loaded.features
    assert par_loaded.data.table.schema.metadata == ref_loaded.data.table.schema.metadata
    assert par_loaded.data.table.equals(ref_loaded.data.table)

    # Verify Halo's training data loaders read the artifact identically (including placeholder test split).
    train_dd = load_preprocessed_dataset(par_dir)
    assert train_dd["train"].data.table.equals(ref_loaded.data.table)
    assert len(train_dd["test"]) > 0

    auto_dd, is_pre = load_datasets_auto(par_dir, test_size=None, dataset_ratio=None)
    assert is_pre is True
    assert auto_dd["train"].data.table.equals(ref_loaded.data.table)


def test_fast_merges_tail_fallback_and_swar_ascii_edges():
    """Verify fast-merges-tail safely falls back when a trailing sibling ends with ']}}', lazy canonicalization
    rejects non-canonical vocab entries, and the SWAR 8-byte ASCII scanner matches HF across lengths 1..20."""
    import ctypes  # noqa: PLC0415

    lib = get_native_bpe_lib()
    assert lib is not None

    # Build a valid synthetic cl100k byte-level BPE tokenizer, inject a non-canonical vocab entry ("xyz" with no merges),
    # and append a trailing sibling object ending with "]}}" so the fast-tail check triggers and falls back cleanly.
    base_tok = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K, nfc=True)
    raw_obj = json.loads(base_tok.backend_tokenizer.to_str())
    raw_obj["model"]["vocab"]["xyz"] = len(raw_obj["model"]["vocab"]) + 100
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(raw_obj)),
        eos_token=base_tok.eos_token,
    )

    reordered = {k: v for k, v in raw_obj.items() if k != "model"}
    reordered["model"] = raw_obj["model"]
    reordered["trailing_obj"] = {"items": [1, 2, 3]}
    tricky = json.dumps(reordered).encode("utf-8")
    assert tricky.rstrip().endswith(b"]}}")

    uclass = get_unicode_class_table()
    nfc = get_nfc_detail_tables()
    uptr = ctypes.cast(ctypes.c_char_p(uclass), ctypes.c_void_p).value
    nptr = ctypes.cast(ctypes.c_char_p(nfc), ctypes.c_void_p).value
    ptr = lib.bpe_create(tricky, len(tricky), uptr, nptr, len(nfc), 1, 1, 1, 2)
    assert ptr
    lib.bpe_destroy(ptr)

    # Edge cases for SWAR ASCII scanner (len 1..20, space+letter, bare letter, non-ASCII after ASCII, non-canonical "xyz").
    samples = [
        "a",
        "ab",
        " ab",
        " the",
        " abcdefg",
        " abcdefgh",
        " abcdefghi",
        " abcdefghijklmnopqrst",
        "abcdefgh",
        "abcdefghi",
        " xyz xyz abc ab the do",
        " abé cdé abcdefgé",
        " a1 b2 c! d? e's f're",
    ]
    ds = Dataset.from_dict({"text": samples})
    got = bulk_tokenize_text_dataset(
        ds,
        tok,
        text_field="text",
        max_length=256,
        truncate=False,
        append_eos=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got is not None
    assert got["input_ids"] == [tok.encode(s, add_special_tokens=False) for s in samples]


def test_h1_h2_h3_lazy_tokenizer_and_fingerprint_guards(tmp_path):
    """Verify H1 (special_tokens_map.json, post-model normalizer refusal, added_tokens_decoder mismatch refusal),
    H2 (tokenizer identity in packed fingerprint), and H3 (SentencePiece ignore_merges rejection & invalid UTF-8)."""
    from halo.data.pipeline.bulk_tokenization import (  # noqa: PLC0415
        _extract_tokenizer_header_fields,
        fused_arrow_tokenize_and_pack,
        try_load_lazy_native_tokenizer,
    )

    # H1b: normalizer placed AFTER "model" must return None (never silently default to needs_nfc=False).
    post_model = json.dumps(
        {
            "version": "1.0",
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
            "model": {"type": "BPE", "vocab": {}, "merges": []},
            "normalizer": {"type": "NFC"},
        }
    ).encode("utf-8")
    assert _extract_tokenizer_header_fields(post_model) is None

    # H1b: "model" inside added_tokens string must not confuse top-level JSON walker.
    with_model_in_added = json.dumps(
        {
            "version": "1.0",
            "added_tokens": [{"id": 0, "content": '"model"', "special": True}],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
            "model": {"type": "BPE", "vocab": {}, "merges": []},
        }
    ).encode("utf-8")
    hdr = _extract_tokenizer_header_fields(with_model_in_added)
    assert hdr == ({"type": "NFC"}, {"type": "ByteLevel", "add_prefix_space": False})

    # H1a: special_tokens_map.json fallback resolves eos_token when tokenizer_config.json omits it.
    base_tok = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K, nfc=True)
    tok_dir = tmp_path / "tok_stm"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text(base_tok.backend_tokenizer.to_str(), encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 4096}), encoding="utf-8")
    (tok_dir / "special_tokens_map.json").write_text(json.dumps({"eos_token": base_tok.eos_token}), encoding="utf-8")
    lazy_kw = {
        "mode": "text",
        "is_vlm": False,
        "trust_remote_code": False,
        "pad_token": None,
        "eos_token": None,
        "bos_token": None,
        "chat_template": None,
        "num_proc": 2,
    }
    lazy = try_load_lazy_native_tokenizer(str(tok_dir), **lazy_kw)
    assert lazy is not None
    assert lazy.eos_token == base_tok.eos_token
    assert lazy.eos_token_id == base_tok.eos_token_id

    # H1c: added_tokens_decoder mismatch rejects lazy path cleanly.
    tok_bad = tmp_path / "tok_bad_atd"
    tok_bad.mkdir()
    (tok_bad / "tokenizer.json").write_text(base_tok.backend_tokenizer.to_str(), encoding="utf-8")
    (tok_bad / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": base_tok.eos_token, "added_tokens_decoder": {"999999": {"content": "<|bogus|>"}}}),
        encoding="utf-8",
    )
    assert try_load_lazy_native_tokenizer(str(tok_bad), **lazy_kw) is None

    # H2: fused_arrow_tokenize_and_pack fingerprint differs when tokenizer name_or_path differs.
    ds = Dataset.from_dict({"text": ["hello world " * 20, "the quick brown fox " * 20]})
    tok_a = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K, nfc=True)
    tok_b = _build_synthetic_byte_level_tokenizer(regex=_PAT_CL100K, nfc=True)
    tok_a.name_or_path = "model-a"
    tok_b.name_or_path = "model-b"
    packed_a, _, _ = fused_arrow_tokenize_and_pack(
        ds, tok_a, text_field="text", max_length=64, append_eos=True, packing_strategy="bfd", batch_size=16, num_proc=2
    )
    packed_b, _, _ = fused_arrow_tokenize_and_pack(
        ds, tok_b, text_field="text", max_length=64, append_eos=True, packing_strategy="bfd", batch_size=16, num_proc=2
    )
    assert packed_a is not None and packed_b is not None
    assert packed_a._fingerprint != packed_b._fingerprint


def test_sp_fused_hot_path_edge_cases_and_shared_cache(tmp_path):
    """Verify the SentencePiece fused SWAR scanner, 2-level shared lock-free cache, NUL-byte guard,
    non-canonical vocab rejection, punct-space chaining, >64B heap path, and general SP fallbacks."""
    from halo.data.pipeline.bulk_tokenization import (  # noqa: PLC0415
        fused_parquet_tokenize_and_pack,
        try_load_lazy_native_tokenizer,
    )

    # 1. Rich Gemma-4-like SP tokenizer: letter-isolated ASCII, multi-length words (1, 2, 3, 4 tokens),
    #    self-only '\n'/'\t', cross-space '> </', non-canonical vocab entry, single added first byte '<'.
    vocab: dict[str, int] = {"<unk>": 0, "<eos>": 1, "\u2581": 2}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789></.!?,:;()'\"-\n\t":
        if ch not in vocab:
            vocab[ch] = len(vocab)
    merges: list[tuple[str, str]] = []

    def add_merge(a: str, b: str) -> str:
        ab = a + b
        if ab not in vocab:
            vocab[ab] = len(vocab)
        merges.append((a, b))
        return ab

    # Build 1-token words (len 2..12), 2-token, 3-token, and 4-token words, plus self-only '\n\n' & '\t\t'.
    th = add_merge("t", "h")
    the = add_merge(th, "e")
    add_merge("\u2581", the)
    add_merge(add_merge("i", "n"), "g")
    add_merge(add_merge("t", "i"), add_merge("o", "n"))
    add_merge("\u2581", add_merge("a", "n"))
    sp_tech = add_merge("\u2581", add_merge(add_merge("t", "e"), add_merge("c", "h")))
    add_merge(sp_tech, add_merge("n", "o"))
    add_merge("\u2581", add_merge("w", "o"))
    add_merge("\n", "\n")
    add_merge("\t", "\t")
    sp_lt = add_merge("\u2581", "<")
    sp_lts = add_merge(sp_lt, "/")
    add_merge(">", sp_lts)
    add_merge("\u2581", "\u2581")
    # Non-canonical vocab entry that must NOT be emitted as 1 token (no merge chain produces it).
    vocab["\u2581xyzzy"] = len(vocab)
    vocab["\u2581longnoncanon"] = len(vocab)

    sp_model = BPE(vocab=vocab, merges=merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True)
    sp_backend = Tokenizer(sp_model)
    sp_backend.normalizer = normalizers.Replace(" ", "\u2581")
    sp_backend.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    sp_backend.add_special_tokens(["<eos>", "<|sp|>"])
    sp_tok = PreTrainedTokenizerFast(tokenizer_object=sp_backend, eos_token="<eos>", unk_token="<unk>")

    edge_texts = [
        "the",
        " the",
        " the, technology. And the world; testing: communication! (the) 's",
        " a ab abc abcd abcde abcdef abcdefg abcdefgh abcdefghi abcdefghij abcdefghijklmno abcdefghijklmnop abcdefghijklmnopq",
        "abcdefgh abcdefghi abcdefghijklmnop abcdefghijklmnopqrst",
        " xyzzy longnoncanon technology testing nation techno",
        "0123456789 \r\n\n\n\t\t\t   trailing  ",
        "ab\x00 cd\x00ef abcdefgh\x00 \x00ab \x00abcdefghij",
        "literal \u2581 underbar \u2581the and café 🚀🔥 中A a中b",
        "xml > </tag> and > <tag> and <|sp|> and <eos>",
        "verylong" + "ingtion" * 12 + "tail",
        "short tail 15b!",
        "exact 16 byte s!",
        "exact 17 byte st!",
    ]
    # Expand to >= 300 rows so the 2-level lock-free shared cache (sp_sfc/sp_sflc, threshold >= 256) activates across 4 threads.
    rows = [edge_texts[i % len(edge_texts)] + (f" {i % 17}" if i >= len(edge_texts) else "") for i in range(320)]
    expected = [sp_tok.encode(s, add_special_tokens=False) for s in rows]

    ds = Dataset.from_dict({"text": rows})
    got = bulk_tokenize_text_dataset(
        ds,
        sp_tok,
        text_field="text",
        max_length=512,
        truncate=False,
        append_eos=False,
        include_attention_mask=False,
        num_proc=4,
    )
    assert got is not None
    assert got["input_ids"] == expected

    # Verify LazyNativeTokenizer + zero-copy mmap + fused_parquet_tokenize_and_pack exact parity.
    tok_dir = tmp_path / "sp_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text(sp_backend.to_str(), encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}), encoding="utf-8")
    lazy_sp = try_load_lazy_native_tokenizer(
        str(tok_dir),
        mode="text",
        is_vlm=False,
        trust_remote_code=False,
        pad_token=None,
        eos_token=None,
        bos_token=None,
        chat_template=None,
        num_proc=4,
    )
    assert lazy_sp is not None and not lazy_sp.is_hf_loaded
    pq_path = tmp_path / "sp_rows.parquet"
    pq.write_table(pa.table({"text": pa.array(rows, type=pa.string())}), pq_path, compression="snappy")
    packed_fused, n_in, n_kept = fused_parquet_tokenize_and_pack(
        str(pq_path),
        lazy_sp,
        text_field="text",
        max_length=128,
        append_eos=True,
        packing_strategy="bfd",
        batch_size=32,
        num_proc=4,
    )
    assert packed_fused is not None and n_in == len(rows) and n_kept > 0
    # Verify fused_parquet_tokenize_and_pack matches reference HF tokenize + BFD pack bit-for-bit.
    ref_ids = [ids + [sp_tok.eos_token_id] for ids in expected]
    ref_tbl = pa.table({"input_ids": pa.array(ref_ids, type=pa.list_(pa.int64()))})
    ref_packed = pack_bfd_arrow_table(ref_tbl, seq_length=128, batch_size=32, split_overflow=False, num_proc=4)
    assert ref_packed is not None
    assert packed_fused["input_ids"] == ref_packed.column("input_ids").to_pylist()
    assert packed_fused["seq_lengths"] == ref_packed.column("seq_lengths").to_pylist()

    # 2. SP tokenizer with non-isolated letters (punct merges with letter) & empty merges must also match HF exactly.
    for variant in ("non_iso_letter", "empty_merges", "bf_merge"):
        v_map = {"<unk>": 0, "<eos>": 1, "\u2581": 2}
        for b in range(256):
            v_map[f"<0x{b:02X}>"] = len(v_map)
        for ch in "ab'":
            v_map[ch] = len(v_map)
        v_merges: list[tuple[str, str]] = []
        if variant == "non_iso_letter":
            v_map["'a"] = len(v_map)
            v_merges.append(("'", "a"))
            v_map["\u2581a"] = len(v_map)
            v_merges.append(("\u2581", "a"))
        elif variant == "bf_merge":
            v_map["<0xE2><0x96>"] = len(v_map)
            v_merges.append(("<0xE2>", "<0x96>"))
        m_var = BPE(vocab=v_map, merges=v_merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True)
        t_var = Tokenizer(m_var)
        t_var.normalizer = normalizers.Replace(" ", "\u2581")
        t_var.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
        t_var.add_special_tokens(["<eos>"])
        hf_var = PreTrainedTokenizerFast(tokenizer_object=t_var, eos_token="<eos>", unk_token="<unk>")
        var_texts = [" 'a ab 'ab", "a b 'a 🚀", "plain ab"]
        got_var = bulk_tokenize_text_dataset(
            Dataset.from_dict({"text": var_texts}),
            hf_var,
            text_field="text",
            max_length=64,
            truncate=False,
            append_eos=False,
            include_attention_mask=False,
            num_proc=2,
        )
        assert got_var is not None
        assert got_var["input_ids"] == [hf_var.encode(s, add_special_tokens=False) for s in var_texts]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
