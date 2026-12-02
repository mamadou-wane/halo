"""Parity and edge-case tests for native C11 bulk BPE tokenization, BFD packing and local Parquet loading."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from datasets.table import InMemoryTable
from tokenizers import AddedToken, Regex, Tokenizer, normalizers, pre_tokenizers
from tokenizers.models import BPE
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
from trl.data_utils import _pack_bfd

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
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import _fast_tokenizer_vocab_len, _try_fast_local_qwen2_tokenizer
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source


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


def test_try_fast_local_qwen2_tokenizer_parity_and_guards(tmp_path):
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
    fast_tok = _try_fast_local_qwen2_tokenizer(str(qwen_dir))
    assert fast_tok is not None
    assert type(fast_tok) is Qwen2Tokenizer
    assert fast_tok.backend_tokenizer.to_str() == auto_tok.backend_tokenizer.to_str()
    assert fast_tok.eos_token == auto_tok.eos_token
    assert fast_tok.pad_token == auto_tok.pad_token
    assert fast_tok.unk_token == auto_tok.unk_token
    assert fast_tok.add_prefix_space == auto_tok.add_prefix_space
    assert _fast_tokenizer_vocab_len(fast_tok) == len(auto_tok)

    probes = [
        "the quick brown fox don't jump 12345",
        "<|im_start|>user\ncafe\u0301 caf\u00e9\u0323<|im_end|>",
    ]
    for p in probes:
        assert fast_tok(p, add_special_tokens=False)["input_ids"] == auto_tok(p, add_special_tokens=False)["input_ids"]

    # Speculative prebuilt model path + parity through bulk_tokenize_text_dataset.
    lib = get_native_bpe_lib()
    assert lib is not None
    _try_prebuilt_tokenizer_model(lib, str(qwen_dir), num_proc=2)
    ds = Dataset.from_dict({"text": probes})
    got = bulk_tokenize_text_dataset(
        ds,
        fast_tok,
        text_field="text",
        max_length=64,
        append_eos=True,
        truncate=False,
        include_attention_mask=False,
        num_proc=2,
    )
    assert got is not None
    expected = [[*auto_tok(p, add_special_tokens=False)["input_ids"], auto_tok.eos_token_id] for p in probes]
    assert got["input_ids"] == expected

    # Guard checks: auto_map, non-Qwen2 class, custom tokenizer_file, missing tokenizer.json -> None.
    cfg_path = qwen_dir / "tokenizer_config.json"
    orig_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for mutated in (
        {**orig_cfg, "auto_map": {"AutoTokenizer": ["custom.Tok", None]}},
        {**orig_cfg, "tokenizer_class": "LlamaTokenizerFast"},
        {**orig_cfg, "tokenizer_file": "other.json"},
    ):
        cfg_path.write_text(json.dumps(mutated), encoding="utf-8")
        assert _try_fast_local_qwen2_tokenizer(str(qwen_dir)) is None

    cfg_path.write_text(json.dumps(orig_cfg), encoding="utf-8")
    (qwen_dir / "tokenizer.json").unlink()
    assert _try_fast_local_qwen2_tokenizer(str(qwen_dir)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
