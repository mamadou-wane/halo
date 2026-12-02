"""Parity and edge-case tests for native C11 bulk BPE tokenization, BFD packing and local Parquet loading."""

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, normalizers, pre_tokenizers
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.pipeline.bulk_tokenization import (
    _PAT_CL100K,
    _PAT_GPT2,
    _PAT_O200K,
    _PAT_TEKKEN,
    bulk_tokenize_text_dataset,
    pack_bfd_arrow_table,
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
    FLAG_NFC_UNSAFE,
    get_unicode_class_table,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
