"""Native C11 bulk BPE tokenization and parallel BFD sequence packing over Arrow buffers."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetInfo, Features, List, Value
from datasets.table import InMemoryTable

from halo.data.pipeline.unicode_tables import get_unicode_class_table
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

_REGEX_NONE = 0
_REGEX_CL100K = 1
_REGEX_O200K = 2
_REGEX_TEKKEN = 3
_REGEX_GPT2 = 4

_PAT_CL100K = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_PAT_O200K = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_PAT_TEKKEN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_PAT_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

_PATTERN_TO_KIND: dict[str, int] = {
    _PAT_CL100K: _REGEX_CL100K,
    _PAT_O200K: _REGEX_O200K,
    _PAT_TEKKEN: _REGEX_TEKKEN,
    _PAT_GPT2: _REGEX_GPT2,
}

# Diverse probe strings verifying exact ID parity before trusting a compiled native BPE model.
_PROBE_TEXTS = (
    "The quick brown fox don't jump! I've 1234567890 YOU'LL see.\n\n   trailing  ",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥\t\r\n",
    "Mixed CJK 中A a中b ーAb <div>hello</div> </p>   end",
    "def f(x):\n    return x * 2  # comment///\n",
)

_MAX_I32_LIST_ELEMS = (1 << 31) - 1

# Mutable module state (lowercase per Halo conventions).
_lib_lock = threading.Lock()
_native_lib: ctypes.CDLL | None = None
_native_lib_attempted = False
_model_cache: dict[str, _NativeBpeHandle | None] = {}
_uclass_buf: bytes | None = None


@dataclass(frozen=True)
class _NativeBpeSpec:
    regex_kind: int
    is_byte_level: bool
    needs_nfc: bool


class _NativeBpeHandle:
    """Owns a native C ``BpeModel*`` handle, freeing it on interpreter exit or GC."""

    def __init__(self, lib: ctypes.CDLL, ptr: int, spec: _NativeBpeSpec) -> None:
        self._lib = lib
        self.ptr = ptr
        self.spec = spec

    def close(self) -> None:
        if self.ptr:
            self._lib.bpe_destroy(self.ptr)
            self.ptr = 0


def _cleanup_models() -> None:
    for handle in _model_cache.values():
        if handle is not None:
            handle.close()
    _model_cache.clear()


atexit.register(_cleanup_models)


def _configure_native_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.bpe_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bpe_create.restype = ctypes.c_void_p
    lib.bpe_destroy.argtypes = [ctypes.c_void_p]
    lib.bpe_destroy.restype = None

    lib.bpe_encode_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int32,
    ]
    lib.bpe_encode_arrow.restype = ctypes.c_void_p
    lib.tok_result_num_docs.argtypes = [ctypes.c_void_p]
    lib.tok_result_num_docs.restype = ctypes.c_int64
    lib.tok_result_total_tokens.argtypes = [ctypes.c_void_p]
    lib.tok_result_total_tokens.restype = ctypes.c_int64
    lib.tok_result_num_fallbacks.argtypes = [ctypes.c_void_p]
    lib.tok_result_num_fallbacks.restype = ctypes.c_int64
    lib.tok_result_fallbacks.argtypes = [ctypes.c_void_p]
    lib.tok_result_fallbacks.restype = ctypes.POINTER(ctypes.c_int64)
    lib.tok_result_fallback_reasons.argtypes = [ctypes.c_void_p]
    lib.tok_result_fallback_reasons.restype = ctypes.POINTER(ctypes.c_uint8)
    lib.tok_result_materialize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.tok_result_materialize.restype = ctypes.c_int64
    lib.tok_result_destroy.argtypes = [ctypes.c_void_p]
    lib.tok_result_destroy.restype = None

    lib.pack_bfd_arrow.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.pack_bfd_arrow.restype = ctypes.c_void_p
    lib.pack_result_num_rows.argtypes = [ctypes.c_void_p]
    lib.pack_result_num_rows.restype = ctypes.c_int64
    lib.pack_result_total_tokens.argtypes = [ctypes.c_void_p]
    lib.pack_result_total_tokens.restype = ctypes.c_int64
    lib.pack_result_total_seq_lengths.argtypes = [ctypes.c_void_p]
    lib.pack_result_total_seq_lengths.restype = ctypes.c_int64
    lib.pack_result_materialize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32,
    ]
    lib.pack_result_materialize.restype = None
    lib.pack_result_destroy.argtypes = [ctypes.c_void_p]
    lib.pack_result_destroy.restype = None
    return lib


def _native_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    candidates = [
        Path(xdg) / "halo" / "native" if xdg else Path.home() / ".cache" / "halo" / "native",
        Path(tempfile.gettempdir()) / "halo-native",
    ]
    for directory in candidates:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            if os.access(directory, os.W_OK):
                return directory
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def get_native_bpe_lib() -> ctypes.CDLL | None:
    """Compile (once per source digest) and load the native C11 BPE + BFD library, or ``None`` if unavailable."""
    global _native_lib, _native_lib_attempted
    if _native_lib_attempted:
        return _native_lib
    with _lib_lock:
        if _native_lib_attempted:
            return _native_lib
        _native_lib_attempted = True
        src = Path(__file__).with_name("native_bpe.c")
        if not src.is_file():
            return None
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        so_path = _native_cache_dir() / f"native_bpe_{digest}_{platform.machine()}{ext}"
        if not so_path.is_file():
            compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
            if compiler is None:
                logger.debug("No C compiler found; falling back to standard Python tokenization path.")
                return None
            tmp_so = so_path.with_name(f"{so_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp{ext}")
            cmd = [
                compiler,
                "-O2",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-pthread",
                str(src),
                "-o",
                str(tmp_so),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    logger.debug("Native BPE compilation failed (rc=%d): %s", proc.returncode, proc.stderr.strip())
                    tmp_so.unlink(missing_ok=True)
                    return None
                os.replace(tmp_so, so_path)
            except OSError as exc:
                logger.debug("Native BPE compilation failed: %s", exc)
                tmp_so.unlink(missing_ok=True)
                return None
        try:
            _native_lib = _configure_native_lib(ctypes.CDLL(str(so_path)))
        except OSError as exc:
            logger.debug("Could not load compiled native BPE library %s: %s", so_path, exc)
            _native_lib = None
        return _native_lib


def resolve_native_bpe_spec(
    normalizer: dict[str, Any] | None, pre_tokenizer: dict[str, Any] | None
) -> _NativeBpeSpec | None:
    """Return the native BPE configuration matching ``normalizer`` and ``pre_tokenizer``, or ``None``."""
    needs_nfc = False
    sp_replace = False
    if normalizer is None:
        pass
    elif normalizer == {"type": "NFC"}:
        needs_nfc = True
    elif (
        isinstance(normalizer, dict)
        and normalizer.get("type") == "Replace"
        and normalizer.get("pattern") == {"String": " "}
        and normalizer.get("content") == "\u2581"
    ):
        sp_replace = True
    else:
        return None

    if sp_replace:
        if pre_tokenizer is not None and pre_tokenizer != {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        }:
            return None
        regex_kind = _REGEX_NONE
        is_byte_level = False
    else:
        is_byte_level = True
        if isinstance(pre_tokenizer, dict) and pre_tokenizer.get("type") == "Sequence":
            steps = pre_tokenizer.get("pretokenizers") or ()
            if len(steps) != 2:
                return None
            split_step, byte_step = steps
            if (
                not isinstance(split_step, dict)
                or split_step.get("type") != "Split"
                or split_step.get("behavior") != "Isolated"
                or split_step.get("invert") is not False
            ):
                return None
            pattern = split_step.get("pattern")
            regex_str = pattern.get("Regex") if isinstance(pattern, dict) else None
            if regex_str not in _PATTERN_TO_KIND:
                return None
            if (
                not isinstance(byte_step, dict)
                or byte_step.get("type") != "ByteLevel"
                or byte_step.get("add_prefix_space") is not False
                or byte_step.get("use_regex") is not False
            ):
                return None
            regex_kind = _PATTERN_TO_KIND[regex_str]
        elif (
            isinstance(pre_tokenizer, dict)
            and pre_tokenizer.get("type") == "ByteLevel"
            and pre_tokenizer.get("add_prefix_space") is False
        ):
            regex_kind = _REGEX_GPT2 if pre_tokenizer.get("use_regex") else _REGEX_NONE
        else:
            return None

    return _NativeBpeSpec(regex_kind=regex_kind, is_byte_level=is_byte_level, needs_nfc=needs_nfc)


def _component_json(component: Any) -> dict[str, Any] | None:
    if component is None:
        return None
    if hasattr(component, "__getstate__"):
        raw = component.__getstate__()
        if isinstance(raw, (bytes, bytearray, str)):
            return json.loads(raw)
    return None


def _encode_probe_with_handle(lib: ctypes.CDLL, handle: _NativeBpeHandle, texts: tuple[str, ...]) -> list[list[int]]:
    arr = pa.array(list(texts), type=pa.string())
    bufs = arr.buffers()
    val_ptr = bufs[0].address if bufs[0] is not None else 0
    off_ptr = bufs[1].address
    dat_ptr = bufs[2].address if bufs[2] is not None else 0
    res = lib.bpe_encode_arrow(handle.ptr, len(arr), off_ptr, 0, arr.offset, dat_ptr, val_ptr, 0, 0, 0, -1, 1, 1)
    try:
        nfb = lib.tok_result_num_fallbacks(res)
        if nfb > 0:
            return []
        ndocs = lib.tok_result_num_docs(res)
        ntoks = lib.tok_result_total_tokens(res)
        offs = np.empty(ndocs + 1, dtype=np.int64)
        vals = np.empty(ntoks, dtype=np.int32)
        final_rows = lib.tok_result_materialize(res, 0, 0, 0, offs.ctypes.data, vals.ctypes.data, 1)
        return [vals[offs[i] : offs[i + 1]].tolist() for i in range(final_rows)]
    finally:
        lib.tok_result_destroy(res)


def _get_native_bpe_handle(tokenizer: Any, num_proc: int) -> tuple[ctypes.CDLL, _NativeBpeHandle] | None:
    global _uclass_buf
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        return None
    lib = get_native_bpe_lib()
    if lib is None:
        return None

    json_str = backend.to_str()
    json_bytes = json_str.encode("utf-8")
    key = hashlib.sha256(json_bytes).hexdigest()

    with _lib_lock:
        if key in _model_cache:
            cached = _model_cache[key]
            return (lib, cached) if cached is not None else None

    try:
        norm_json = _component_json(getattr(backend, "normalizer", None))
        pre_json = _component_json(getattr(backend, "pre_tokenizer", None))
        if (getattr(backend, "normalizer", None) is not None and norm_json is None) or (
            getattr(backend, "pre_tokenizer", None) is not None and pre_json is None
        ):
            parsed = json.loads(json_str)
            norm_json, pre_json = parsed.get("normalizer"), parsed.get("pre_tokenizer")
        spec = resolve_native_bpe_spec(norm_json, pre_json)
    except (ValueError, TypeError):
        spec = None
    if spec is None:
        with _lib_lock:
            _model_cache[key] = None
        return None

    with _lib_lock:
        if _uclass_buf is None:
            _uclass_buf = get_unicode_class_table()
        uclass_buf = _uclass_buf

    uclass_ptr = ctypes.cast(ctypes.c_char_p(uclass_buf), ctypes.c_void_p).value
    ptr = lib.bpe_create(
        json_bytes,
        len(json_bytes),
        uclass_ptr,
        spec.regex_kind,
        int(spec.is_byte_level),
        int(spec.needs_nfc),
        max(1, num_proc),
    )
    if not ptr:
        with _lib_lock:
            _model_cache[key] = None
        return None

    handle = _NativeBpeHandle(lib, ptr, spec)
    got = _encode_probe_with_handle(lib, handle, _PROBE_TEXTS)
    expected = [backend.encode(text, add_special_tokens=False).ids for text in _PROBE_TEXTS]
    if got != expected:
        logger.debug(
            "Native BPE probe mismatch for %s; falling back to HF backend.", getattr(tokenizer, "name_or_path", "")
        )
        handle.close()
        with _lib_lock:
            _model_cache[key] = None
        return None

    with _lib_lock:
        existing = _model_cache.get(key)
        if existing is not None:
            handle.close()
            return (lib, existing)
        _model_cache[key] = handle
    return (lib, handle)


def _list_chunks_from_buffers(
    offsets_i64: np.ndarray, values: np.ndarray, value_type: pa.DataType
) -> list[pa.ListArray]:
    """Slice ``(offsets_i64, values)`` into ``pa.ListArray`` chunks without overflowing 32-bit list offsets."""
    n_rows = len(offsets_i64) - 1
    if n_rows <= 0:
        return [pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=value_type))]
    total = int(offsets_i64[-1])
    if total <= _MAX_I32_LIST_ELEMS:
        return [
            pa.ListArray.from_arrays(
                pa.array(offsets_i64.astype(np.int32, copy=False), type=pa.int32()),
                pa.array(values, type=value_type),
            )
        ]
    chunks: list[pa.ListArray] = []
    start = 0
    while start < n_rows:
        base = int(offsets_i64[start])
        end = int(np.searchsorted(offsets_i64, base + _MAX_I32_LIST_ELEMS, side="right")) - 1
        end = max(end, start + 1)
        sub_offs = (offsets_i64[start : end + 1] - base).astype(np.int32)
        sub_vals = values[base : int(offsets_i64[end])]
        chunks.append(
            pa.ListArray.from_arrays(pa.array(sub_offs, type=pa.int32()), pa.array(sub_vals, type=value_type))
        )
        start = end
    return chunks


def _build_token_table(id_chunks: list[pa.ListArray], include_attention_mask: bool) -> pa.Table:
    if not include_attention_mask:
        return pa.Table.from_arrays([pa.chunked_array(id_chunks, type=pa.list_(pa.int32()))], names=["input_ids"])
    mask_chunks = [
        pa.ListArray.from_arrays(chunk.offsets, pa.array(np.ones(len(chunk.values), dtype=np.int8), type=pa.int8()))
        for chunk in id_chunks
    ]
    return pa.Table.from_arrays(
        [
            pa.chunked_array(id_chunks, type=pa.list_(pa.int32())),
            pa.chunked_array(mask_chunks, type=pa.list_(pa.int8())),
        ],
        names=["input_ids", "attention_mask"],
    )


def _build_token_dataset(
    id_chunks: list[pa.ListArray],
    include_attention_mask: bool,
    *,
    fingerprint: str | None = None,
    empty: bool = False,
) -> Dataset:
    table = _build_token_table(id_chunks, include_attention_mask)
    if empty:
        table = table.slice(0, 0)
    features = Features(
        {"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))}
        if include_attention_mask
        else {"input_ids": List(Value("int32"))}
    )
    info = DatasetInfo(features=features)
    if fingerprint is None:
        return Dataset(InMemoryTable(table), info=info, fingerprint=uuid.uuid4().hex[:16])
    return Dataset(InMemoryTable(table), info=info, fingerprint=fingerprint)


def _encode_hf_texts(
    backend: Any,
    texts: list[str],
    *,
    cap: int | None,
    add_eos: bool,
    eos_id: int | None,
) -> list[list[int]]:
    encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
    out: list[list[int]] = []
    for enc in encodings:
        ids = enc.ids
        if cap is not None and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids = [*ids, eos_id]
        out.append(ids)
    return out


def _encode_fallbacks(
    lib: ctypes.CDLL,
    handle: _NativeBpeHandle,
    backend: Any,
    arr: pa.Array,
    fb_indices: np.ndarray,
    fb_reasons: np.ndarray,
    *,
    max_length: int,
    truncate: bool,
    append_eos: bool,
    eos_id: int | None,
    num_proc: int,
) -> tuple[np.ndarray, np.ndarray]:
    nfb = len(fb_indices)
    texts = [arr[int(i)].as_py() for i in fb_indices]
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    results: list[list[int] | np.ndarray | None] = [None] * nfb

    # Reason 2 (NFC-unsafe only, no literal added token): apply exact Rust NFC normalizer, then re-encode natively.
    nfc_positions: list[int] = []
    nfc_texts: list[str] = []
    hf_positions: list[int] = []
    normalizer = getattr(backend, "normalizer", None) if handle.spec.needs_nfc else None
    for pos in range(nfb):
        if int(fb_reasons[pos]) == 2 and normalizer is not None:
            norm = normalizer.normalize_str(texts[pos])
            if norm:
                nfc_positions.append(pos)
                nfc_texts.append(norm)
            else:
                hf_positions.append(pos)
        else:
            hf_positions.append(pos)

    if nfc_texts:
        nfc_arr = pa.array(nfc_texts, type=pa.string())
        nbufs = nfc_arr.buffers()
        c_eos = int(eos_id) if add_eos else -1
        sub_res = lib.bpe_encode_arrow(
            handle.ptr,
            len(nfc_arr),
            nbufs[1].address,
            0,
            nfc_arr.offset,
            nbufs[2].address if nbufs[2] is not None else 0,
            0,
            max_length,
            int(truncate),
            1 if add_eos else 0,
            c_eos,
            0,  # Already NFC-normalized; still checks added_literals in case NFC formed one.
            max(1, num_proc),
        )
        try:
            sub_nfb = lib.tok_result_num_fallbacks(sub_res)
            sub_fb_set: set[int] = set()
            if sub_nfb > 0:
                sub_fb = np.ctypeslib.as_array(lib.tok_result_fallbacks(sub_res), shape=(sub_nfb,))
                for idx in sub_fb.tolist():
                    sub_fb_set.add(idx)
                    hf_positions.append(nfc_positions[idx])
            sub_ndocs = lib.tok_result_num_docs(sub_res)
            sub_ntoks = lib.tok_result_total_tokens(sub_res)
            sub_offs = np.empty(sub_ndocs + 1, dtype=np.int64)
            sub_vals = np.empty(sub_ntoks, dtype=np.int32)
            # Materialize native results for non-fallback entries (sub_fb slots stay empty and are overwritten below).
            zero_fb = np.zeros(sub_nfb + 1, dtype=np.int64)
            lib.tok_result_materialize(
                sub_res,
                sub_nfb,
                zero_fb.ctypes.data if sub_nfb else 0,
                0,
                sub_offs.ctypes.data,
                sub_vals.ctypes.data if sub_ntoks else 0,
                max(1, num_proc),
            )
            row_cursor = 0
            for idx, pos in enumerate(nfc_positions):
                if idx in sub_fb_set:
                    continue
                results[pos] = sub_vals[sub_offs[row_cursor] : sub_offs[row_cursor + 1]]
                row_cursor += 1
        finally:
            lib.tok_result_destroy(sub_res)

    if hf_positions:
        hf_texts = [texts[pos] for pos in hf_positions]
        for pos, ids in zip(
            hf_positions, _encode_hf_texts(backend, hf_texts, cap=cap, add_eos=add_eos, eos_id=eos_id), strict=True
        ):
            results[pos] = ids

    fb_offs = np.empty(nfb + 1, dtype=np.int64)
    fb_offs[0] = 0
    cursor = 0
    for pos, ids in enumerate(results):
        n = len(ids) if ids is not None else 0
        cursor += n
        fb_offs[pos + 1] = cursor

    fb_vals = np.empty(cursor, dtype=np.int32)
    write_pos = 0
    for ids in results:
        if ids is not None and len(ids):
            n = len(ids)
            fb_vals[write_pos : write_pos + n] = ids
            write_pos += n
    return fb_offs, fb_vals


def _bulk_tokenize_native_bpe(
    raw_col: pa.ChunkedArray,
    tokenizer: Any,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    num_proc: int,
) -> Dataset | None:
    resolved = _get_native_bpe_handle(tokenizer, num_proc)
    if resolved is None:
        return None
    lib, handle = resolved
    backend = tokenizer.backend_tokenizer
    eos_id = tokenizer.eos_token_id
    c_eos = int(eos_id) if (append_eos and eos_id is not None) else -1
    add_eos_flag = 1 if c_eos >= 0 else 0
    nthreads = max(1, num_proc)

    id_chunks: list[pa.ListArray] = []
    for arr in raw_col.chunks:
        if len(arr) == 0:
            continue
        bufs = arr.buffers()
        val_ptr = bufs[0].address if bufs[0] is not None else 0
        off_ptr = bufs[1].address
        dat_ptr = bufs[2].address if bufs[2] is not None else 0
        is_i64 = 1 if pa.types.is_large_string(arr.type) else 0

        res = lib.bpe_encode_arrow(
            handle.ptr,
            len(arr),
            off_ptr,
            is_i64,
            arr.offset,
            dat_ptr,
            val_ptr,
            max_length,
            int(truncate),
            add_eos_flag,
            c_eos,
            1,
            nthreads,
        )
        try:
            ndocs = lib.tok_result_num_docs(res)
            if ndocs == 0:
                continue
            native_tokens = lib.tok_result_total_tokens(res)
            nfb = lib.tok_result_num_fallbacks(res)
            if nfb > 0:
                fb_indices = np.ctypeslib.as_array(lib.tok_result_fallbacks(res), shape=(nfb,)).copy()
                fb_reasons = np.ctypeslib.as_array(lib.tok_result_fallback_reasons(res), shape=(nfb,)).copy()
                fb_offs, fb_vals = _encode_fallbacks(
                    lib,
                    handle,
                    backend,
                    arr,
                    fb_indices,
                    fb_reasons,
                    max_length=max_length,
                    truncate=truncate,
                    append_eos=append_eos,
                    eos_id=eos_id,
                    num_proc=nthreads,
                )
                fb_tokens = len(fb_vals)
                fb_offs_ptr = fb_offs.ctypes.data
                fb_vals_ptr = fb_vals.ctypes.data if fb_tokens else 0
            else:
                fb_offs = np.empty(0, dtype=np.int64)
                fb_vals = np.empty(0, dtype=np.int32)
                fb_tokens = 0
                fb_offs_ptr = 0
                fb_vals_ptr = 0

            total_tokens = native_tokens + fb_tokens
            out_offs = np.empty(ndocs + 1, dtype=np.int64)
            out_vals = np.empty(total_tokens, dtype=np.int32)
            final_rows = lib.tok_result_materialize(
                res,
                nfb,
                fb_offs_ptr,
                fb_vals_ptr,
                out_offs.ctypes.data,
                out_vals.ctypes.data if total_tokens else 0,
                nthreads,
            )
            if final_rows > 0:
                id_chunks.extend(_list_chunks_from_buffers(out_offs[: final_rows + 1], out_vals, pa.int32()))
        finally:
            lib.tok_result_destroy(res)

    if not id_chunks:
        empty = [pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))]
        return _build_token_dataset(empty, include_attention_mask, empty=True)
    return _build_token_dataset(id_chunks, include_attention_mask)


def _bulk_tokenize_gigatoken(
    raw_col: pa.ChunkedArray,
    proxy: GigatokenTokenizerProxy,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    num_proc: int,
) -> Dataset | None:
    if gigatoken is None:
        return None
    gt_tok = gigatoken.Tokenizer(proxy._wrapped)
    if not hasattr(gt_tok, "encode_batch"):
        return None

    non_empty = pc.and_kleene(pc.is_valid(raw_col), pc.greater(pc.binary_length(raw_col), 0))
    filtered = pc.filter(raw_col, non_empty)
    if len(filtered) == 0:
        empty = [pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))]
        return _build_token_dataset(empty, include_attention_mask, empty=True)

    texts = filtered.to_pylist()
    encoded = gt_tok.encode_batch(texts, parallel=num_proc > 1)
    eos_id = proxy._wrapped.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    if hasattr(encoded, "layout") and hasattr(encoded.layout, "offsets") and hasattr(encoded.layout, "content"):
        raw_offs = np.asarray(encoded.layout.offsets.data, dtype=np.int64)
        raw_vals = np.asarray(encoded.layout.content.data, dtype=np.int32)
        lengths = np.diff(raw_offs)
        if not truncate and not add_eos and np.all(lengths > 0):
            id_chunks = _list_chunks_from_buffers(raw_offs, raw_vals, pa.int32())
            return _build_token_dataset(id_chunks, include_attention_mask)
        rows = [raw_vals[raw_offs[i] : raw_offs[i + 1]] for i in range(len(lengths))]
    else:
        rows = [np.asarray(seq, dtype=np.int32) for seq in encoded]

    kept_rows: list[np.ndarray] = []
    total_tokens = 0
    for row in rows:
        if cap is not None and len(row) > cap:
            row = row[:cap]
        n = len(row) + (1 if add_eos else 0)
        if n == 0:
            continue
        kept_rows.append(row)
        total_tokens += n

    if not kept_rows:
        empty = [pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))]
        return _build_token_dataset(empty, include_attention_mask, empty=True)

    out_offs = np.empty(len(kept_rows) + 1, dtype=np.int64)
    out_vals = np.empty(total_tokens, dtype=np.int32)
    out_offs[0] = 0
    pos = 0
    for idx, row in enumerate(kept_rows):
        n = len(row)
        if n:
            out_vals[pos : pos + n] = row
            pos += n
        if add_eos:
            out_vals[pos] = eos_id
            pos += 1
        out_offs[idx + 1] = pos

    id_chunks = _list_chunks_from_buffers(out_offs, out_vals, pa.int32())
    return _build_token_dataset(id_chunks, include_attention_mask)


def bulk_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: Any,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    num_proc: int,
) -> Dataset | None:
    """Bulk-tokenize raw-text rows directly from Arrow buffers, dropping empty/null rows; ``None`` if unsupported."""
    if max_length < 1 or text_field not in dataset.column_names:
        return None
    raw_col = dataset.data.column(text_field)
    if not (pa.types.is_string(raw_col.type) or pa.types.is_large_string(raw_col.type)):
        return None
    if len(dataset) == 0:
        empty = [pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))]
        return _build_token_dataset(empty, include_attention_mask, empty=True)
    if dataset._indices is not None:
        raw_col = pc.take(raw_col, dataset._indices.column(0))

    if type(tokenizer) is GigatokenTokenizerProxy:
        return _bulk_tokenize_gigatoken(
            raw_col,
            tokenizer,
            max_length=max_length,
            append_eos=append_eos,
            truncate=truncate,
            include_attention_mask=include_attention_mask,
            num_proc=num_proc,
        )
    return _bulk_tokenize_native_bpe(
        raw_col,
        tokenizer,
        max_length=max_length,
        append_eos=append_eos,
        truncate=truncate,
        include_attention_mask=include_attention_mask,
        num_proc=num_proc,
    )


def pack_bfd_arrow_table(
    table: pa.Table,
    *,
    seq_length: int,
    batch_size: int,
    split_overflow: bool,
    num_proc: int,
) -> pa.Table | None:
    """Exact-parity parallel TRL BFD / BFD-split packer over Arrow list columns; ``None`` if unsupported."""
    if seq_length <= 0 or batch_size <= 0 or table.num_columns == 0 or table.num_rows == 0:
        return None
    lib = get_native_bpe_lib()
    if lib is None:
        return None

    ncols = table.num_columns
    cols: list[pa.Array] = []
    first_offsets: pa.Array | None = None
    col_specs: list[tuple[pa.DataType, bool, int]] = []
    for idx in range(ncols):
        col = table.column(idx).combine_chunks()
        is_large = pa.types.is_large_list(col.type)
        if not (is_large or pa.types.is_list(col.type)):
            return None
        val_arr = col.values
        if not pa.types.is_integer(val_arr.type):
            return None
        if col.null_count or val_arr.null_count:
            return None
        if idx == 0:
            first_offsets = col.offsets
        elif not first_offsets.equals(col.offsets):
            return None
        elem_size = val_arr.type.bit_width // 8
        cols.append(col)
        col_specs.append((val_arr.type, is_large, elem_size))

    c_offs = (ctypes.c_void_p * ncols)()
    c_i64 = (ctypes.c_int32 * ncols)()
    c_aoff = (ctypes.c_int64 * ncols)()
    c_vals = (ctypes.c_void_p * ncols)()
    c_es = (ctypes.c_int32 * ncols)()
    for idx, (col, (_vt, is_large, elem_size)) in enumerate(zip(cols, col_specs, strict=True)):
        val_arr = col.values
        val_buf = val_arr.buffers()[1]
        c_offs[idx] = col.buffers()[1].address
        c_i64[idx] = 1 if is_large else 0
        c_aoff[idx] = col.offset
        c_vals[idx] = (val_buf.address + val_arr.offset * elem_size) if val_buf is not None else 0
        c_es[idx] = elem_size

    nthreads = max(1, num_proc)
    res = lib.pack_bfd_arrow(
        table.num_rows,
        seq_length,
        batch_size,
        int(split_overflow),
        ncols,
        c_offs,
        c_i64,
        c_aoff,
        c_vals,
        c_es,
        nthreads,
    )
    try:
        nrows = lib.pack_result_num_rows(res)
        ntoks = lib.pack_result_total_tokens(res)
        nsl = lib.pack_result_total_seq_lengths(res)

        val_offs = np.empty(nrows + 1, dtype=np.int64)
        sl_offs = np.empty(nrows + 1, dtype=np.int32)
        sl_vals = np.empty(nsl, dtype=np.int32)
        out_np: list[np.ndarray] = []
        out_ptrs = (ctypes.c_void_p * ncols)()
        for idx, (vtype, _is_large, _es) in enumerate(col_specs):
            arr = np.empty(ntoks, dtype=vtype.to_pandas_dtype())
            out_np.append(arr)
            out_ptrs[idx] = arr.ctypes.data if ntoks else 0

        lib.pack_result_materialize(
            res,
            val_offs.ctypes.data,
            sl_offs.ctypes.data,
            sl_vals.ctypes.data if nsl else 0,
            out_ptrs,
            nthreads,
        )
    finally:
        lib.pack_result_destroy(res)

    out_cols: list[pa.Array | pa.ChunkedArray] = []
    for arr, (vtype, is_large, _es) in zip(out_np, col_specs, strict=True):
        if is_large:
            out_cols.append(
                pa.LargeListArray.from_arrays(pa.array(val_offs, type=pa.int64()), pa.array(arr, type=vtype))
            )
        else:
            out_cols.append(pa.chunked_array(_list_chunks_from_buffers(val_offs, arr, vtype), type=pa.list_(vtype)))

    # Match TRL _pack_bfd's seq_lengths element width: int64 when input_ids is LargeList, int32 when List.
    sl_vals_arr = (
        pa.array(sl_vals.astype(np.int64, copy=False), type=pa.int64())
        if col_specs[0][1]
        else pa.array(sl_vals, type=pa.int32())
    )
    out_cols.append(pa.ListArray.from_arrays(pa.array(sl_offs, type=pa.int32()), sl_vals_arr))
    return pa.Table.from_arrays(out_cols, names=[*table.column_names, "seq_lengths"])
