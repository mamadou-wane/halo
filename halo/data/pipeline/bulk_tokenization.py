"""Native C11 bulk BPE tokenization and parallel BFD sequence packing over Arrow buffers."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, DatasetInfo, Features, List, Value
from datasets.table import InMemoryTable
from tokenizers.normalizers import NFC as _HfNfcNormalizer
from transformers import AutoTokenizer

from halo.data.pipeline.unicode_tables import get_nfc_detail_tables, get_unicode_class_table
from halo.log import warn_once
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
_NATIVE_HEADERS = ("native_bpe_internal.h", "native_parquet_internal.h")
_NATIVE_SOURCE_SPECS: tuple[tuple[str, str], ...] = (
    ("native_bpe_init_create.c", "-O1"),
    ("native_bpe_hot_worker.c", "-O1"),
    ("native_bpe_sp_worker.c", "-O1"),
    ("native_bpe_sp_piece.c", "-O1"),
    ("native_fused_pq_bpe.c", "-O1"),
    ("native_bpe_init_merges.c", "-O1"),
    ("native_bfd_pack.c", "-O1"),
    ("native_bpe_hot_piece.c", "-O1"),
    ("native_bpe_json.c", "-O1"),
    ("native_bpe_init_maps.c", "-O1"),
    ("native_parquet_snappy.c", "-O1"),
    ("native_parquet_stream_exec.c", "-O1"),
    ("native_bpe_encode_gen.c", "-O0"),
    ("native_bpe_regex_nfc.c", "-O0"),
    ("native_bpe_regex_alt.c", "-O0"),
    ("native_bpe_encode_api.c", "-O0"),
    ("native_bpe_regex_cl100k.c", "-O0"),
    ("native_parquet_stream_plan.c", "-O0"),
)
# Balanced 14-TU unity compile schedule (merges cold -O0 TUs only; fits in one parallel wave on 16-CPU hosts).
_NATIVE_COMPILE_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("native_bpe_sp_piece", "-O1", ("native_bpe_sp_piece.c",)),
    ("native_bpe_init_create", "-O1", ("native_bpe_init_create.c",)),
    ("native_bpe_hot_worker", "-O1", ("native_bpe_hot_worker.c",)),
    ("native_bpe_sp_worker", "-O1", ("native_bpe_sp_worker.c",)),
    ("native_fused_pq_bpe", "-O1", ("native_fused_pq_bpe.c",)),
    ("native_bpe_init_merges", "-O1", ("native_bpe_init_merges.c",)),
    ("native_bpe_json", "-O1", ("native_bpe_json.c",)),
    ("native_bfd_pack", "-O1", ("native_bfd_pack.c",)),
    ("native_bpe_hot_piece", "-O1", ("native_bpe_hot_piece.c",)),
    ("native_parquet_snappy", "-O1", ("native_parquet_snappy.c",)),
    ("native_bpe_init_maps", "-O1", ("native_bpe_init_maps.c",)),
    ("native_parquet_stream_exec", "-O1", ("native_parquet_stream_exec.c",)),
    (
        "unity_o0_a",
        "-O0",
        ("native_bpe_encode_gen.c", "native_bpe_regex_nfc.c", "native_bpe_regex_alt.c", "native_bpe_encode_api.c"),
    ),
    ("unity_o0_b", "-O0", ("native_bpe_regex_cl100k.c", "native_parquet_stream_plan.c")),
)
_NATIVE_SOURCES = tuple(name for name, _ in _NATIVE_SOURCE_SPECS)
_NATIVE_OPT_BY_NAME: dict[str, str] = dict(_NATIVE_SOURCE_SPECS)

# Mutable module state (lowercase per Halo conventions).
_lib_lock = threading.Lock()
_build_lock = threading.Lock()
_prefetch_thread: threading.Thread | None = None
_native_lib: ctypes.CDLL | None = None
_native_lib_attempted = False
_model_cache: dict[str, _NativeBpeHandle | None] = {}
_prebuilt_models: dict[tuple[str, int, int, _NativeBpeSpec], int] = {}
_uclass_buf: bytes | None = None
_nfc_detail_buf: bytes | None = None
_warned_fallbacks: set[str] = set()


def _warn_fallback_once(key: str, message: str, *args: object) -> None:
    """Emit a fallback WARNING at most once per distinct reason per process."""
    with _lib_lock:
        warn_once(logger, _warned_fallbacks, key, message, *args)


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


def _join_prefetch_thread() -> None:
    with _lib_lock:
        thread = _prefetch_thread
    if thread is not None and thread.is_alive():
        thread.join()


def _cleanup_models() -> None:
    _join_prefetch_thread()
    for handle in _model_cache.values():
        if handle is not None:
            handle.close()
    _model_cache.clear()
    if _native_lib is not None:
        for ptr in _prebuilt_models.values():
            if ptr:
                _native_lib.bpe_destroy(ptr)
    _prebuilt_models.clear()


atexit.register(_cleanup_models)


def _configure_native_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.bpe_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.bpe_create.restype = ctypes.c_void_p
    lib.bpe_destroy.argtypes = [ctypes.c_void_p]
    lib.bpe_destroy.restype = None
    lib.bpe_model_vocab_count.argtypes = [ctypes.c_void_p]
    lib.bpe_model_vocab_count.restype = ctypes.c_int64
    lib.bpe_model_added_count.argtypes = [ctypes.c_void_p]
    lib.bpe_model_added_count.restype = ctypes.c_int64
    lib.bpe_model_total_vocab_size.argtypes = [ctypes.c_void_p]
    lib.bpe_model_total_vocab_size.restype = ctypes.c_int64
    lib.bpe_model_added_fingerprint.argtypes = [ctypes.c_void_p]
    lib.bpe_model_added_fingerprint.restype = ctypes.c_uint64
    lib.bpe_model_token_to_id.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    lib.bpe_model_token_to_id.restype = ctypes.c_int32

    lib.bpe_encode_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_void_p,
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
    lib.bpe_encode_arrow_chunks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int32,
    ]
    lib.bpe_encode_arrow_chunks.restype = ctypes.c_void_p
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
    lib.tok_result_fb_str_offs.argtypes = [ctypes.c_void_p]
    lib.tok_result_fb_str_offs.restype = ctypes.POINTER(ctypes.c_int64)
    lib.tok_result_fb_str_bytes.argtypes = [ctypes.c_void_p]
    lib.tok_result_fb_str_bytes.restype = ctypes.POINTER(ctypes.c_uint8)
    lib.tok_result_fb_str_len.argtypes = [ctypes.c_void_p]
    lib.tok_result_fb_str_len.restype = ctypes.c_int64
    lib.parquet_fused_encode_text_column.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int32,
    ]
    lib.parquet_fused_encode_text_column.restype = ctypes.c_void_p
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
    lib.pack_bfd_from_tok_result.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.pack_bfd_from_tok_result.restype = ctypes.c_void_p
    lib.pack_result_kept_docs.argtypes = [ctypes.c_void_p]
    lib.pack_result_kept_docs.restype = ctypes.c_int64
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

    lib.parquet_decode_string_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
    ]
    lib.parquet_decode_string_chunk.restype = ctypes.c_void_p
    lib.pq_col_num_values.argtypes = [ctypes.c_void_p]
    lib.pq_col_num_values.restype = ctypes.c_int64
    lib.pq_col_total_bytes.argtypes = [ctypes.c_void_p]
    lib.pq_col_total_bytes.restype = ctypes.c_int64
    lib.pq_col_null_count.argtypes = [ctypes.c_void_p]
    lib.pq_col_null_count.restype = ctypes.c_int64
    lib.pq_col_materialize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.pq_col_materialize.restype = None
    lib.pq_col_destroy.argtypes = [ctypes.c_void_p]
    lib.pq_col_destroy.restype = None

    lib.parquet_plan_stream_string_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
    ]
    lib.parquet_plan_stream_string_chunk.restype = ctypes.c_void_p
    lib.pq_stream_num_parts.argtypes = [ctypes.c_void_p]
    lib.pq_stream_num_parts.restype = ctypes.c_int32
    lib.pq_stream_part_rows.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.pq_stream_part_rows.restype = ctypes.c_int64
    lib.pq_stream_part_max_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.pq_stream_part_max_bytes.restype = ctypes.c_int64
    lib.parquet_stream_string_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.parquet_stream_string_chunk.restype = ctypes.c_int
    lib.pq_stream_pack_validity.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.pq_stream_pack_validity.restype = None
    lib.pq_stream_destroy.argtypes = [ctypes.c_void_p]
    lib.pq_stream_destroy.restype = None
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


def _native_source_paths() -> list[Path] | None:
    base = Path(__file__).parent
    paths = [*(base / name for name in _NATIVE_HEADERS), *(base / name for name in _NATIVE_SOURCES)]
    return paths if all(path.is_file() for path in paths) else None


def _compile_native_units(compiler: str, srcs: list[Path], out_so: Path) -> bool:
    base_dir = srcs[0].parent
    by_name = {src.name: src for src in srcs if src.suffix == ".c"}
    work_dir = out_so.parent / f".build.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        qcc = shlex.quote(compiler)
        common = "-std=c11 -fPIC -fvisibility=hidden -pthread -pipe"
        qinc = shlex.quote(str(base_dir))
        compile_cmds: list[str] = []
        objs: list[Path] = []
        for idx, (stem, opt, members) in enumerate(_NATIVE_COMPILE_GROUPS):
            obj = work_dir / f"{stem}.o"
            objs.append(obj)
            if len(members) == 1:
                unit_src = by_name[members[0]]
                inc_flag = ""
            else:
                unit_src = work_dir / f"{stem}.c"
                unit_src.write_text("".join(f'#include "{m}"\n' for m in members))
                inc_flag = f"-I{qinc} "
            compile_cmds.append(
                f"{qcc} {opt} {common} {inc_flag}-c {shlex.quote(str(unit_src))} -o {shlex.quote(str(obj))} & p{idx}=$!"
            )
        wait_cmds = [f"wait $p{idx} || rc=1" for idx in range(len(objs))]
        qobjs = " ".join(shlex.quote(str(obj)) for obj in objs)
        link_flags = "-shared -pthread -Wl,--build-id=none" if sys.platform.startswith("linux") else "-shared -pthread"
        link_cmd = f"{qcc} {link_flags} {qobjs} -o {shlex.quote(str(out_so))}"
        # Single sh -c invocation runs all 14 C compiles in parallel in the OS without competing for the Python GIL.
        script = "rc=0; " + "; ".join(compile_cmds) + "; " + "; ".join(wait_cmds) + f"; [ $rc -eq 0 ] && {link_cmd}"
        proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            _warn_fallback_once(
                "lib:build_failed",
                "Native C11 build failed (rc=%d): %s; falling back to standard Python tokenization/packing/Parquet paths.",
                proc.returncode,
                proc.stderr.strip(),
            )
            return False
        return True
    except OSError as exc:
        _warn_fallback_once(
            "lib:build_oserror",
            "Native C11 build failed (%s); falling back to standard Python tokenization/packing/Parquet paths.",
            exc,
        )
        return False
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _ensure_unicode_tables() -> tuple[bytes, bytes]:
    global _uclass_buf, _nfc_detail_buf
    with _lib_lock:
        if _uclass_buf is None:
            _uclass_buf = get_unicode_class_table()
        if _nfc_detail_buf is None:
            _nfc_detail_buf = get_nfc_detail_tables()
        return _uclass_buf, _nfc_detail_buf


def _ensure_unicode_tables_for_spec(spec: _NativeBpeSpec) -> tuple[bytes | None, bytes | None]:
    if spec.regex_kind == _REGEX_NONE and not spec.needs_nfc:
        return None, None
    return _ensure_unicode_tables()


def _unicode_table_args(uclass_buf: bytes | None, nfc_buf: bytes | None) -> tuple[int | None, int | None, int]:
    uclass_ptr = ctypes.cast(ctypes.c_char_p(uclass_buf), ctypes.c_void_p).value if uclass_buf is not None else 0
    nfc_ptr = ctypes.cast(ctypes.c_char_p(nfc_buf), ctypes.c_void_p).value if nfc_buf is not None else 0
    nfc_len = len(nfc_buf) if nfc_buf is not None else 0
    return uclass_ptr, nfc_ptr, nfc_len


def _extract_tokenizer_header_fields_window(raw: bytes, limit: int) -> tuple[Any, Any] | None:
    text = raw[: min(len(raw), limit)].decode("utf-8", errors="ignore")
    decoder = json.JSONDecoder()
    n = len(text)
    pos = 0
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    if pos >= n or text[pos] != "{":
        return None
    pos += 1
    found: dict[str, Any] = {}
    while pos < n:
        while pos < n and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or text[pos] == "}":
            break
        if text[pos] != '"':
            return None
        try:
            key, pos = decoder.raw_decode(text, pos)
        except ValueError:
            return None
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        if pos >= n or text[pos] != ":":
            return None
        pos += 1
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        if key == "model":
            break
        try:
            val, pos = decoder.raw_decode(text, pos)
        except ValueError:
            return None
        if key in ("normalizer", "pre_tokenizer"):
            found[key] = val
            if len(found) == 2:
                return found["normalizer"], found["pre_tokenizer"]
    if "normalizer" in found and "pre_tokenizer" in found:
        return found["normalizer"], found["pre_tokenizer"]
    return None


def _extract_tokenizer_header_fields(raw: bytes) -> tuple[Any, Any] | None:
    """Walk top-level keys of ``tokenizer.json`` before ``"model"`` and return ``(normalizer, pre_tokenizer)``.

    Returns ``None`` unless BOTH top-level keys are explicitly encountered before ``"model"`` (never silently treats a
    missing or post-``"model"`` ``"normalizer"`` as ``None`` / ``needs_nfc=False``).
    """
    if len(raw) > 8192:
        fast = _extract_tokenizer_header_fields_window(raw, 8192)
        if fast is not None:
            return fast
    return _extract_tokenizer_header_fields_window(raw, 2 * 1024 * 1024)


def _extract_tokenizer_header_from_file(tok_path: Path) -> tuple[Any, Any] | None:
    try:
        with tok_path.open("rb") as fh:
            head = fh.read(8192)
            fast = _extract_tokenizer_header_fields_window(head, 8192)
            if fast is not None or len(head) < 8192:
                return fast
            rest = fh.read(2 * 1024 * 1024 - len(head))
        return _extract_tokenizer_header_fields_window(head + rest, 2 * 1024 * 1024)
    except OSError:
        return None


def _bpe_create_from_file(
    lib: ctypes.CDLL,
    tok_path: Path,
    spec: _NativeBpeSpec,
    uclass_ptr: int | None,
    nfc_ptr: int | None,
    nfc_len: int,
    num_proc: int,
) -> int:
    """Create a native ``BpeModel*`` directly from a zero-copy ``mmap`` of ``tokenizer.json``."""
    try:
        with pa.memory_map(str(tok_path), "r") as mm:
            buf = mm.read_buffer()
            return int(
                lib.bpe_create(
                    buf.address,
                    len(buf),
                    uclass_ptr,
                    nfc_ptr,
                    nfc_len,
                    spec.regex_kind,
                    int(spec.is_byte_level),
                    int(spec.needs_nfc),
                    max(1, num_proc),
                )
                or 0
            )
    except (OSError, pa.ArrowException):
        raw = tok_path.read_bytes()
        return int(
            lib.bpe_create(
                raw,
                len(raw),
                uclass_ptr,
                nfc_ptr,
                nfc_len,
                spec.regex_kind,
                int(spec.is_byte_level),
                int(spec.needs_nfc),
                max(1, num_proc),
            )
            or 0
        )


def _try_prebuilt_tokenizer_model(lib: ctypes.CDLL, tokenizer_dir: str, num_proc: int) -> None:
    """Speculatively parse local ``tokenizer.json`` into a native ``BpeModel*`` while HF tokenizer loads."""
    tok_path = Path(tokenizer_dir) / "tokenizer.json"
    if not tok_path.is_file():
        return
    try:
        resolved_path = str(tok_path.resolve())
        stat = tok_path.stat()
    except OSError:
        return
    header = _extract_tokenizer_header_from_file(tok_path)
    if header is None:
        return
    norm_json, pre_json = header
    spec = resolve_native_bpe_spec(norm_json, pre_json)
    if spec is None:
        return

    prebuilt_key = (resolved_path, stat.st_size, stat.st_mtime_ns, spec)
    with _lib_lock:
        if prebuilt_key in _prebuilt_models:
            return
    uclass_buf, nfc_buf = _ensure_unicode_tables_for_spec(spec)
    uclass_ptr, nfc_ptr, nfc_len = _unicode_table_args(uclass_buf, nfc_buf)
    try:
        ptr = _bpe_create_from_file(lib, tok_path, spec, uclass_ptr, nfc_ptr, nfc_len, num_proc)
    except OSError:
        return
    if not ptr:
        return
    with _lib_lock:
        if prebuilt_key in _prebuilt_models:
            lib.bpe_destroy(ptr)
        else:
            _prebuilt_models[prebuilt_key] = ptr


def _ensure_native_lib_loaded() -> ctypes.CDLL | None:
    global _native_lib, _native_lib_attempted
    if _native_lib_attempted:
        return _native_lib
    with _build_lock:
        if _native_lib_attempted:
            return _native_lib
        paths = _native_source_paths()
        if paths is None:
            _warn_fallback_once(
                "lib:missing_sources",
                "Native C11 source files not found; falling back to standard Python tokenization/packing/Parquet paths.",
            )
            _native_lib_attempted = True
            return None
        hasher = hashlib.sha256(b"O1-unity14-sp-l2shared-v12\0")
        for path in paths:
            hasher.update(path.name.encode())
            hasher.update(b"\0")
            hasher.update(_NATIVE_OPT_BY_NAME.get(path.name, "").encode())
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
        digest = hasher.hexdigest()[:16]
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        so_path = _native_cache_dir() / f"native_bpe_{digest}_{platform.machine()}{ext}"
        if not so_path.is_file():
            compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
            if compiler is None:
                _warn_fallback_once(
                    "lib:no_compiler",
                    "No C compiler (gcc/clang/cc) found; falling back to standard Python tokenization/packing/Parquet paths.",
                )
                _native_lib_attempted = True
                return None
            tmp_so = so_path.with_name(f"{so_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp{ext}")
            if not _compile_native_units(compiler, paths, tmp_so):
                tmp_so.unlink(missing_ok=True)
                _native_lib_attempted = True
                return None
            try:
                os.replace(tmp_so, so_path)
            except OSError as exc:
                _warn_fallback_once(
                    "lib:publish_failed",
                    "Native C11 library publish failed (%s); falling back to standard Python tokenization/packing/Parquet paths.",
                    exc,
                )
                tmp_so.unlink(missing_ok=True)
                _native_lib_attempted = True
                return None
        try:
            _native_lib = _configure_native_lib(ctypes.CDLL(str(so_path)))
        except OSError as exc:
            _warn_fallback_once(
                "lib:load_failed",
                "Could not load compiled native BPE library %s (%s); falling back to standard Python tokenization/packing/Parquet paths.",
                so_path,
                exc,
            )
            _native_lib = None
        _native_lib_attempted = True
        return _native_lib


def prefetch_native_bpe_lib(tokenizer_dir: str | None = None, *, num_proc: int = 1) -> None:
    """Start compiling/loading the native C11 library (and optional local BPE model) in a worker thread."""
    global _prefetch_thread
    if _native_lib_attempted:
        return
    with _lib_lock:
        if _native_lib_attempted or _prefetch_thread is not None:
            return
        if _native_source_paths() is None:
            return

        def worker() -> None:
            lib = _ensure_native_lib_loaded()
            if lib is not None and tokenizer_dir is not None:
                _try_prebuilt_tokenizer_model(lib, tokenizer_dir, max(1, num_proc))

        thread = threading.Thread(target=worker, name="halo-native-build", daemon=False)
        _prefetch_thread = thread
        thread.start()


def get_native_bpe_lib() -> ctypes.CDLL | None:
    """Compile (once per source digest) and load the native C11 BPE + BFD + Parquet library, or ``None``."""
    _join_prefetch_thread()
    if _native_lib_attempted:
        return _native_lib
    return _ensure_native_lib_loaded()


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
    res = lib.bpe_encode_arrow(handle.ptr, len(arr), off_ptr, 0, arr.offset, dat_ptr, val_ptr, 0, 0, 0, 0, -1, 1, 1)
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


def _fnv1a_added_fingerprint(added_decoder: dict[int, Any]) -> tuple[int, bool]:
    """Return ``(xor_fingerprint, all_plain_flags)`` matching ``fnv1a_added`` in ``native_bpe_init.c``."""
    fp = 0
    for aid, obj in added_decoder.items():
        if obj.single_word or obj.lstrip or obj.rstrip or obj.normalized:
            return 0, False
        h = (14695981039346656037 ^ (int(aid) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        for byte in obj.content.encode("utf-8"):
            h = ((h ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        fp ^= h
    return fp, True


def _try_local_tokenizer_info(tokenizer: Any, backend: Any) -> tuple[Path, str, int, int, str, int, int, int] | None:
    """Resolve local ``tokenizer.json`` metadata & added-token fingerprint without serializing ``backend.to_str()``."""
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if not isinstance(name_or_path, (str, os.PathLike)):
        return None
    tok_path = Path(name_or_path) / "tokenizer.json"
    if not tok_path.is_file():
        return None
    if not hasattr(backend, "get_vocab_size") or not hasattr(backend, "get_added_tokens_decoder"):
        return None
    try:
        added_decoder = backend.get_added_tokens_decoder()
        added_fp, flags_ok = _fnv1a_added_fingerprint(added_decoder)
        if not flags_ok:
            return None
        base_vocab = int(backend.get_vocab_size(with_added_tokens=False))
        resolved_path = str(tok_path.resolve())
        stat = tok_path.stat()
    except OSError:
        return None
    key = f"file:{resolved_path}:{stat.st_size}:{stat.st_mtime_ns}:{base_vocab}:{len(added_decoder)}:{added_fp}"
    return tok_path, resolved_path, stat.st_size, stat.st_mtime_ns, key, base_vocab, len(added_decoder), added_fp


_LAZY_DECLINED_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_moe"})
_nfc_normalizer_singleton: Any = None


def _get_nfc_normalizer() -> Any:
    global _nfc_normalizer_singleton
    if _nfc_normalizer_singleton is None:
        _nfc_normalizer_singleton = _HfNfcNormalizer()
    return _nfc_normalizer_singleton


def _extract_special_token_str(raw_val: Any) -> tuple[bool, str | None]:
    if raw_val is None:
        return True, None
    if isinstance(raw_val, str):
        return True, raw_val
    if isinstance(raw_val, dict):
        content = raw_val.get("content")
        if isinstance(content, str):
            return True, content
    return False, None


class LazyNativeTokenizer:
    """Native-backed lazy tokenizer proxy that defers ``AutoTokenizer.from_pretrained`` until needed.

    Satisfies the text-mode native tokenization fast path (special token names/IDs, ``len(tok)``, and the
    pre-built C11 ``BpeModel`` handle) with zero Hugging Face tokenizer load. Accessing ``backend_tokenizer``,
    calling the tokenizer directly, or accessing any uncovered attribute transparently materializes the real
    ``AutoTokenizer`` and replays all configured overrides.
    """

    def __init__(
        self,
        *,
        model_dir: str,
        trust_remote_code: bool,
        overrides_fn: Any,
        lib: ctypes.CDLL,
        handle: _NativeBpeHandle,
        vocab_len: int,
        eos_token: str | None,
        eos_token_id: int | None,
        pad_token: str | None,
        pad_token_id: int | None,
        bos_token: str | None,
        bos_token_id: int | None,
    ) -> None:
        self.name_or_path = model_dir
        self._trust_remote_code = trust_remote_code
        self._overrides_fn = overrides_fn
        self._lib = lib
        self._handle = handle
        self._vocab_len = vocab_len
        self._eos_token = eos_token
        self._eos_token_id = eos_token_id
        self._pad_token = pad_token
        self._pad_token_id = pad_token_id
        self._bos_token = bos_token
        self._bos_token_id = bos_token_id
        self._mutated_tokens: dict[str, str | None] = {}
        self._hf_tokenizer: Any = None

    @property
    def is_hf_loaded(self) -> bool:
        return self._hf_tokenizer is not None

    def _ensure_hf(self) -> Any:
        if self._hf_tokenizer is None:
            tok = AutoTokenizer.from_pretrained(self.name_or_path, trust_remote_code=self._trust_remote_code)
            if self._overrides_fn is not None:
                self._overrides_fn(tok)
            for attr, val in self._mutated_tokens.items():
                setattr(tok, attr, val)
            self._hf_tokenizer = tok
        return self._hf_tokenizer

    def _lookup_token_id(self, token: str | None) -> int | None:
        if token is None:
            return None
        enc = token.encode("utf-8")
        tid = int(self._lib.bpe_model_token_to_id(self._handle.ptr, enc, len(enc)))
        return tid if tid >= 0 else None

    @property
    def eos_token(self) -> str | None:
        return self._hf_tokenizer.eos_token if self._hf_tokenizer is not None else self._eos_token

    @eos_token.setter
    def eos_token(self, value: str | None) -> None:
        if self._hf_tokenizer is not None:
            self._hf_tokenizer.eos_token = value
            return
        tid = self._lookup_token_id(value)
        if value is not None and tid is None:
            self._ensure_hf().eos_token = value
            return
        self._eos_token = value
        self._eos_token_id = tid
        self._mutated_tokens["eos_token"] = value

    @property
    def eos_token_id(self) -> int | None:
        return self._hf_tokenizer.eos_token_id if self._hf_tokenizer is not None else self._eos_token_id

    @property
    def pad_token(self) -> str | None:
        return self._hf_tokenizer.pad_token if self._hf_tokenizer is not None else self._pad_token

    @pad_token.setter
    def pad_token(self, value: str | None) -> None:
        if self._hf_tokenizer is not None:
            self._hf_tokenizer.pad_token = value
            return
        tid = self._lookup_token_id(value)
        if value is not None and tid is None:
            self._ensure_hf().pad_token = value
            return
        self._pad_token = value
        self._pad_token_id = tid
        self._mutated_tokens["pad_token"] = value

    @property
    def pad_token_id(self) -> int | None:
        return self._hf_tokenizer.pad_token_id if self._hf_tokenizer is not None else self._pad_token_id

    @property
    def bos_token(self) -> str | None:
        return self._hf_tokenizer.bos_token if self._hf_tokenizer is not None else self._bos_token

    @bos_token.setter
    def bos_token(self, value: str | None) -> None:
        if self._hf_tokenizer is not None:
            self._hf_tokenizer.bos_token = value
            return
        tid = self._lookup_token_id(value)
        if value is not None and tid is None:
            self._ensure_hf().bos_token = value
            return
        self._bos_token = value
        self._bos_token_id = tid
        self._mutated_tokens["bos_token"] = value

    @property
    def bos_token_id(self) -> int | None:
        return self._hf_tokenizer.bos_token_id if self._hf_tokenizer is not None else self._bos_token_id

    @property
    def backend_tokenizer(self) -> Any:
        return self._ensure_hf().backend_tokenizer

    def __len__(self) -> int:
        if self._hf_tokenizer is not None:
            return len(self._hf_tokenizer)
        return self._vocab_len

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._ensure_hf()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ensure_hf(), name)


def try_load_lazy_native_tokenizer(
    model_name_or_path: str,
    *,
    mode: str,
    is_vlm: bool,
    trust_remote_code: bool,
    pad_token: str | None,
    eos_token: str | None,
    bos_token: str | None,
    chat_template: str | None,
    num_proc: int,
    overrides_fn: Any = None,
) -> LazyNativeTokenizer | None:
    """Build a :class:`LazyNativeTokenizer` directly from local ``tokenizer.json`` + ``tokenizer_config.json``.

    Returns ``None`` on any non-text, VLM, remote, custom-code, declined ``model_type`` (e.g., Qwen3.5), or
    unsupported tokenizer spec so the caller falls back cleanly to ``AutoTokenizer.from_pretrained``.
    """
    if mode != "text" or is_vlm or trust_remote_code or chat_template:
        return None
    model_dir = Path(model_name_or_path)
    if not model_dir.is_dir():
        return None
    tok_path = model_dir / "tokenizer.json"
    tc_path = model_dir / "tokenizer_config.json"
    if not tok_path.is_file() or not tc_path.is_file():
        return None

    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(cfg, dict):
            return None
        if cfg.get("auto_map") or cfg.get("model_type") in _LAZY_DECLINED_MODEL_TYPES:
            return None

    try:
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(tc, dict):
        return None
    if tc.get("auto_map") or tc.get("use_fast") is False or tc.get("fix_mistral_regex"):
        return None

    stm: dict[str, Any] = {}
    stm_path = model_dir / "special_tokens_map.json"
    if stm_path.is_file():
        try:
            loaded_stm = json.loads(stm_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(loaded_stm, dict):
            return None
        stm = loaded_stm

    ok_eos, tc_eos = _extract_special_token_str(
        tc.get("eos_token") if tc.get("eos_token") is not None else stm.get("eos_token")
    )
    ok_pad, tc_pad = _extract_special_token_str(
        tc.get("pad_token") if tc.get("pad_token") is not None else stm.get("pad_token")
    )
    ok_bos, tc_bos = _extract_special_token_str(
        tc.get("bos_token") if tc.get("bos_token") is not None else stm.get("bos_token")
    )
    if not (ok_eos and ok_pad and ok_bos):
        return None

    eff_eos = eos_token if eos_token else tc_eos
    eff_pad = pad_token if pad_token else tc_pad
    eff_bos = bos_token if bos_token else tc_bos
    if eff_pad is None:
        eff_pad = eff_eos

    lib = get_native_bpe_lib()
    if lib is None:
        return None

    try:
        resolved_path = str(tok_path.resolve())
        stat = tok_path.stat()
    except OSError:
        return None

    lazy_cache_key = f"lazy:{resolved_path}:{stat.st_size}:{stat.st_mtime_ns}"
    handle: _NativeBpeHandle | None = None
    with _lib_lock:
        if lazy_cache_key in _model_cache:
            handle = _model_cache[lazy_cache_key]
            if handle is None:
                return None

    if handle is None:
        header = _extract_tokenizer_header_from_file(tok_path)
        if header is None:
            with _lib_lock:
                _model_cache[lazy_cache_key] = None
            return None
        norm_json, pre_json = header
        spec = resolve_native_bpe_spec(norm_json, pre_json)
        if spec is None:
            with _lib_lock:
                _model_cache[lazy_cache_key] = None
            return None

        prebuilt_key = (resolved_path, stat.st_size, stat.st_mtime_ns, spec)
        with _lib_lock:
            ptr = _prebuilt_models.pop(prebuilt_key, 0)
        if not ptr:
            uclass_buf, nfc_buf = _ensure_unicode_tables_for_spec(spec)
            uclass_ptr, nfc_ptr, nfc_len = _unicode_table_args(uclass_buf, nfc_buf)
            try:
                ptr = _bpe_create_from_file(lib, tok_path, spec, uclass_ptr, nfc_ptr, nfc_len, num_proc)
            except OSError:
                return None
        if not ptr:
            with _lib_lock:
                _model_cache[lazy_cache_key] = None
            return None

        candidate = _NativeBpeHandle(lib, ptr, spec)
        with _lib_lock:
            existing = _model_cache.get(lazy_cache_key)
            if existing is not None:
                candidate.close()
                handle = existing
            else:
                _model_cache[lazy_cache_key] = candidate
                handle = candidate

    vocab_len = int(lib.bpe_model_total_vocab_size(handle.ptr))
    if vocab_len <= 0:
        return None

    def _resolve_id(tok_str: str | None) -> tuple[bool, int | None]:
        if tok_str is None:
            return True, None
        enc = tok_str.encode("utf-8")
        tid = int(lib.bpe_model_token_to_id(handle.ptr, enc, len(enc)))
        return (tid >= 0), (tid if tid >= 0 else None)

    eos_ok, eos_id = _resolve_id(eff_eos)
    pad_ok, pad_id = _resolve_id(eff_pad)
    bos_ok, bos_id = _resolve_id(eff_bos)
    if not (eos_ok and pad_ok and bos_ok):
        return None

    # Verify every added_tokens_decoder entry in tokenizer_config.json matches the native handle's token table.
    atd = tc.get("added_tokens_decoder")
    if isinstance(atd, dict):
        for raw_tid, entry in atd.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("content"), str):
                return None
            try:
                expected_tid = int(raw_tid)
            except (TypeError, ValueError):
                return None
            enc = entry["content"].encode("utf-8")
            got_tid = int(lib.bpe_model_token_to_id(handle.ptr, enc, len(enc)))
            if got_tid != expected_tid:
                return None
    for extra_key in ("additional_special_tokens", "extra_special_tokens"):
        extra_toks = tc.get(extra_key) if tc.get(extra_key) is not None else stm.get(extra_key)
        if isinstance(extra_toks, list):
            for entry in extra_toks:
                ok_t, tok_s = _extract_special_token_str(entry)
                if not ok_t:
                    return None
                if tok_s is not None:
                    enc = tok_s.encode("utf-8")
                    if int(lib.bpe_model_token_to_id(handle.ptr, enc, len(enc))) < 0:
                        return None

    return LazyNativeTokenizer(
        model_dir=model_name_or_path,
        trust_remote_code=trust_remote_code,
        overrides_fn=overrides_fn,
        lib=lib,
        handle=handle,
        vocab_len=vocab_len,
        eos_token=eff_eos,
        eos_token_id=eos_id,
        pad_token=eff_pad,
        pad_token_id=pad_id,
        bos_token=eff_bos,
        bos_token_id=bos_id,
    )


def _get_native_bpe_handle(tokenizer: Any, num_proc: int) -> tuple[ctypes.CDLL, _NativeBpeHandle] | None:
    if isinstance(tokenizer, LazyNativeTokenizer) and not tokenizer.is_hf_loaded:
        return (tokenizer._lib, tokenizer._handle)
    tok_name = getattr(tokenizer, "name_or_path", "") or type(tokenizer).__name__
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        _warn_fallback_once(
            f"bpe:no_backend:{tok_name}",
            "Tokenizer %s has no fast backend_tokenizer; falling back to HuggingFace coordinated_map.",
            tok_name,
        )
        return None
    lib = get_native_bpe_lib()
    if lib is None:
        return None

    local_info = _try_local_tokenizer_info(tokenizer, backend)
    json_bytes: bytes | None = None
    if local_info is not None:
        tok_path, resolved_path, fsize, fmtime, key, expected_vocab, expected_added, expected_fp = local_info
        from_disk = True
    else:
        tok_path = None
        resolved_path = ""
        fsize = fmtime = 0
        json_bytes = backend.to_str().encode("utf-8")
        key = hashlib.sha256(json_bytes).hexdigest()
        expected_vocab = expected_added = expected_fp = -1
        from_disk = False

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
            if json_bytes is None and tok_path is not None:
                json_bytes = tok_path.read_bytes()
            parsed = json.loads(json_bytes or b"{}")
            norm_json, pre_json = parsed.get("normalizer"), parsed.get("pre_tokenizer")
        spec = resolve_native_bpe_spec(norm_json, pre_json)
    except (ValueError, TypeError, OSError):
        norm_json, pre_json, spec = None, None, None
    if spec is None:
        norm_type = norm_json.get("type") if isinstance(norm_json, dict) else None
        pre_type = pre_json.get("type") if isinstance(pre_json, dict) else None
        _warn_fallback_once(
            f"bpe:spec:{tok_name}:{norm_type}:{pre_type}",
            "Unsupported native BPE spec for %s (normalizer=%s, pre_tokenizer=%s); "
            "falling back to HuggingFace coordinated_map.",
            tok_name,
            norm_type,
            pre_type,
        )
        with _lib_lock:
            _model_cache[key] = None
        return None

    uclass_buf, nfc_buf = _ensure_unicode_tables_for_spec(spec)
    uclass_ptr, nfc_ptr, nfc_len = _unicode_table_args(uclass_buf, nfc_buf)

    ptr = 0
    if from_disk:
        prebuilt_key = (resolved_path, fsize, fmtime, spec)
        with _lib_lock:
            ptr = _prebuilt_models.pop(prebuilt_key, 0)
    if not ptr:
        if json_bytes is None and tok_path is not None:
            try:
                ptr = _bpe_create_from_file(lib, tok_path, spec, uclass_ptr, nfc_ptr, nfc_len, num_proc)
            except OSError:
                json_bytes = backend.to_str().encode("utf-8")
                from_disk = False
        if not ptr and json_bytes is not None:
            ptr = lib.bpe_create(
                json_bytes,
                len(json_bytes),
                uclass_ptr,
                nfc_ptr,
                nfc_len,
                spec.regex_kind,
                int(spec.is_byte_level),
                int(spec.needs_nfc),
                max(1, num_proc),
            )

    # If local tokenizer.json diverged from live backend (e.g. in-memory mutations), fall back to backend.to_str().
    if from_disk and (
        not ptr
        or lib.bpe_model_vocab_count(ptr) != expected_vocab
        or lib.bpe_model_added_count(ptr) != expected_added
        or lib.bpe_model_added_fingerprint(ptr) != expected_fp
    ):
        if ptr:
            lib.bpe_destroy(ptr)
        json_bytes = backend.to_str().encode("utf-8")
        key = hashlib.sha256(json_bytes).hexdigest()
        with _lib_lock:
            if key in _model_cache:
                cached = _model_cache[key]
                return (lib, cached) if cached is not None else None
        ptr = lib.bpe_create(
            json_bytes,
            len(json_bytes),
            uclass_ptr,
            nfc_ptr,
            nfc_len,
            spec.regex_kind,
            int(spec.is_byte_level),
            int(spec.needs_nfc),
            max(1, num_proc),
        )

    if not ptr:
        _warn_fallback_once(
            f"bpe:create:{tok_name}",
            "Native BPE initialization declined %s (non-BPE model or unsupported added-token flags); "
            "falling back to HuggingFace coordinated_map.",
            tok_name,
        )
        with _lib_lock:
            _model_cache[key] = None
        return None

    handle = _NativeBpeHandle(lib, ptr, spec)
    got = _encode_probe_with_handle(lib, handle, _PROBE_TEXTS)
    expected = [enc.ids for enc in backend.encode_batch_fast(list(_PROBE_TEXTS), add_special_tokens=False)]
    if got != expected:
        _warn_fallback_once(
            f"bpe:probe:{tok_name}",
            "Native BPE probe mismatch for %s; falling back to HuggingFace coordinated_map.",
            tok_name,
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
    num_proc: int = 1,
) -> list[list[int]]:
    def _encode_chunk(chunk: list[str]) -> list[list[int]]:
        encodings = backend.encode_batch_fast(chunk, add_special_tokens=False)
        chunk_out: list[list[int]] = []
        for enc in encodings:
            ids = enc.ids
            if cap is not None and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids = [*ids, eos_id]
            chunk_out.append(ids)
        return chunk_out

    n = len(texts)
    workers = min(max(1, num_proc), n // 32)
    if workers <= 1:
        return _encode_chunk(texts)
    step = (n + workers - 1) // workers
    chunks = [texts[i : i + step] for i in range(0, n, step)]
    out: list[list[int]] = []
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        for chunk_ids in pool.map(_encode_chunk, chunks):
            out.extend(chunk_ids)
    return out


def _pack_arrow_str_chunks(chunks: list[pa.Array]) -> tuple[Any, ...]:
    """Pack non-empty Arrow String/LargeString chunks into C pointer arrays for ``bpe_encode_arrow_chunks``."""
    nc = len(chunks)
    c_rows = (ctypes.c_int64 * nc)()
    c_offs = (ctypes.c_void_p * nc)()
    c_i64 = (ctypes.c_int32 * nc)()
    c_aoff = (ctypes.c_int64 * nc)()
    c_data = (ctypes.c_void_p * nc)()
    c_val = (ctypes.c_void_p * nc)()
    for idx, arr in enumerate(chunks):
        bufs = arr.buffers()
        c_rows[idx] = len(arr)
        c_offs[idx] = bufs[1].address
        c_i64[idx] = 1 if pa.types.is_large_string(arr.type) else 0
        c_aoff[idx] = arr.offset
        c_data[idx] = bufs[2].address if bufs[2] is not None else 0
        c_val[idx] = bufs[0].address if bufs[0] is not None else 0
    return nc, c_rows, c_offs, c_i64, c_aoff, c_data, c_val


def _encode_fallbacks(
    lib: ctypes.CDLL,
    handle: _NativeBpeHandle,
    get_backend: Any,
    raw_col: pa.ChunkedArray,
    packed_chunks: tuple[Any, ...],
    fb_indices: np.ndarray,
    fb_reasons: np.ndarray,
    *,
    max_length: int,
    truncate: bool,
    append_eos: bool,
    eos_id: int | None,
    num_proc: int,
    total_docs: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    nfb = len(fb_indices)
    texts = [raw_col[int(i)].as_py() for i in fb_indices]
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    c_eos = int(eos_id) if add_eos else -1
    results: list[list[int] | np.ndarray | None] = [None] * nfb
    fb_threads = max(1, min(num_proc, (nfb + 7) // 8))

    # Reason 2 (NFC trigger with only code points assigned in Python unicodedata, no literal added tokens): a string
    # already NFC in CPython's newer Unicode table is unchanged by HF tokenizers' older NFC table, so it re-encodes
    # straight from ``raw_col`` via ``row_indices`` without copying. Any non-NFC reason-2 doc and any reason-3 doc
    # delegates normalization to Rust's standalone ``tokenizers.normalizers.NFC`` (same crate/Unicode table as
    # ``backend.normalizer``) so combining-mark ordering matches HF tokenizers bit-for-bit without forcing a lazy
    # ``AutoTokenizer`` load. Only non-NFC fallbacks materialize ``backend_tokenizer``.
    inplace_positions: list[int] = []
    inplace_row_ids: list[int] = []
    nfc_positions: list[int] = []
    nfc_texts: list[str] = []
    hf_positions: list[int] = []
    normalizer = _get_nfc_normalizer() if handle.spec.needs_nfc else None
    for pos in range(nfb):
        reason = int(fb_reasons[pos])
        if reason == 2:
            text = texts[pos]
            if unicodedata.is_normalized("NFC", text):
                inplace_positions.append(pos)
                inplace_row_ids.append(int(fb_indices[pos]))
            elif normalizer is not None:
                norm = normalizer.normalize_str(text)
                if norm:
                    nfc_positions.append(pos)
                    nfc_texts.append(norm)
                else:
                    hf_positions.append(pos)
            else:
                hf_positions.append(pos)
        elif reason == 3 and normalizer is not None:
            norm = normalizer.normalize_str(texts[pos])
            if norm:
                nfc_positions.append(pos)
                nfc_texts.append(norm)
            else:
                hf_positions.append(pos)
        else:
            hf_positions.append(pos)

    nc, c_rows, c_offs, c_i64, c_aoff, c_data, c_val = packed_chunks

    # Fast path: every fallback doc was already NFC (zero copy, direct C materialize).
    if len(inplace_positions) == nfb:
        row_ids = np.ascontiguousarray(fb_indices, dtype=np.int64)
        sub_res = lib.bpe_encode_arrow_chunks(
            handle.ptr,
            nc,
            c_rows,
            c_offs,
            c_i64,
            c_aoff,
            c_data,
            c_val,
            nfb,
            row_ids.ctypes.data,
            max_length,
            int(truncate),
            1 if add_eos else 0,
            c_eos,
            0,
            fb_threads,
        )
        try:
            sub_nfb = lib.tok_result_num_fallbacks(sub_res)
            if sub_nfb == 0:
                sub_ndocs = lib.tok_result_num_docs(sub_res)
                sub_ntoks = lib.tok_result_total_tokens(sub_res)
                fb_offs = np.empty(sub_ndocs + 1, dtype=np.int64)
                fb_vals = np.empty(sub_ntoks, dtype=np.int32)
                lib.tok_result_materialize(
                    sub_res,
                    0,
                    0,
                    0,
                    fb_offs.ctypes.data,
                    fb_vals.ctypes.data if sub_ntoks else 0,
                    fb_threads,
                )
                return fb_offs, fb_vals
        finally:
            lib.tok_result_destroy(sub_res)

    if inplace_positions:
        row_ids = np.asarray(inplace_row_ids, dtype=np.int64)
        sub_res = lib.bpe_encode_arrow_chunks(
            handle.ptr,
            nc,
            c_rows,
            c_offs,
            c_i64,
            c_aoff,
            c_data,
            c_val,
            len(row_ids),
            row_ids.ctypes.data,
            max_length,
            int(truncate),
            1 if add_eos else 0,
            c_eos,
            0,
            fb_threads,
        )
        try:
            sub_nfb = lib.tok_result_num_fallbacks(sub_res)
            sub_fb_set: set[int] = set()
            if sub_nfb > 0:
                sub_fb = np.ctypeslib.as_array(lib.tok_result_fallbacks(sub_res), shape=(sub_nfb,))
                for idx in sub_fb.tolist():
                    sub_fb_set.add(idx)
                    hf_positions.append(inplace_positions[idx])
            sub_ndocs = lib.tok_result_num_docs(sub_res)
            sub_ntoks = lib.tok_result_total_tokens(sub_res)
            sub_offs = np.empty(sub_ndocs + 1, dtype=np.int64)
            sub_vals = np.empty(sub_ntoks, dtype=np.int32)
            zero_fb = np.zeros(sub_nfb + 1, dtype=np.int64)
            lib.tok_result_materialize(
                sub_res,
                sub_nfb,
                zero_fb.ctypes.data if sub_nfb else 0,
                0,
                sub_offs.ctypes.data,
                sub_vals.ctypes.data if sub_ntoks else 0,
                fb_threads,
            )
            row_cursor = 0
            for idx, pos in enumerate(inplace_positions):
                if idx in sub_fb_set:
                    continue
                results[pos] = sub_vals[sub_offs[row_cursor] : sub_offs[row_cursor + 1]]
                row_cursor += 1
        finally:
            lib.tok_result_destroy(sub_res)

    if nfc_texts:
        nfc_arr = pa.array(nfc_texts, type=pa.string())
        nbufs = nfc_arr.buffers()
        sub_res = lib.bpe_encode_arrow(
            handle.ptr,
            len(nfc_arr),
            nbufs[1].address,
            0,
            nfc_arr.offset,
            nbufs[2].address if nbufs[2] is not None else 0,
            0,
            0,
            max_length,
            int(truncate),
            1 if add_eos else 0,
            c_eos,
            0,  # Already NFC-normalized; still checks added_literals in case NFC formed one.
            fb_threads,
        )
        try:
            sub_nfb = lib.tok_result_num_fallbacks(sub_res)
            sub_fb_set = set()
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
                fb_threads,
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
        ndocs_total = len(raw_col) if total_docs is None else total_docs
        if ndocs_total >= 100 and len(hf_positions) * 10 >= ndocs_total:
            _warn_fallback_once(
                "bpe:hf_row_fallback_high",
                "Native BPE routed %d/%d rows (%.1f%%) to HuggingFace encode_batch_fast fallback.",
                len(hf_positions),
                ndocs_total,
                100.0 * len(hf_positions) / ndocs_total,
            )
        hf_texts = [texts[pos] for pos in hf_positions]
        backend = get_backend()
        for pos, ids in zip(
            hf_positions,
            _encode_hf_texts(backend, hf_texts, cap=cap, add_eos=add_eos, eos_id=eos_id, num_proc=num_proc),
            strict=True,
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
    eos_id = tokenizer.eos_token_id
    c_eos = int(eos_id) if (append_eos and eos_id is not None) else -1
    add_eos_flag = 1 if c_eos >= 0 else 0
    nthreads = max(1, num_proc)

    non_empty_chunks = [arr for arr in raw_col.chunks if len(arr) > 0]
    if not non_empty_chunks:
        empty = [pa.ListArray.from_arrays(pa.array([0], type=pa.int32()), pa.array([], type=pa.int32()))]
        return _build_token_dataset(empty, include_attention_mask, empty=True)

    packed = _pack_arrow_str_chunks(non_empty_chunks)
    nc, c_rows, c_offs, c_i64, c_aoff, c_data, c_val = packed
    id_chunks: list[pa.ListArray] = []
    res = lib.bpe_encode_arrow_chunks(
        handle.ptr,
        nc,
        c_rows,
        c_offs,
        c_i64,
        c_aoff,
        c_data,
        c_val,
        0,
        0,
        max_length,
        int(truncate),
        add_eos_flag,
        c_eos,
        1,
        nthreads,
    )
    try:
        ndocs = lib.tok_result_num_docs(res)
        if ndocs > 0:
            native_tokens = lib.tok_result_total_tokens(res)
            nfb = lib.tok_result_num_fallbacks(res)
            if nfb > 0:
                fb_indices = np.ctypeslib.as_array(lib.tok_result_fallbacks(res), shape=(nfb,)).copy()
                fb_reasons = np.ctypeslib.as_array(lib.tok_result_fallback_reasons(res), shape=(nfb,)).copy()
                fb_offs, fb_vals = _encode_fallbacks(
                    lib,
                    handle,
                    lambda: tokenizer.backend_tokenizer,
                    raw_col,
                    packed,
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
        _warn_fallback_once(
            "gigatoken:missing",
            "Gigatoken package unavailable; falling back to HuggingFace coordinated_map.",
        )
        return None
    gt_tok = gigatoken.Tokenizer(proxy._wrapped)
    if not hasattr(gt_tok, "encode_batch"):
        _warn_fallback_once(
            "gigatoken:no_encode_batch",
            "Gigatoken tokenizer lacks encode_batch; falling back to HuggingFace coordinated_map.",
        )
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
        _warn_fallback_once(
            f"bulk:col_type:{raw_col.type}",
            "Bulk text tokenization skipped for non-string column %r (%s); falling back to HuggingFace coordinated_map.",
            text_field,
            raw_col.type,
        )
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
        col_name = table.column_names[idx]
        is_large = pa.types.is_large_list(col.type)
        if not (is_large or pa.types.is_list(col.type)):
            _warn_fallback_once(
                f"pack:col_type:{col.type}",
                "Native BFD pack requires list columns (got %s for %r); falling back to TRL packing.",
                col.type,
                col_name,
            )
            return None
        val_arr = col.values
        if not pa.types.is_integer(val_arr.type):
            _warn_fallback_once(
                f"pack:val_type:{val_arr.type}",
                "Native BFD pack requires integer list elements (got %s for %r); falling back to TRL packing.",
                val_arr.type,
                col_name,
            )
            return None
        if col.null_count or val_arr.null_count:
            _warn_fallback_once(
                "pack:nulls",
                "Native BFD pack does not support null values (column %r); falling back to TRL packing.",
                col_name,
            )
            return None
        if idx == 0:
            first_offsets = col.offsets
        elif not first_offsets.equals(col.offsets):
            _warn_fallback_once(
                "pack:offset_mismatch",
                "Native BFD pack requires aligned list offsets across columns (%r differs); falling back to TRL packing.",
                col_name,
            )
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
        if nsl > _MAX_I32_LIST_ELEMS:
            return None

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


def _pack_from_tok_result(
    lib: ctypes.CDLL,
    tok_res: int,
    fb_offs: np.ndarray,
    fb_vals: np.ndarray,
    nfb: int,
    *,
    seq_length: int,
    batch_size: int,
    split_overflow: bool,
    num_proc: int,
    fingerprint: str | None = None,
) -> tuple[Dataset | None, int]:
    """Pack directly from a ``TokenizeRunResult`` + resolved fallback arrays with zero intermediate token copies."""
    nthreads = max(1, num_proc)
    fb_offs_ptr = fb_offs.ctypes.data if nfb > 0 else 0
    fb_vals_ptr = fb_vals.ctypes.data if (nfb > 0 and len(fb_vals) > 0) else 0
    pack_res = lib.pack_bfd_from_tok_result(
        tok_res,
        nfb,
        fb_offs_ptr,
        fb_vals_ptr,
        seq_length,
        batch_size,
        int(split_overflow),
        nthreads,
    )
    try:
        kept_docs = int(lib.pack_result_kept_docs(pack_res))
        nrows = int(lib.pack_result_num_rows(pack_res))
        if kept_docs == 0 or nrows == 0:
            return None, kept_docs
        ntoks = int(lib.pack_result_total_tokens(pack_res))
        nsl = int(lib.pack_result_total_seq_lengths(pack_res))
        if nsl > _MAX_I32_LIST_ELEMS:
            return None, kept_docs

        val_offs = np.empty(nrows + 1, dtype=np.int64)
        sl_offs = np.empty(nrows + 1, dtype=np.int32)
        sl_vals = np.empty(nsl, dtype=np.int32)
        out_ids = np.empty(ntoks, dtype=np.int32)
        out_ptrs = (ctypes.c_void_p * 1)(out_ids.ctypes.data if ntoks else 0)
        lib.pack_result_materialize(
            pack_res,
            val_offs.ctypes.data,
            sl_offs.ctypes.data,
            sl_vals.ctypes.data if nsl else 0,
            out_ptrs,
            nthreads,
        )
    finally:
        lib.pack_result_destroy(pack_res)

    id_col = pa.chunked_array(_list_chunks_from_buffers(val_offs, out_ids, pa.int32()), type=pa.list_(pa.int32()))
    sl_col = pa.ListArray.from_arrays(pa.array(sl_offs, type=pa.int32()), pa.array(sl_vals, type=pa.int32()))
    table = pa.Table.from_arrays([id_col, sl_col], names=["input_ids", "seq_lengths"])
    info = DatasetInfo(features=Features.from_arrow_schema(table.schema))
    fp = fingerprint or uuid.uuid4().hex[:16]
    return Dataset(InMemoryTable(table), info=info, fingerprint=fp), kept_docs


def fused_parquet_tokenize_and_pack(
    path: str,
    tokenizer: Any,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    packing_strategy: str,
    batch_size: int,
    num_proc: int,
) -> tuple[Dataset | None, int, int] | None:
    """Single-pass ``Parquet(text-only) -> BPE slabs -> 2-pass BFD pack`` with deterministic fixed batches.

    Returns ``(packed_dataset, total_input_rows, kept_docs)`` or ``None`` if unsupported (caller falls back).
    """
    if max_length < 1 or batch_size < 1 or packing_strategy not in ("bfd", "bfd_split"):
        return None
    if type(tokenizer) is GigatokenTokenizerProxy:
        return None
    resolved = _get_native_bpe_handle(tokenizer, num_proc)
    if resolved is None:
        return None
    lib, handle = resolved
    eos_id = tokenizer.eos_token_id
    c_eos = int(eos_id) if (append_eos and eos_id is not None) else -1
    add_eos_flag = 1 if c_eos >= 0 else 0
    nthreads = max(1, num_proc)

    try:
        with pa.memory_map(path, "r") as mm:
            pf = pq.ParquetFile(mm)
            md = pf.metadata
            if md.num_rows == 0 or md.num_row_groups == 0:
                return None
            schema = pf.schema_arrow
            pq_schema = pf.schema
            if md.num_columns != len(schema) or text_field not in schema.names:
                return None
            if set(schema.names) & {"images", "image", "pixel_values"}:
                return None
            ci = schema.get_field_index(text_field)
            field_type = schema.field(ci).type
            if not (pa.types.is_string(field_type) or pa.types.is_large_string(field_type)):
                return None
            pq_col = pq_schema.column(ci)
            if pq_col.max_repetition_level != 0 or pq_col.max_definition_level not in (0, 1):
                return None
            max_def = int(pq_col.max_definition_level)

            nrg = md.num_row_groups
            rg_cstarts = (ctypes.c_int64 * nrg)()
            rg_cends = (ctypes.c_int64 * nrg)()
            rg_nvals = (ctypes.c_int64 * nrg)()
            rg_comps = (ctypes.c_int32 * nrg)()
            for rg_idx in range(nrg):
                cc = md.row_group(rg_idx).column(ci)
                if cc.compression not in _PARQUET_COMPRESSIONS:
                    return None
                cstart = cc.dictionary_page_offset if cc.has_dictionary_page else cc.data_page_offset
                rg_cstarts[rg_idx] = cstart
                rg_cends[rg_idx] = cstart + cc.total_compressed_size
                rg_nvals[rg_idx] = cc.num_values
                rg_comps[rg_idx] = _PARQUET_COMPRESSIONS[cc.compression]

            buf = mm.read_buffer()
            tok_res = lib.parquet_fused_encode_text_column(
                handle.ptr,
                buf.address,
                len(buf),
                nrg,
                rg_cstarts,
                rg_cends,
                rg_nvals,
                rg_comps,
                max_def,
                max_length,
                0,  # truncate=False for packed raw-text bakes (BFD handles overflow/splitting).
                add_eos_flag,
                c_eos,
                1,  # check_nfc=True
                nthreads,
            )
            if not tok_res:
                return None
            try:
                nfb = int(lib.tok_result_num_fallbacks(tok_res))
                if nfb > 0:
                    fb_reasons = np.ctypeslib.as_array(lib.tok_result_fallback_reasons(tok_res), shape=(nfb,)).copy()
                    fb_str_offs = np.ctypeslib.as_array(lib.tok_result_fb_str_offs(tok_res), shape=(nfb + 1,)).copy()
                    fb_str_len = int(lib.tok_result_fb_str_len(tok_res))
                    if fb_str_len > 0:
                        fb_str_bytes = np.ctypeslib.as_array(
                            lib.tok_result_fb_str_bytes(tok_res), shape=(fb_str_len,)
                        ).copy()
                    else:
                        fb_str_bytes = np.empty(0, dtype=np.uint8)
                    fb_arr = pa.LargeStringArray.from_buffers(
                        nfb, pa.py_buffer(fb_str_offs), pa.py_buffer(fb_str_bytes)
                    )
                    fb_offs, fb_vals = _encode_fallbacks(
                        lib,
                        handle,
                        lambda: tokenizer.backend_tokenizer,
                        pa.chunked_array([fb_arr]),
                        _pack_arrow_str_chunks([fb_arr]),
                        np.arange(nfb, dtype=np.int64),
                        fb_reasons,
                        max_length=max_length,
                        truncate=False,
                        append_eos=append_eos,
                        eos_id=eos_id,
                        num_proc=nthreads,
                        total_docs=int(md.num_rows),
                    )
                else:
                    fb_offs = np.empty(0, dtype=np.int64)
                    fb_vals = np.empty(0, dtype=np.int32)

                stat = os.stat(path)
                tok_id_tag = (
                    f"{getattr(tokenizer, 'name_or_path', '')}:{eos_id}:"
                    f"{lib.bpe_model_total_vocab_size(handle.ptr)}:{handle.spec}"
                )
                fp = hashlib.sha256(
                    f"{os.path.abspath(path)}:{stat.st_size}:{stat.st_mtime_ns}:{text_field}:"
                    f"{max_length}:{append_eos}:{packing_strategy}:{batch_size}:{tok_id_tag}".encode()
                ).hexdigest()[:16]
                packed_ds, kept_docs = _pack_from_tok_result(
                    lib,
                    tok_res,
                    fb_offs,
                    fb_vals,
                    nfb,
                    seq_length=max_length,
                    batch_size=batch_size,
                    split_overflow=(packing_strategy == "bfd_split"),
                    num_proc=nthreads,
                    fingerprint=fp,
                )
                return packed_ds, int(md.num_rows), kept_docs
            finally:
                lib.tok_result_destroy(tok_res)
    except (OSError, pa.ArrowInvalid, ValueError) as exc:
        _warn_fallback_once(
            f"fused_parquet:error:{type(exc).__name__}",
            "Fused Parquet tokenize+pack failed for %s (%s: %s); falling back to standard load+bake.",
            path,
            type(exc).__name__,
            exc,
        )
        return None


def fused_arrow_tokenize_and_pack(
    dataset: Dataset,
    tokenizer: Any,
    *,
    text_field: str,
    max_length: int,
    append_eos: bool,
    packing_strategy: str,
    batch_size: int,
    num_proc: int,
) -> tuple[Dataset | None, int, int] | None:
    """Fused ``Arrow(text) -> BPE slabs -> 2-pass BFD pack`` skipping intermediate unpacked Arrow buffers."""
    if max_length < 1 or batch_size < 1 or packing_strategy not in ("bfd", "bfd_split"):
        return None
    if len(dataset) == 0 or text_field not in dataset.column_names or type(tokenizer) is GigatokenTokenizerProxy:
        return None
    raw_col = dataset.data.column(text_field)
    if not (pa.types.is_string(raw_col.type) or pa.types.is_large_string(raw_col.type)):
        return None
    resolved = _get_native_bpe_handle(tokenizer, num_proc)
    if resolved is None:
        return None
    lib, handle = resolved
    if dataset._indices is not None:
        raw_col = pc.take(raw_col, dataset._indices.column(0))
    non_empty_chunks = [arr for arr in raw_col.chunks if len(arr) > 0]
    if not non_empty_chunks:
        return None, len(dataset), 0

    eos_id = tokenizer.eos_token_id
    c_eos = int(eos_id) if (append_eos and eos_id is not None) else -1
    add_eos_flag = 1 if c_eos >= 0 else 0
    nthreads = max(1, num_proc)

    packed_chunks = _pack_arrow_str_chunks(non_empty_chunks)
    nc, c_rows, c_offs, c_i64, c_aoff, c_data, c_val = packed_chunks
    tok_res = lib.bpe_encode_arrow_chunks(
        handle.ptr,
        nc,
        c_rows,
        c_offs,
        c_i64,
        c_aoff,
        c_data,
        c_val,
        0,
        0,
        max_length,
        0,
        add_eos_flag,
        c_eos,
        1,
        nthreads,
    )
    try:
        nfb = int(lib.tok_result_num_fallbacks(tok_res))
        if nfb > 0:
            fb_indices = np.ctypeslib.as_array(lib.tok_result_fallbacks(tok_res), shape=(nfb,)).copy()
            fb_reasons = np.ctypeslib.as_array(lib.tok_result_fallback_reasons(tok_res), shape=(nfb,)).copy()
            fb_offs, fb_vals = _encode_fallbacks(
                lib,
                handle,
                lambda: tokenizer.backend_tokenizer,
                raw_col,
                packed_chunks,
                fb_indices,
                fb_reasons,
                max_length=max_length,
                truncate=False,
                append_eos=append_eos,
                eos_id=eos_id,
                num_proc=nthreads,
            )
        else:
            fb_offs = np.empty(0, dtype=np.int64)
            fb_vals = np.empty(0, dtype=np.int32)

        tok_id_tag = (
            f"{getattr(tokenizer, 'name_or_path', '')}:{eos_id}:"
            f"{lib.bpe_model_total_vocab_size(handle.ptr)}:{handle.spec}"
        )
        fp = hashlib.sha256(
            f"{dataset._fingerprint}:{text_field}:{max_length}:{append_eos}:{packing_strategy}:{batch_size}:{tok_id_tag}".encode()
        ).hexdigest()[:16]
        packed_ds, kept_docs = _pack_from_tok_result(
            lib,
            tok_res,
            fb_offs,
            fb_vals,
            nfb,
            seq_length=max_length,
            batch_size=batch_size,
            split_overflow=(packing_strategy == "bfd_split"),
            num_proc=nthreads,
            fingerprint=fp,
        )
        return packed_ds, len(dataset), kept_docs
    finally:
        lib.tok_result_destroy(tok_res)


_PARQUET_COMPRESSIONS = {"UNCOMPRESSED": 0, "SNAPPY": 1}


def read_parquet_table_fast(path: str, *, num_proc: int) -> pa.Table | None:
    """Decode a local Snappy/uncompressed flat-string Parquet file in parallel across ``num_proc`` C11 threads.

    Returns ``None`` on any unsupported column type, compression, encoding, or empty file so the caller can fall back
    to ``pyarrow.parquet.read_table``.
    """
    lib = get_native_bpe_lib()
    if lib is None:
        return None
    nthreads = max(1, num_proc)
    try:
        with pa.memory_map(path, "r") as mm:
            pf = pq.ParquetFile(mm)
            md = pf.metadata
            if md.num_rows == 0 or md.num_row_groups == 0:
                _warn_fallback_once(
                    "parquet:empty",
                    "Native Parquet reader skipped empty file %s (rows=%d, row_groups=%d); "
                    "falling back to pyarrow.parquet.read_table.",
                    path,
                    md.num_rows,
                    md.num_row_groups,
                )
                return None
            schema = pf.schema_arrow
            pq_schema = pf.schema
            ncols = len(schema)
            if ncols == 0:
                _warn_fallback_once(
                    "parquet:empty_schema",
                    "Native Parquet reader skipped 0-column file %s; falling back to pyarrow.parquet.read_table.",
                    path,
                )
                return None
            if md.num_columns != ncols:
                _warn_fallback_once(
                    "parquet:nested_schema",
                    "Native Parquet reader requires flat columns (got %d fields vs %d leaf columns in %s); "
                    "falling back to pyarrow.parquet.read_table.",
                    ncols,
                    md.num_columns,
                    path,
                )
                return None

            col_specs: list[tuple[pa.DataType, bool, int]] = []
            for ci in range(ncols):
                field = schema.field(ci)
                field_type = field.type
                is_large = pa.types.is_large_string(field_type)
                if not (is_large or pa.types.is_string(field_type)):
                    _warn_fallback_once(
                        f"parquet:col_type:{field_type}",
                        "Native Parquet reader requires string/large_string columns (got %s for %r); "
                        "falling back to pyarrow.parquet.read_table.",
                        field_type,
                        field.name,
                    )
                    return None
                pq_col = pq_schema.column(ci)
                if pq_col.max_repetition_level != 0 or pq_col.max_definition_level not in (0, 1):
                    _warn_fallback_once(
                        "parquet:nested",
                        "Native Parquet reader does not support nested/repeated column %r; "
                        "falling back to pyarrow.parquet.read_table.",
                        field.name,
                    )
                    return None
                col_specs.append((field_type, is_large, int(pq_col.max_definition_level)))

            for rg_idx in range(md.num_row_groups):
                rg = md.row_group(rg_idx)
                for ci in range(ncols):
                    comp = rg.column(ci).compression
                    if comp not in _PARQUET_COMPRESSIONS:
                        _warn_fallback_once(
                            f"parquet:compression:{comp}",
                            "Native Parquet reader does not support compression %s; "
                            "falling back to pyarrow.parquet.read_table.",
                            comp,
                        )
                        return None

            buf = mm.read_buffer()
            buf_ptr, fsize = buf.address, len(buf)
            col_chunks: list[list[pa.Array]] = [[] for _ in range(ncols)]
            for rg_idx in range(md.num_row_groups):
                rg = md.row_group(rg_idx)
                for ci, (_ftype, is_large, max_def) in enumerate(col_specs):
                    cc = rg.column(ci)
                    cstart = cc.dictionary_page_offset if cc.has_dictionary_page else cc.data_page_offset
                    cend = cstart + cc.total_compressed_size
                    comp_id = _PARQUET_COMPRESSIONS[cc.compression]
                    arr_cls = pa.LargeStringArray if is_large else pa.StringArray

                    # Zero-double-buffer streaming path for PLAIN-dominated string chunks.
                    plan = lib.parquet_plan_stream_string_chunk(
                        buf_ptr, fsize, cstart, cend, cc.num_values, max_def, comp_id, nthreads
                    )
                    if plan:
                        try:
                            nparts = lib.pq_stream_num_parts(plan)
                            offs_list: list[np.ndarray] = []
                            data_list: list[np.ndarray] = []
                            rows_list: list[int] = []
                            c_offs = (ctypes.c_void_p * nparts)()
                            c_data = (ctypes.c_void_p * nparts)()
                            overflow = False
                            for p in range(nparts):
                                nrows_p = int(lib.pq_stream_part_rows(plan, p))
                                maxb_p = int(lib.pq_stream_part_max_bytes(plan, p))
                                if not is_large and maxb_p > _MAX_I32_LIST_ELEMS:
                                    overflow = True
                                    break
                                o_arr = np.empty(nrows_p + 1, dtype=np.int64 if is_large else np.int32)
                                d_arr = np.empty(maxb_p, dtype=np.uint8)
                                offs_list.append(o_arr)
                                data_list.append(d_arr)
                                rows_list.append(nrows_p)
                                c_offs[p] = o_arr.ctypes.data
                                c_data[p] = d_arr.ctypes.data if maxb_p else 0
                            if not overflow:
                                actual_bytes = (ctypes.c_int64 * nparts)()
                                null_counts = (ctypes.c_int64 * nparts)()
                                ok = lib.parquet_stream_string_chunk(
                                    plan, c_offs, 1 if is_large else 0, c_data, actual_bytes, null_counts
                                )
                                if ok:
                                    for p in range(nparts):
                                        nn_p = int(null_counts[p])
                                        valid_p = None
                                        if nn_p > 0:
                                            valid_p = np.empty((rows_list[p] + 7) // 8, dtype=np.uint8)
                                            lib.pq_stream_pack_validity(plan, p, valid_p.ctypes.data)
                                        nb_p = int(actual_bytes[p])
                                        col_chunks[ci].append(
                                            arr_cls.from_buffers(
                                                rows_list[p],
                                                pa.py_buffer(offs_list[p]),
                                                pa.py_buffer(data_list[p][:nb_p]),
                                                pa.py_buffer(valid_p) if valid_p is not None else None,
                                                nn_p,
                                            )
                                        )
                                    continue
                        finally:
                            lib.pq_stream_destroy(plan)

                    handle = lib.parquet_decode_string_chunk(
                        buf_ptr, fsize, cstart, cend, cc.num_values, max_def, comp_id, nthreads
                    )
                    if not handle:
                        _warn_fallback_once(
                            f"parquet:decode:{path}",
                            "Native Parquet decode failed for %s; falling back to pyarrow.parquet.read_table.",
                            path,
                        )
                        return None
                    try:
                        nv = lib.pq_col_num_values(handle)
                        nb = lib.pq_col_total_bytes(handle)
                        nn = lib.pq_col_null_count(handle)
                        if not is_large and nb > _MAX_I32_LIST_ELEMS:
                            _warn_fallback_once(
                                "parquet:int32_overflow",
                                "Native Parquet chunk exceeds int32 string offsets (%d bytes); "
                                "falling back to pyarrow.parquet.read_table.",
                                nb,
                            )
                            return None
                        offs = np.empty(nv + 1, dtype=np.int64 if is_large else np.int32)
                        data = np.empty(nb, dtype=np.uint8)
                        valid = np.empty((nv + 7) // 8, dtype=np.uint8) if nn > 0 else None
                        lib.pq_col_materialize(
                            handle,
                            offs.ctypes.data,
                            1 if is_large else 0,
                            data.ctypes.data if nb else 0,
                            valid.ctypes.data if valid is not None else 0,
                            nthreads,
                        )
                    finally:
                        lib.pq_col_destroy(handle)
                    col_chunks[ci].append(
                        arr_cls.from_buffers(
                            nv,
                            pa.py_buffer(offs),
                            pa.py_buffer(data),
                            pa.py_buffer(valid) if valid is not None else None,
                            nn,
                        )
                    )
            arrays = [
                chunks[0] if len(chunks) == 1 else pa.chunked_array(chunks, type=col_specs[ci][0])
                for ci, chunks in enumerate(col_chunks)
            ]
            return pa.Table.from_arrays(arrays, schema=schema)
    except (OSError, pa.ArrowInvalid, ValueError) as exc:
        _warn_fallback_once(
            f"parquet:error:{type(exc).__name__}",
            "Native Parquet reader failed for %s (%s: %s); falling back to pyarrow.parquet.read_table.",
            path,
            type(exc).__name__,
            exc,
        )
        return None
