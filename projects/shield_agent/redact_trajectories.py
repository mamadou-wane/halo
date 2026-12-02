#!/usr/bin/env python
"""Secret scanner and redactor for Halo Competition agent trajectory logs (``trajectories`` manifest field)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Regex detectors for provider API keys, bearer headers, AWS credentials, and env assignments.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("whitecircle_key", re.compile(r"\bwc-[A-Za-z0-9_-]{16,}\b")),
    ("openrouter_key", re.compile(r"\bsk-or-v1-[A-Za-z0-9]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("firecrawl_key", re.compile(r"\bfc-[A-Za-z0-9]{16,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("modal_secret", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{16,}\b")),
    (
        "bearer_header",
        re.compile(r"(Authorization\s*[:=]\s*Bearer\s+)(?!\[REDACTED\])([A-Za-z0-9._~+/=-]{12,})", re.IGNORECASE),
    ),
    (
        "env_secret_assignment",
        re.compile(
            r"\b((?:HF_TOKEN|WHITECIRCLE_API_KEY|BASETEN_API_KEY|OPENROUTER_API_KEY|OPENAI_API_KEY|"
            r"FIRECRAWL_API_KEY|MISTRAL_API_KEY|NEBIUS_API_KEY|MODAL_TOKEN_ID|MODAL_TOKEN_SECRET|"
            r"WANDB_API_KEY|AWS_SECRET_ACCESS_KEY)=)(?!\[REDACTED\])([^\s\"',}]+)"
        ),
    ),
)

_MAX_COMMITTED_ARCHIVE_BYTES = 10 * 1024 * 1024


def scan_for_secrets(text: str) -> list[str]:
    """Return pattern labels matching any unredacted secret in ``text``."""
    hits: list[str] = []
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def redact_text(text: str) -> str:
    """Replace every detected secret token in ``text`` with ``[REDACTED]``."""
    cleaned = text
    for label, pattern in _SECRET_PATTERNS:
        if label in ("bearer_header", "env_secret_assignment"):
            cleaned = pattern.sub(r"\1[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def sanitize_trajectory_files(
    sources: Sequence[str | Path],
    output_dir: str | Path,
    *,
    archive_path: str | Path | None = None,
) -> dict[str, Any]:
    """Redact all source trajectory files into ``output_dir``, post-scan, and optionally build a ``.tar.gz``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files_written = 0
    redactions_applied = 0
    written_paths: list[Path] = []

    for src_item in sources:
        src = Path(src_item)
        raw = src.read_text(encoding="utf-8", errors="replace")
        before_hits = scan_for_secrets(raw)
        cleaned = redact_text(raw)
        after_hits = scan_for_secrets(cleaned)
        if after_hits:
            raise RuntimeError(f"Unredacted secret patterns {after_hits} remained in {src.name}")
        redactions_applied += len(before_hits)
        dest = out / src.name
        dest.write_text(cleaned, encoding="utf-8")
        written_paths.append(dest)
        files_written += 1

    archive_bytes = 0
    if archive_path is not None:
        arch = Path(archive_path)
        arch.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(arch, "w:gz") as tar:
            for path in written_paths:
                tar.add(path, arcname=path.name)
        archive_bytes = arch.stat().st_size

    return {
        "files_written": files_written,
        "redactions_applied": redactions_applied,
        "remaining_secrets": 0,
        "archive_bytes": archive_bytes,
        "within_10mb_commit_limit": archive_bytes < _MAX_COMMITTED_ARCHIVE_BYTES if archive_bytes else True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="Trajectory log files to sanitize.")
    parser.add_argument("--output_dir", required=True, help="Directory for sanitized trajectory copies.")
    parser.add_argument("--archive", default=None, help="Optional output .tar.gz path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = sanitize_trajectory_files(args.inputs, args.output_dir, archive_path=args.archive)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
