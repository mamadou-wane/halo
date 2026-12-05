#!/usr/bin/env python
"""Strict validator for Halo Competition ``competition/submission.yaml`` manifests and multi-branch portfolios.

Solves ``competition/submission.yaml`` line 13 ("Nothing checks this file before then"): enforces the exact
ground-truth top-level and nested schema keys, legal track and partner_tracks slugs, cross-branch partner
slug non-collision, GPU hardware enums, required opt-*/ft-* fields, and secret-free eval commands.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from projects.shield_agent.redact_trajectories import scan_for_secrets

VALID_TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "track",
        "partner_tracks",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "trajectories",
        "builds_on",
        "writeup",
        "artifacts",
        "agents",
        "notes",
        "limitations",
        "extra",
    }
)

VALID_SECTION_KEYS: dict[str, frozenset[str]] = {
    "run": frozenset({"command", "config", "gpus", "hardware", "minutes"}),
    "result": frozenset({"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}),
    "optimization": frozenset({"category", "dataset", "subset", "dataset_reason", "post"}),
    "finetune": frozenset(
        {
            "checkpoint",
            "recipe",
            "command",
            "dataset",
            "dataset_code",
            "generated_with",
            "eval_command",
            "eval_data",
            "post",
        }
    ),
    "partner": frozenset({"used", "url", "video"}),
}

VALID_MODELS = ("gpt-oss", "gemma", "mistral", "inkling", "nemotron", "hf", "meta")
VALID_TRACKS = frozenset({*(f"opt-{m}" for m in VALID_MODELS), *(f"ft-{m}" for m in VALID_MODELS)})
VALID_PARTNER_SLUGS = frozenset({"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"})
VALID_HARDWARE = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
VALID_OPT_CATEGORIES = frozenset(
    {"data-processing", "tokenization", "sft-step-time", "async-rl", "weight-sync", "other"}
)
CPU_ONLY_OPT_CATEGORIES = frozenset({"data-processing", "tokenization"})

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_API_ENV_IN_CMD_RE = re.compile(
    r"\b(?:WHITECIRCLE_API_KEY|OPENROUTER_API_KEY|OPENAI_API_KEY|BASETEN_API_KEY|MISTRAL_API_KEY|"
    r"NEBIUS_API_KEY|FIRECRAWL_API_KEY|HF_TOKEN|WANDB_API_KEY)\s*="
)


def _is_non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_number(val: Any) -> bool:
    if not isinstance(val, int | float) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


_PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z0-9_]*>")


def _find_placeholders(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if isinstance(obj, str):
        for m in _PLACEHOLDER_RE.finditer(obj):
            hits.append((prefix or "<root>", m.group(0)))
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            hits.extend(_find_placeholders(v, sub))
    elif isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        for i, v in enumerate(obj):
            hits.extend(_find_placeholders(v, f"{prefix}[{i}]"))
    return hits


def validate_manifest_dict(data: Mapping[str, Any], *, require_final_ready: bool = False) -> list[str]:
    """Validate one parsed ``competition/submission.yaml`` dict and return human-readable error strings."""
    errors: list[str] = []
    if not isinstance(data, Mapping):
        return ["manifest root must be a YAML mapping"]

    # 1. Exact key contract (extra keys outside `extra` break judge parsing).
    unknown_top = sorted(set(data.keys()) - VALID_TOP_LEVEL_KEYS)
    for key in unknown_top:
        errors.append(f"unknown top-level key {key!r} (only keys in template or inside `extra` are allowed)")
    missing_top = sorted(VALID_TOP_LEVEL_KEYS - set(data.keys()))
    for key in missing_top:
        errors.append(f"missing required top-level key {key!r}")

    if data.get("schema") != 1:
        errors.append(f"schema must be integer 1, got {data.get('schema')!r}")

    track = data.get("track")
    if track not in VALID_TRACKS:
        errors.append(f"track must be one of {sorted(VALID_TRACKS)}, got {track!r}")

    partner_tracks = data.get("partner_tracks")
    if not isinstance(partner_tracks, list):
        errors.append("partner_tracks must be a list")
        partner_tracks = []
    else:
        bad_slugs = [s for s in partner_tracks if s not in VALID_PARTNER_SLUGS]
        if bad_slugs:
            errors.append(f"partner_tracks contains illegal slug(s) {bad_slugs}; legal: {sorted(VALID_PARTNER_SLUGS)}")
        if len(set(partner_tracks)) != len(partner_tracks):
            errors.append(f"partner_tracks contains duplicate entries: {partner_tracks}")

    base_commit = data.get("base_commit")
    if not isinstance(base_commit, str) or not _SHA40_RE.match(base_commit):
        errors.append(f"base_commit must be a 40-char lowercase hex SHA, got {base_commit!r}")

    if not _is_non_empty_str(data.get("title")):
        errors.append("title must be non-empty")
    if not _is_non_empty_str(data.get("description")):
        errors.append("description must be non-empty")

    # 2. Nested section key validation.
    for section, allowed in VALID_SECTION_KEYS.items():
        val = data.get(section)
        if not isinstance(val, Mapping):
            errors.append(f"{section} must be a YAML mapping")
            continue
        for unknown in sorted(set(val.keys()) - allowed):
            errors.append(f"unknown key {section}.{unknown!r}")

    # 3. `run` section checks.
    run = data.get("run") if isinstance(data.get("run"), Mapping) else {}
    opt_section = data.get("optimization") if isinstance(data.get("optimization"), Mapping) else {}
    is_cpu_only_opt = (
        isinstance(track, str) and track.startswith("opt-") and opt_section.get("category") in CPU_ONLY_OPT_CATEGORIES
    )
    if not _is_non_empty_str(run.get("command")):
        errors.append("run.command must be non-empty")
    gpus = run.get("gpus")
    if is_cpu_only_opt:
        if not (isinstance(gpus, int) and not isinstance(gpus, bool) and gpus == 1):
            errors.append(f"run.gpus must be 1 for CPU-only opt rows, got {gpus!r}")
    elif not (isinstance(gpus, int) and not isinstance(gpus, bool) and 1 <= gpus <= 8):
        errors.append(f"run.gpus must be an integer 1..8, got {gpus!r}")
    hw = run.get("hardware")
    if is_cpu_only_opt and hw == "":
        pass
    elif hw not in VALID_HARDWARE:
        errors.append(f"run.hardware must be one of {sorted(VALID_HARDWARE)}, got {hw!r}")
    if not _is_number(run.get("minutes")) or float(run["minutes"]) <= 0:
        errors.append(f"run.minutes must be a positive number, got {run.get('minutes')!r}")

    is_final = bool(require_final_ready or data.get("final_review") is True)

    # 4. `result` section checks.
    res = data.get("result") if isinstance(data.get("result"), Mapping) else {}
    for field in ("metric", "unit"):
        if not _is_non_empty_str(res.get(field)):
            errors.append(f"result.{field} must be non-empty")
    if not _is_number(res.get("baseline")):
        errors.append(f"result.baseline must be an unquoted number, got {res.get('baseline')!r}")
    val = res.get("value")
    if is_final:
        if not _is_number(val):
            errors.append(f"result.value must be an unquoted number, got {val!r}")
    elif val is not None and not _is_number(val):
        errors.append(f"result.value must be null (draft) or an unquoted number, got {val!r}")
    repeats = res.get("repeats")
    if not (isinstance(repeats, int) and not isinstance(repeats, bool) and repeats >= 3):
        errors.append(f"result.repeats must be an integer >= 3, got {repeats!r}")
    points = res.get("points")
    if not isinstance(points, list):
        errors.append(f"result.points must be a list, got {type(points).__name__}")
    else:
        for idx, pt in enumerate(points):
            if not isinstance(pt, Mapping):
                errors.append(f"result.points[{idx}] must be a YAML mapping")
                continue
            if not _is_non_empty_str(pt.get("label")):
                errors.append(f"result.points[{idx}].label must be non-empty")
            if not _is_number(pt.get("baseline")):
                errors.append(f"result.points[{idx}].baseline must be an unquoted number, got {pt.get('baseline')!r}")
            pt_val = pt.get("value")
            if is_final:
                if not _is_number(pt_val):
                    errors.append(f"result.points[{idx}].value must be an unquoted number, got {pt_val!r}")
            elif pt_val is not None and not _is_number(pt_val):
                errors.append(f"result.points[{idx}].value must be null (draft) or an unquoted number, got {pt_val!r}")

    # 5. Track-specific rules (`opt-*` vs `ft-*`).
    if isinstance(track, str) and track.startswith("opt-"):
        opt = data.get("optimization") if isinstance(data.get("optimization"), Mapping) else {}
        if opt.get("category") not in VALID_OPT_CATEGORIES:
            errors.append(
                f"optimization.category must be one of {sorted(VALID_OPT_CATEGORIES)}, got {opt.get('category')!r}"
            )
        if not _is_non_empty_str(opt.get("dataset")):
            errors.append("optimization.dataset must be non-empty")
    elif isinstance(track, str) and track.startswith("ft-"):
        ft = data.get("finetune") if isinstance(data.get("finetune"), Mapping) else {}
        required_ft = (
            ("checkpoint", "recipe", "command", "dataset", "eval_command", "eval_data")
            if is_final
            else ("recipe", "command", "dataset", "eval_command", "eval_data")
        )
        for field in required_ft:
            if not _is_non_empty_str(ft.get(field)):
                errors.append(f"finetune.{field} must be non-empty for post-training track {track}")
        if is_final and _is_non_empty_str(ft.get("checkpoint")):
            ckpt = str(ft["checkpoint"]).strip()
            if "<" in ckpt or ">" in ckpt or not _HF_REPO_ID_RE.match(ckpt):
                errors.append(
                    f"finetune.checkpoint must be a published HuggingFace owner/name repo ID (no placeholders), got {ckpt!r}"
                )
        if is_final and (
            not _is_non_empty_str(ft.get("post")) or not str(ft.get("post")).startswith("https://x.com/")
        ):
            errors.append("finetune.post must be an https://x.com/... post URL for final submission")
        eval_cmd = str(ft.get("eval_command") or "")
        if _API_ENV_IN_CMD_RE.search(eval_cmd) or scan_for_secrets(eval_cmd):
            errors.append("finetune.eval_command must not contain API keys or secret tokens (judge reruns offline)")

    # 6. Partner disclosures & final review gates.
    partner = data.get("partner") if isinstance(data.get("partner"), Mapping) else {}
    if partner_tracks and not _is_non_empty_str(partner.get("used")):
        errors.append("partner.used must describe each platform listed in partner_tracks")

    if is_final and not _is_non_empty_str(data.get("writeup")):
        errors.append("writeup URL is required when final_review is true")

    # 7. `extra` values must all be strings (`submission.yaml:164`).
    extra = data.get("extra")
    if not isinstance(extra, Mapping):
        errors.append("extra must be a YAML mapping")
    else:
        for k, v in extra.items():
            if not isinstance(v, str):
                errors.append(f"extra.{k} must be a quoted string, got {type(v).__name__}")

    if is_final:
        for path, token in _find_placeholders(data):
            errors.append(f"{path} contains unresolved placeholder {token!r} in final submission")

    # 8. Scan entire serialized manifest for accidental leaked secrets.
    serialized = yaml.safe_dump(dict(data), sort_keys=True)
    if secret_hits := scan_for_secrets(serialized):
        errors.append(f"manifest contains unredacted secret patterns: {secret_hits}")

    return errors


def validate_portfolio_manifests(
    manifests_by_branch: Mapping[str, Mapping[str, Any]],
    *,
    require_final_ready: bool = False,
    strict_partner_uniqueness: bool = False,
) -> list[str]:
    """Validate every branch manifest plus cross-branch track uniqueness (and optional partner uniqueness)."""
    errors: list[str] = []
    seen_tracks: dict[str, str] = {}
    seen_partners: dict[str, str] = {}

    for branch, manifest in manifests_by_branch.items():
        for err in validate_manifest_dict(manifest, require_final_ready=require_final_ready):
            errors.append(f"[{branch}] {err}")
        track = manifest.get("track")
        if isinstance(track, str) and track in VALID_TRACKS:
            if track in seen_tracks:
                errors.append(f"track collision: {track!r} claimed by both {seen_tracks[track]!r} and {branch!r}")
            else:
                seen_tracks[track] = branch
        if strict_partner_uniqueness:
            for slug in manifest.get("partner_tracks") or []:
                if slug in VALID_PARTNER_SLUGS:
                    if slug in seen_partners:
                        errors.append(
                            f"partner_tracks collision: {slug!r} claimed by both {seen_partners[slug]!r} and {branch!r}"
                        )
                    else:
                        seen_partners[slug] = branch
    return errors


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", help="One or more competition/submission.yaml files to validate.")
    parser.add_argument("--final", action="store_true", help="Enforce final_review submission requirements.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    loaded: dict[str, Mapping[str, Any]] = {}
    for item in args.manifests:
        path = Path(item)
        loaded[str(path)] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    errors = validate_portfolio_manifests(loaded, require_final_ready=args.final)
    sys.stdout.write(json.dumps({"ok": not errors, "errors": errors}, indent=2) + "\n")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
