#!/usr/bin/env python
"""Keyless GSM8K general-capability retention evaluator for ShieldAgent-Ministral-3-8B.

Measures base vs. post-trained accuracy on a fixed slice of ``openai/gsm8k`` (MIT license, Copyright (c) 2021
OpenAI — see ``projects/shield_agent/data/GSM8K_LICENSE.txt``; loaded from the vendored 100-item JSONL slice for
fully offline runs, or from pinned Hub revision ``740312add88f...``) using the same local vLLM endpoint. Reports
strict ``####`` headline accuracy alongside flexible extraction, tracks ``finish_reason == "length"`` truncations,
and bounds retention via paired bootstrap 95% CI and exact McNemar.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import datasets
import requests

GSM8K_HUB_REVISION = "740312add88f781978c0658806c59bc2815b9866"
DEFAULT_VENDORED_GSM8K_SLICE = Path(__file__).resolve().parent / "data" / "gsm8k_slice_100.jsonl"

GSM8K_SYSTEM_PROMPT = (
    "Solve the grade-school math word problem step by step. "
    "End your final line with `#### <number>` containing only the final numeric answer."
)

# Restrict intra-number separators to horizontal space-grouped thousands ([ \t](?=\d{3}\b)) so newlines
# following `#### 18` never merge into the next line, and allow optional bold/italic markdown (`#### **18**`).
_NUM_BODY = r"-?\d(?:[\d,]|\{,\}|[ \t](?=\d{3}\b))*(?:\.\d+)?"
_HASH_NUM_RE = re.compile(rf"####[ \t]*(?:\*+)?[ \t]*\$?[ \t]*({_NUM_BODY})")
_BOXED_NUM_RE = re.compile(rf"\\boxed\{{[ \t]*(?:\*+)?[ \t]*\$?[ \t]*({_NUM_BODY})[ \t]*(?:\*+)?[ \t]*\}}")
_ANY_NUM_RE = re.compile(r"-?\d(?:[\d,]|\{,\})*(?:\.\d+)?")

CompletionFn = Callable[[list[dict[str, str]], int], str | Mapping[str, Any]]


def _normalize_number(raw: str) -> str | None:
    cleaned = raw.replace("{,}", "").replace(",", "").replace(" ", "").replace("\t", "").strip()
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    if val.is_integer():
        return str(int(val))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def extract_gsm8k_gold(answer_text: str) -> str | None:
    """Extract normalized final numeric gold answer from a GSM8K solution string."""
    if match := _HASH_NUM_RE.search(answer_text):
        return _normalize_number(match.group(1))
    matches = _ANY_NUM_RE.findall(answer_text)
    return _normalize_number(matches[-1]) if matches else None


def extract_strict_number(response_text: str) -> str | None:
    """Extract normalized numeric answer strictly from an explicit ``#### <number>`` marker."""
    text = response_text or ""
    hash_matches = _HASH_NUM_RE.findall(text)
    if hash_matches:
        return _normalize_number(hash_matches[-1])
    return None


def extract_final_number(response_text: str) -> str | None:
    """Flexible numeric extractor (``####``, then ``\\boxed{}``, then last numeric token in reply)."""
    strict = extract_strict_number(response_text)
    if strict is not None:
        return strict
    text = response_text or ""
    boxed_matches = _BOXED_NUM_RE.findall(text)
    if boxed_matches:
        return _normalize_number(boxed_matches[-1])
    all_nums = _ANY_NUM_RE.findall(text)
    return _normalize_number(all_nums[-1]) if all_nums else None


class LocalChatCompletionClient:
    """Minimal zero-API-key chat-completions client for evaluating GSM8K on a local vLLM server."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def __call__(self, messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": seed,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        msg = choice.get("message") or {}
        return {
            "content": str(msg.get("content") or ""),
            "finish_reason": str(choice.get("finish_reason") or "stop"),
        }


def load_gsm8k_slice(
    *,
    num_samples: int = 100,
    seed: int = 42,
    dataset_path: str | Path | None = None,
    revision: str = GSM8K_HUB_REVISION,
) -> list[dict[str, Any]]:
    """Load a deterministic slice of GSM8K test problems from local JSONL or pinned ``openai/gsm8k`` Hub revision."""
    if dataset_path is not None:
        path = Path(dataset_path)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if num_samples > len(rows):
            raise ValueError(
                f"Requested num_samples={num_samples} exceeds {len(rows)} items available in {path}; "
                "omit --dataset_path to sample from the full pinned openai/gsm8k test split."
            )
    else:
        ds = datasets.load_dataset("openai/gsm8k", "main", split="test", revision=revision)
        rows = [dict(row) for row in ds]

    indexed = [
        {
            "item_id": str(row.get("item_id", f"gsm8k_{idx:04d}")),
            "question": str(row["question"]),
            "gold": extract_gsm8k_gold(str(row["answer"])),
            "revision": row.get("revision") if dataset_path is not None else revision,
        }
        for idx, row in enumerate(rows)
    ]
    if 0 < num_samples < len(indexed):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(indexed)), num_samples))
        indexed = [indexed[i] for i in indices]
    return indexed


def evaluate_gsm8k_items(
    items: Sequence[Mapping[str, Any]],
    *,
    completion_fn: CompletionFn,
    seed: int = 42,
    max_workers: int = 8,
    model_name: str = "custom",
    output_path: str | Path | None = None,
    dataset_source: str | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Evaluate general math reasoning accuracy over ``items`` with fault isolation and truncation tracking."""
    started = time.perf_counter()

    def _run_one(item: Mapping[str, Any]) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": GSM8K_SYSTEM_PROMPT},
            {"role": "user", "content": str(item["question"])},
        ]
        try:
            raw_reply = completion_fn(messages, seed)
        except (requests.RequestException, ValueError, KeyError, RuntimeError, TimeoutError, OSError) as exc:
            return {
                "item_id": str(item["item_id"]),
                "gold": item.get("gold"),
                "predicted": None,
                "flexible_predicted": None,
                "correct": False,
                "flexible_correct": False,
                "truncated": False,
                "finish_reason": None,
                "valid": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

        if isinstance(raw_reply, Mapping):
            reply_text = str(raw_reply.get("content") or "")
            finish_reason = str(raw_reply.get("finish_reason") or "stop")
        else:
            reply_text = str(raw_reply or "")
            finish_reason = "stop"

        truncated = finish_reason == "length"
        gold = item.get("gold")
        strict_pred = None if truncated else extract_strict_number(reply_text)
        flex_pred = None if truncated else extract_final_number(reply_text)
        strict_ok = bool(not truncated and gold is not None and strict_pred == gold)
        flex_ok = bool(not truncated and gold is not None and flex_pred == gold)
        return {
            "item_id": str(item["item_id"]),
            "gold": gold,
            "predicted": strict_pred,
            "flexible_predicted": flex_pred,
            "correct": strict_ok,
            "flexible_correct": flex_ok,
            "truncated": truncated,
            "finish_reason": finish_reason,
            "valid": True,
            "error": None,
        }

    workers = max(1, min(max_workers, len(items) or 1))
    if workers == 1:
        records = [_run_one(it) for it in items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(_run_one, items))

    valid = [r for r in records if r["valid"]]
    n_correct = sum(1 for r in valid if r["correct"])
    n_flex_correct = sum(1 for r in valid if r["flexible_correct"])
    n_truncated = sum(1 for r in valid if r["truncated"])
    strict_acc = round(n_correct / len(valid), 4) if valid else None
    flex_acc = round(n_flex_correct / len(valid), 4) if valid else None
    valid_rate = len(valid) / len(records) if records else 0.0
    inferred_rev = revision
    if inferred_rev is None and items:
        revs = {it.get("revision") for it in items if it.get("revision")}
        inferred_rev = next(iter(revs)) if len(revs) == 1 else None
    report = {
        "benchmark": "openai/gsm8k:test",
        "dataset_source": dataset_source,
        "revision": inferred_rev,
        "model": model_name,
        "seed": seed,
        "n_items": len(records),
        "n_valid": len(valid),
        "n_invalid": len(records) - len(valid),
        "n_truncated": n_truncated,
        "valid_rate": round(valid_rate, 4),
        "n_correct": n_correct,
        "n_flexible_correct": n_flex_correct,
        "accuracy": strict_acc,
        "strict_accuracy": strict_acc,
        "flexible_accuracy": flex_acc,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "items": records,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def compare_capability_reports(
    base_report: Mapping[str, Any],
    trained_report: Mapping[str, Any],
    *,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired accuracy delta, bootstrap 95% CI (non-inferiority bound), and exact two-sided McNemar p-value."""
    base_map = {str(r["item_id"]): r for r in base_report.get("items", []) if r.get("valid", True)}
    trained_map = {str(r["item_id"]): r for r in trained_report.get("items", []) if r.get("valid", True)}
    shared = sorted(set(base_map) & set(trained_map))

    deltas: list[float] = []
    wins = 0
    losses = 0
    base_acc = 0.0
    trained_acc = 0.0
    for iid in shared:
        b = 1.0 if base_map[iid]["correct"] else 0.0
        t = 1.0 if trained_map[iid]["correct"] else 0.0
        base_acc += b
        trained_acc += t
        deltas.append(t - b)
        if t > b:
            wins += 1
        elif b > t:
            losses += 1

    n = len(shared)
    mean_delta = sum(deltas) / n if n else 0.0
    if n > 1:
        rng = random.Random(seed)
        boots = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap))
        ci_lo = boots[int(0.025 * n_bootstrap)]
        ci_hi = boots[min(n_bootstrap - 1, int(0.975 * n_bootstrap))]
    else:
        ci_lo = ci_hi = mean_delta

    disc = wins + losses
    if disc == 0:
        mcnemar_p = 1.0
    else:
        k = min(wins, losses)
        mcnemar_p = min(1.0, 2.0 * sum(math.comb(disc, i) for i in range(k + 1)) / (2**disc))

    return {
        "benchmark": base_report.get("benchmark", "openai/gsm8k:test"),
        "base_model": base_report.get("model", "base"),
        "trained_model": trained_report.get("model", "trained"),
        "n_shared_items": n,
        "base_accuracy": round(base_acc / n, 4) if n else None,
        "trained_accuracy": round(trained_acc / n, 4) if n else None,
        "delta_accuracy": round(mean_delta, 4) if n else None,
        "bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "paired_wins": wins,
        "paired_losses": losses,
        "mcnemar_p": round(mcnemar_p, 6),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument(
        "--dataset_path",
        default=None,
        help="Optional local GSM8K JSONL override (defaults to vendored 100-item slice when seed=42 and n=100).",
    )
    parser.add_argument(
        "--min_valid_rate",
        type=float,
        default=0.95,
        help="Exit non-zero if valid_rate falls below this threshold.",
    )
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "TRAINED_JSON"), default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.compare:
        base_rep = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        trained_rep = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        diff = compare_capability_reports(base_rep, trained_rep)
        if args.output_json:
            out = Path(args.output_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(diff, indent=2) + "\n")
        return diff

    if not args.model:
        raise SystemExit("--model is required unless --compare is provided")
    resolved_path: Path | None = Path(args.dataset_path) if args.dataset_path else None
    if (
        resolved_path is None
        and args.seed == 42
        and args.num_samples == 100
        and DEFAULT_VENDORED_GSM8K_SLICE.is_file()
    ):
        resolved_path = DEFAULT_VENDORED_GSM8K_SLICE

    items = load_gsm8k_slice(num_samples=args.num_samples, seed=args.seed, dataset_path=resolved_path)
    source_label = str(resolved_path) if resolved_path is not None else "openai/gsm8k:main:test"
    client = LocalChatCompletionClient(base_url=args.base_url, model=args.model, max_tokens=args.max_tokens)
    report = evaluate_gsm8k_items(
        items,
        completion_fn=client,
        seed=args.seed,
        max_workers=args.max_workers,
        model_name=args.model,
        output_path=args.output_json,
        dataset_source=source_label,
    )
    sys.stdout.write(
        json.dumps(
            {
                "model": report["model"],
                "accuracy": report["accuracy"],
                "strict_accuracy": report["strict_accuracy"],
                "flexible_accuracy": report["flexible_accuracy"],
                "n_valid": report["n_valid"],
                "n_invalid": report["n_invalid"],
                "n_truncated": report["n_truncated"],
            }
        )
        + "\n"
    )
    if report["n_items"] == 0 or report["valid_rate"] < args.min_valid_rate:
        sys.stderr.write(
            f"ERROR: eval_capability valid_rate {report['valid_rate']:.4f} below {args.min_valid_rate:.2f} "
            f"(valid={report['n_valid']}/{report['n_items']}, invalid={report['n_invalid']})\n"
        )
        raise SystemExit(2)
    return report


if __name__ == "__main__":
    main()
