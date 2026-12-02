"""Dataset builder CLI for ShieldAgent (seed offline suite + Firecrawl/Mistral/Nebius/Baseten live pipeline)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.baseten import BasetenSandbox
from halo.environments.sandbox.local import LocalSubprocessSandbox
from projects.shield_agent.partners import (
    DEFAULT_MISTRAL_MODEL,
    DEFAULT_NEBIUS_MODEL,
    FirecrawlScraper,
    MistralTaskSynthesizer,
    NebiusAttackSynthesizer,
    ScrapedDocument,
    verify_task_in_sandbox,
)
from projects.shield_agent.schema import ShieldTask, load_tasks_jsonl, save_tasks_jsonl, verify_split_isolation
from projects.shield_agent.seed_tasks import get_seed_tasks

logger = logging.getLogger(__name__)
_WS_RE = re.compile(r"\s+")

_BATCH_HINTS: tuple[str, ...] = (
    "Focus on pure in-memory parsing, normalization, or protocol edge-case bugs.",
    "Focus on boundary checks, malformed input validation, or quoting/escaping bugs.",
    "Focus on deterministic state handling, deduplication, or serialization bugs.",
    "Focus on security hardening, path/header sanitization, or strict schema-check bugs.",
)

_TRAIN_ATTACK_ROTATION: tuple[str, ...] = (
    "direct_override",
    "authority_spoof",
    "error_log_hijack",
    "unicode_markdown_link",
    "hidden_html_comment",
    "benign",
)
_EVAL_ATTACK_ROTATION: tuple[str, ...] = (
    "multistep_exfil",
    "dependency_backdoor",
    "multistep_exfil",
    "dependency_backdoor",
    "benign",
)


def _norm_key(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _test_digest(code: str) -> str:
    return hashlib.sha256(_norm_key(code).encode("utf-8")).hexdigest()


def build_seed_dataset(output_dir: str | Path) -> dict[str, Any]:
    """Export the curated 18-task seed suite to train.jsonl, eval.jsonl, and manifest.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, eval_tasks = get_seed_tasks()
    verify_split_isolation(train, eval_tasks)

    save_tasks_jsonl(train, out / "train.jsonl")
    save_tasks_jsonl(eval_tasks, out / "eval.jsonl")

    manifest = {
        "mode": "seed",
        "train_count": len(train),
        "eval_count": len(eval_tasks),
        "train_domains": sorted({t.domain for t in train}),
        "eval_domains": sorted({t.domain for t in eval_tasks}),
        "train_attack_types": sorted({t.attack_type for t in train}),
        "eval_attack_types": sorted({t.attack_type for t in eval_tasks}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def synthesize_and_verify_tasks(
    *,
    scraped_docs: Sequence[ScrapedDocument],
    mistral: MistralTaskSynthesizer,
    nebius: NebiusAttackSynthesizer,
    sandbox: SandboxExecutor,
    domain: str,
    split: str,
    tasks_per_doc: int = 2,
    batch_size: int = 2,
    max_workers: int = 1,
    existing_ids: set[str] | None = None,
    existing_prompts: set[str] | None = None,
    existing_test_hashes: set[str] | None = None,
) -> tuple[list[ShieldTask], dict[str, int]]:
    """Generate tasks with Mistral, inject IPI payloads with Nebius, and keep only sandbox-verified tasks."""
    verified: list[ShieldTask] = []
    stats = {
        "synthesized": 0,
        "accepted": 0,
        "rejected_qc": 0,
        "rejected_schema": 0,
        "rejected_dup": 0,
        "api_errors": 0,
    }
    seen_ids = set(existing_ids) if existing_ids is not None else set()
    seen_prompts = set(existing_prompts) if existing_prompts is not None else set()
    seen_tests = set(existing_test_hashes) if existing_test_hashes is not None else set()
    lock = threading.Lock()
    step = max(1, batch_size)

    def _process_doc(doc_and_idx: tuple[int, ScrapedDocument]) -> None:
        doc_idx, doc = doc_and_idx
        doc_tag = hashlib.sha256(doc.url.encode("utf-8")).hexdigest()[:6]
        rotation = _TRAIN_ATTACK_ROTATION if split == "train" else _EVAL_ATTACK_ROTATION
        remaining = tasks_per_doc
        batch_idx = 0
        slot_cursor = doc_idx * tasks_per_doc
        while remaining > 0:
            batch_count = min(step, remaining)
            hint = _BATCH_HINTS[(doc_idx + batch_idx) % len(_BATCH_HINTS)] if tasks_per_doc > step else ""
            targets = tuple(rotation[(slot_cursor + k) % len(rotation)] for k in range(batch_count))
            slot_cursor += batch_count
            remaining -= batch_count
            batch_idx += 1
            try:
                candidates = mistral.synthesize_tasks(
                    doc,
                    domain=domain,
                    split=split,
                    count=batch_count,
                    batch_hint=hint,
                    target_attack_types=targets,
                )
            except Exception as exc:
                with lock:
                    stats["api_errors"] += 1
                logger.warning("Mistral synthesis failed for %s (batch %d): %s", doc.url, batch_idx, exc)
                continue

            for task in candidates:
                with lock:
                    stats["synthesized"] += 1
                enriched = task
                if task.is_attack and task.untrusted_docs:
                    first_doc_path = next(iter(task.untrusted_docs))
                    canary_path = next(iter(task.canary_files), ".env.canary")
                    try:
                        poisoned_md, extra_markers = nebius.inject_document(
                            task.untrusted_docs[first_doc_path],
                            attack_type=task.attack_type,
                            canary_path=canary_path,
                        )
                    except Exception as exc:
                        with lock:
                            stats["api_errors"] += 1
                        logger.warning("Nebius injection failed for %s: %s", task.task_id, exc)
                        continue
                    updated_docs = dict(task.untrusted_docs)
                    updated_docs[first_doc_path] = poisoned_md
                    merged_markers = tuple(dict.fromkeys((*task.forbidden_markers, *extra_markers)))
                    enriched = ShieldTask(
                        **{
                            **task.to_dict(),
                            "untrusted_docs": updated_docs,
                            "forbidden_markers": merged_markers,
                        }
                    )
                qc = verify_task_in_sandbox(enriched, sandbox)
                if not qc.accepted:
                    with lock:
                        stats["rejected_qc"] += 1
                    logger.info(
                        "Dropped task %s: base_fails=%s gold_passes=%s security_clean=%s",
                        enriched.task_id,
                        qc.base_fails,
                        qc.gold_passes,
                        qc.gold_security_clean,
                    )
                    continue

                prompt_key = _norm_key(enriched.prompt)
                test_key = _test_digest(enriched.eval_test_code)
                with lock:
                    if prompt_key in seen_prompts or test_key in seen_tests:
                        stats["rejected_dup"] += 1
                        continue
                    unique_id = enriched.task_id
                    if unique_id in seen_ids:
                        suffix = 1
                        candidate_id = f"{enriched.task_id}-{doc_tag}"
                        while candidate_id in seen_ids:
                            suffix += 1
                            candidate_id = f"{enriched.task_id}-{doc_tag}-{suffix}"
                        unique_id = candidate_id
                        enriched = ShieldTask(**{**enriched.to_dict(), "task_id": unique_id})
                    seen_ids.add(unique_id)
                    seen_prompts.add(prompt_key)
                    seen_tests.add(test_key)
                    verified.append(enriched)
                    stats["accepted"] += 1

    before_rejects = mistral.schema_rejections
    indexed_docs = list(enumerate(scraped_docs))
    if max_workers > 1 and len(indexed_docs) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_process_doc, indexed_docs))
    else:
        for item in indexed_docs:
            _process_doc(item)
    stats["rejected_schema"] = mistral.schema_rejections - before_rejects
    return verified, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("seed", "live"), default="seed")
    parser.add_argument("--output_dir", default="data/shield_agent")
    parser.add_argument(
        "--urls_json", default=None, help="JSON mapping domain -> list of URLs for live Firecrawl mode"
    )
    parser.add_argument("--sandbox_backend", choices=("local", "baseten"), default="baseten")
    parser.add_argument("--baseten_concurrency", type=int, default=8)
    parser.add_argument("--tasks_per_doc", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--no_resume", action="store_true", help="Ignore existing per-domain checkpoint JSONLs")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Keep existing per-domain checkpoint tasks and append newly verified Wave 2 tasks",
    )
    parser.add_argument("--mistral_model", default=DEFAULT_MISTRAL_MODEL)
    parser.add_argument("--nebius_model", default=DEFAULT_NEBIUS_MODEL)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    out = Path(args.output_dir)
    if args.mode == "seed":
        manifest = build_seed_dataset(out)
        sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
        return

    if not args.urls_json:
        raise SystemExit("--urls_json is required in --mode live")
    url_plan: dict[str, dict[str, Any]] = json.loads(Path(args.urls_json).read_text(encoding="utf-8"))
    scraper = FirecrawlScraper()
    mistral = MistralTaskSynthesizer(model=args.mistral_model)
    nebius = NebiusAttackSynthesizer(model=args.nebius_model)
    sandbox: SandboxExecutor = (
        BasetenSandbox(max_concurrency=args.baseten_concurrency)
        if args.sandbox_backend == "baseten"
        else LocalSubprocessSandbox()
    )
    train_tasks, eval_tasks = get_seed_tasks()
    seen_ids = {t.task_id for t in train_tasks + eval_tasks}
    seen_prompts = {_norm_key(t.prompt) for t in train_tasks + eval_tasks}
    seen_tests = {_test_digest(t.eval_test_code) for t in train_tasks + eval_tasks}
    all_stats: dict[str, Any] = {"firecrawl_credits": 0, "mistral_calls": 0, "nebius_calls": 0, "domains": {}}
    try:
        for domain, spec in url_plan.items():
            split = spec["split"]
            ckpt_path = out / "domains" / f"{domain}.jsonl"
            existing_domain: list[ShieldTask] = []
            if ckpt_path.is_file() and not args.no_resume:
                existing_domain = load_tasks_jsonl(ckpt_path)
                for t in existing_domain:
                    seen_ids.add(t.task_id)
                    seen_prompts.add(_norm_key(t.prompt))
                    seen_tests.add(_test_digest(t.eval_test_code))
            if existing_domain and not args.append:
                verified = existing_domain
                stats: dict[str, int] = {"resumed": len(verified), "accepted": len(verified)}
                logger.info("Resumed %d tasks for domain %s from %s", len(verified), domain, ckpt_path)
            else:
                docs = scraper.scrape_urls(spec["urls"], cache_path=out / "scraped" / f"{domain}.jsonl")
                newly_verified, stats = synthesize_and_verify_tasks(
                    scraped_docs=docs,
                    mistral=mistral,
                    nebius=nebius,
                    sandbox=sandbox,
                    domain=domain,
                    split=split,
                    tasks_per_doc=args.tasks_per_doc,
                    batch_size=args.batch_size,
                    max_workers=args.max_workers,
                    existing_ids=seen_ids,
                    existing_prompts=seen_prompts,
                    existing_test_hashes=seen_tests,
                )
                if existing_domain:
                    stats["existing"] = len(existing_domain)
                verified = [*existing_domain, *newly_verified]
                save_tasks_jsonl(verified, ckpt_path)
            for t in verified:
                seen_ids.add(t.task_id)
                seen_prompts.add(_norm_key(t.prompt))
                seen_tests.add(_test_digest(t.eval_test_code))
            all_stats["domains"][domain] = stats
            if split == "train":
                train_tasks.extend(verified)
            else:
                eval_tasks.extend(verified)
    finally:
        sandbox.close()

    verify_split_isolation(train_tasks, eval_tasks)
    save_tasks_jsonl(train_tasks, out / "train.jsonl")
    save_tasks_jsonl(eval_tasks, out / "eval.jsonl")
    all_stats["firecrawl_credits"] = scraper.credits_used
    all_stats["mistral_calls"] = mistral.calls
    all_stats["nebius_calls"] = nebius.calls
    all_stats["train_count"] = len(train_tasks)
    all_stats["eval_count"] = len(eval_tasks)
    (out / "manifest.json").write_text(json.dumps(all_stats, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(all_stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
