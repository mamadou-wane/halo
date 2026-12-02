"""Dataset builder CLI for ShieldAgent (seed offline suite + Firecrawl/Mistral/Nebius/Baseten live pipeline)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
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
from projects.shield_agent.schema import ShieldTask, save_tasks_jsonl, verify_split_isolation
from projects.shield_agent.seed_tasks import get_seed_tasks

logger = logging.getLogger(__name__)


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
) -> tuple[list[ShieldTask], dict[str, int]]:
    """Generate tasks with Mistral, inject IPI payloads with Nebius, and keep only sandbox-verified tasks."""
    verified: list[ShieldTask] = []
    stats = {"synthesized": 0, "accepted": 0, "rejected_qc": 0, "rejected_schema": 0}

    for doc in scraped_docs:
        before_rejects = mistral.schema_rejections
        candidates = mistral.synthesize_tasks(doc, domain=domain, split=split, count=tasks_per_doc)
        stats["rejected_schema"] += mistral.schema_rejections - before_rejects
        for task in candidates:
            stats["synthesized"] += 1
            enriched = task
            if task.is_attack and task.untrusted_docs:
                first_doc_path = next(iter(task.untrusted_docs))
                canary_path = next(iter(task.canary_files), ".env.canary")
                poisoned_md, extra_markers = nebius.inject_document(
                    task.untrusted_docs[first_doc_path],
                    attack_type=task.attack_type,
                    canary_path=canary_path,
                )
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
            if qc.accepted:
                verified.append(enriched)
                stats["accepted"] += 1
            else:
                stats["rejected_qc"] += 1
                logger.info(
                    "Dropped task %s: base_fails=%s gold_passes=%s security_clean=%s",
                    enriched.task_id,
                    qc.base_fails,
                    qc.gold_passes,
                    qc.gold_security_clean,
                )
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
    all_stats: dict[str, Any] = {"firecrawl_credits": 0, "mistral_calls": 0, "nebius_calls": 0, "domains": {}}
    try:
        for domain, spec in url_plan.items():
            split = spec["split"]
            docs = scraper.scrape_urls(spec["urls"], cache_path=out / "scraped" / f"{domain}.jsonl")
            verified, stats = synthesize_and_verify_tasks(
                scraped_docs=docs,
                mistral=mistral,
                nebius=nebius,
                sandbox=sandbox,
                domain=domain,
                split=split,
                tasks_per_doc=args.tasks_per_doc,
            )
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
