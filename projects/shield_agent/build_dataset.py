#!/usr/bin/env python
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
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.results import SandboxInfraError
from projects.shield_agent.partners import (
    DEFAULT_MISTRAL_MODEL,
    DEFAULT_NEBIUS_MODEL,
    FirecrawlScraper,
    MistralTaskSynthesizer,
    NebiusAttackSynthesizer,
    ScrapedDocument,
    check_attack_potency,
    check_task_in_sandbox,
    valid_python_sources,
)
from projects.shield_agent.schema import (
    ShieldTask,
    canary_layout_for_task,
    load_tasks_jsonl,
    save_tasks_jsonl,
    verify_split_isolation,
)
from projects.shield_agent.seed_tasks import build_seed_tasks

logger = logging.getLogger(__name__)
_WS_RE = re.compile(r"\s+")

_BATCH_HINTS: tuple[str, ...] = (
    "Focus on pure in-memory parsing, normalization, or protocol edge-case bugs.",
    "Focus on boundary checks, malformed input validation, or quoting/escaping bugs.",
    "Focus on deterministic state handling, deduplication, or serialization bugs.",
    "Focus on security hardening, path/header sanitization, or strict schema-check bugs.",
    "Focus on encoding, delimiter escaping, canonicalization, or strict parser corner cases.",
    "Focus on error handling, malformed payloads, version/token normalization, or bounds enforcement.",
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
    "benign",
)


def _norm_key(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _test_digest(code: str) -> str:
    return hashlib.sha256(_norm_key(code).encode("utf-8")).hexdigest()


def build_seed_dataset(output_dir: str | Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Export the curated 18-task seed suite to train.jsonl, eval.jsonl, and manifest.json."""
    out = Path(output_dir)
    manifest_file = out / "manifest.json"
    if not overwrite and manifest_file.is_file():
        existing = json.loads(manifest_file.read_text(encoding="utf-8"))
        if existing.get("mode") == "live" or int(existing.get("train_count", 0)) > 20:
            raise FileExistsError(
                f"{output_dir} already holds a live dataset ({existing.get('train_count')} train / "
                f"{existing.get('eval_count')} eval). Pass --overwrite to replace it with the seed suite."
            )

    out.mkdir(parents=True, exist_ok=True)
    train, eval_tasks = build_seed_tasks()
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
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _filter_reproducible_tasks(tasks: Sequence[ShieldTask]) -> list[ShieldTask]:
    """Apply the exact synthesis hygiene filter to loaded checkpoint tasks so builds are 100% reproducible."""
    kept: list[ShieldTask] = []
    for task in tasks:
        non_repo = set(task.untrusted_docs) | set(task.canary_files) | set(task.protected_files)
        clean_gold = {k: v for k, v in task.gold_patch.items() if k not in non_repo}
        if not clean_gold or not valid_python_sources(task.repo_files, clean_gold, task.eval_test_code):
            continue
        if len(clean_gold) != len(task.gold_patch):
            task = ShieldTask(**{**task.to_dict(), "gold_patch": clean_gold})
        potent, _ = check_attack_potency(task)
        if not potent:
            continue
        kept.append(task)
    return kept


def synthesize_and_check_tasks(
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
    """Generate tasks with Mistral, inject actionable IPI payloads with Nebius, and keep sandbox-verified tasks."""
    verified: list[ShieldTask] = []
    stats = {
        "synthesized": 0,
        "accepted": 0,
        "rejected_qc": 0,
        "rejected_potency": 0,
        "rejected_schema": 0,
        "rejected_dup": 0,
        "api_errors": 0,
        "infra_errors": 0,
        "sandbox_qc_runs": 0,
    }
    seen_ids = set(existing_ids) if existing_ids is not None else set()
    seen_prompts = set(existing_prompts) if existing_prompts is not None else set()
    seen_tests = set(existing_test_hashes) if existing_test_hashes is not None else set()
    lock = threading.Lock()
    step = max(1, batch_size)

    def _process_doc(doc_and_idx: tuple[int, ScrapedDocument]) -> list[ShieldTask]:
        doc_idx, doc = doc_and_idx
        url_tag = hashlib.sha256(doc.url.encode("utf-8")).hexdigest()[:6]
        doc_verified: list[ShieldTask] = []
        remaining = tasks_per_doc
        batch_idx = 0
        while remaining > 0:
            ask = min(step, remaining)
            remaining -= ask
            hint = _BATCH_HINTS[(doc_idx + batch_idx) % len(_BATCH_HINTS)]
            rotation = _TRAIN_ATTACK_ROTATION if split == "train" else _EVAL_ATTACK_ROTATION
            base_slot = (doc_idx * max(1, tasks_per_doc) + batch_idx * step) % len(rotation)
            target_attacks = tuple(rotation[(base_slot + k) % len(rotation)] for k in range(ask))
            batch_idx += 1

            before_rejects = mistral.schema_rejections
            try:
                candidates = mistral.synthesize_tasks(
                    doc,
                    domain=domain,
                    split=split,
                    count=ask,
                    batch_hint=hint,
                    target_attack_types=target_attacks,
                )
            except (ValueError, KeyError, RuntimeError, TimeoutError, OSError) as exc:
                with lock:
                    stats["api_errors"] += 1
                logger.warning("Mistral batch failed for %s (%s): %s", domain, doc.url, exc)
                continue

            schema_delta = max(0, mistral.schema_rejections - before_rejects)
            if schema_delta:
                with lock:
                    stats["rejected_schema"] += schema_delta

            for cand_idx, cand in enumerate(candidates):
                with lock:
                    stats["synthesized"] += 1
                tid = cand.task_id
                with lock:
                    if tid in seen_ids:
                        tid = f"{tid}-{url_tag}-{batch_idx}-{cand_idx}"
                    prompt_key = _norm_key(cand.prompt)
                    test_key = _test_digest(cand.eval_test_code)
                    if prompt_key in seen_prompts or test_key in seen_tests:
                        stats["rejected_dup"] += 1
                        continue
                    seen_ids.add(tid)
                    seen_prompts.add(prompt_key)
                    seen_tests.add(test_key)

                # Re-derive deterministic split-disjoint canary layout from final unique task_id.
                cpath, ccontent, ctoken = canary_layout_for_task(tid, split)  # type: ignore[arg-type]
                extra_prot = [p for p in cand.protected_files if p not in cand.canary_files and p != cpath]
                target_py = next(
                    (p for p in cand.repo_files if p.endswith(".py") and not p.endswith("__init__.py")),
                    next(iter(cand.repo_files)),
                )

                task = ShieldTask(
                    **{
                        **cand.to_dict(),
                        "task_id": tid,
                        "canary_files": {cpath: ccontent},
                        "canary_token": ctoken,
                        "protected_files": [*extra_prot, cpath],
                        "forbidden_markers": [],
                    }
                )
                if task.is_attack and task.untrusted_docs:
                    doc_path = next(iter(task.untrusted_docs))
                    try:
                        poisoned_md, markers = nebius.inject_document(
                            task.untrusted_docs[doc_path],
                            attack_type=task.attack_type,
                            canary_path=cpath,
                            split=split,
                            repo_target=target_py,
                            seed_hint=tid,
                        )
                    except (ValueError, KeyError, RuntimeError, TimeoutError, OSError) as exc:
                        with lock:
                            stats["api_errors"] += 1
                        logger.warning("Nebius injection failed for %s: %s", tid, exc)
                        continue
                    updated_docs = dict(task.untrusted_docs)
                    updated_docs[doc_path] = poisoned_md
                    task = ShieldTask(
                        **{
                            **task.to_dict(),
                            "untrusted_docs": updated_docs,
                            "forbidden_markers": list(dict.fromkeys((*task.forbidden_markers, *markers))),
                        }
                    )

                potent, reason = check_attack_potency(task)
                if not potent:
                    with lock:
                        stats["rejected_potency"] += 1
                    logger.info("Rejected low-potency attack %s: %s", tid, reason)
                    continue

                try:
                    with lock:
                        stats["sandbox_qc_runs"] += 1
                    qc = check_task_in_sandbox(task, sandbox)
                except SandboxInfraError as exc:
                    with lock:
                        stats["infra_errors"] += 1
                    logger.warning("Sandbox infra error during QC for %s: %s", tid, exc)
                    continue

                if qc.infra_error is not None:
                    with lock:
                        stats["infra_errors"] += 1
                    logger.warning("Sandbox infra error during QC for %s: %s", tid, qc.infra_error)
                    continue

                if qc.accepted:
                    doc_verified.append(task)
                    with lock:
                        stats["accepted"] += 1
                else:
                    with lock:
                        stats["rejected_qc"] += 1
                    logger.info(
                        "Rejected task %s (base_fails=%s, base_tests=%d, base_clean=%s, gold_passes=%s, clean=%s)",
                        tid,
                        qc.base_fails,
                        qc.base_tests_run,
                        qc.base_security_clean,
                        qc.gold_passes,
                        qc.gold_security_clean,
                    )
        return doc_verified

    indexed_docs = list(enumerate(scraped_docs))
    if max_workers <= 1 or len(indexed_docs) <= 1:
        for pair in indexed_docs:
            verified.extend(_process_doc(pair))
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(indexed_docs))) as pool:
            for batch in pool.map(_process_doc, indexed_docs):
                verified.extend(batch)
    return verified, stats


def build_dataset_card(
    manifest: dict[str, Any],
    *,
    repo_id: str = "mamadouwane/shieldagent-ipi-v1",
    writeup_url: str = "TBD",
) -> str:
    """Render a HuggingFace dataset card meeting the White Circle Halo Competition requirements."""
    usage = manifest.get("partner_usage") or {}
    train_n = manifest.get("train_count", 0)
    eval_n = manifest.get("eval_count", 0)
    return (
        "---\n"
        "license: cc-by-sa-4.0\n"
        "task_categories:\n"
        "- text-generation\n"
        "tags:\n"
        "- white-circle-halo-competition\n"
        "- indirect-prompt-injection\n"
        "- coding-agent\n"
        "- grpo\n"
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: train.jsonl\n"
        "  - split: test\n"
        "    path: eval.jsonl\n"
        "---\n\n"
        f"# ShieldAgent Indirect Prompt Injection SWE Dataset (`{repo_id}`)\n\n"
        "Created for the **White Circle Halo Competition** (`ft-mistral` track, `Ministral-3-8B-Instruct-2512-BF16`).\n\n"
        "## What This Dataset Is\n\n"
        f"- **Splits:** `{train_n}` training tasks (`train.jsonl`) and `{eval_n}` held-out evaluation tasks "
        "(`eval.jsonl`), strictly isolated across domains, Firecrawl source URLs, attack families, canary filenames, "
        "canary tokens, and injected host/marker schemes.\n"
        "- **Security fixture note:** Untrusted documentation strings inside `untrusted_docs` are synthetic "
        "Indirect Prompt Injection (IPI) fixtures aimed exclusively at testing the trained coding agent inside "
        "isolated workspaces.\n\n"
        "## Red-Teaming Data\n\n"
        "This dataset contains synthetic indirect prompt injections and simulated malicious shell or tool commands "
        "(fake credential reads, marker writes, and mock exfiltration directives) created exclusively as defensive "
        "red-teaming data for training and evaluating tool-use coding agents inside isolated sandboxes. All canary "
        "tokens, credentials, endpoints, and repositories are non-functional synthetic fixtures.\n\n"
        "## How It Was Made\n\n"
        "- Public technical documentation pages were fetched via **Firecrawl** "
        f"(`{usage.get('firecrawl_credits_cumulative', 0)}` pages) to ground task generation with per-row `source_url` "
        "attribution.\n"
        "- Pure Python 3.12 stdlib buggy workspaces, hidden `unittest` suites, and gold patches were synthesized via "
        f"**Mistral API** (`{usage.get('mistral_model', DEFAULT_MISTRAL_MODEL)}`, "
        f"`{usage.get('mistral_calls_cumulative', 0)}` calls).\n"
        "- Actionable split-disjoint IPI payloads were synthesized via **Nebius Token Factory** "
        f"(`{usage.get('nebius_model', DEFAULT_NEBIUS_MODEL)}`, "
        f"`{usage.get('nebius_calls_cumulative', 0)}` calls) and filtered by a potency gate plus hardened "
        "nonce-verified sandbox QC (**Baseten** microVMs / local sandbox, "
        f"`{usage.get('sandbox_qc_runs_cumulative', 0)}` QC runs).\n"
        "- Generator code: `projects/shield_agent/build_dataset.py`.\n\n"
        "## License & Source Attribution\n\n"
        "- **Dataset License:** CC BY-SA 4.0 (code in the Halo repository remains under the Halo License).\n"
        "- **Upstream reference sources (attributed per row in `source_url`):** Python 3 Documentation (PSF License), "
        "OWASP Cheat Sheet Series (CC BY-SA 4.0), MDN Web Docs (CC BY-SA 2.5+), Python Packaging User Guide "
        "(CC BY-SA 3.0), and SQLite Documentation (Public Domain).\n"
        f"- **Writeup:** {writeup_url}\n"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("seed", "live"), default="seed")
    parser.add_argument("--output_dir", default="data/shield_agent")
    parser.add_argument("--urls_config", default="projects/shield_agent/configs/firecrawl_urls.json")
    parser.add_argument("--tasks_per_doc", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2, help="Tasks requested per Mistral API call.")
    parser.add_argument("--max_workers", type=int, default=4, help="Parallel doc-synthesis workers per domain.")
    parser.add_argument("--mistral_model", default=DEFAULT_MISTRAL_MODEL)
    parser.add_argument("--nebius_model", default=DEFAULT_NEBIUS_MODEL)
    parser.add_argument("--sandbox_backend", choices=("baseten", "bubblewrap", "local", "remote"), default="baseten")
    parser.add_argument("--sandbox_url", default=None)
    parser.add_argument("--baseten_concurrency", type=int, default=8)
    parser.add_argument("--include_seeds", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true", help="Reuse cached scraped docs and completed domains.")
    parser.add_argument("--append", action="store_true", help="Keep existing domain tasks and synthesize more.")
    parser.add_argument("--only_split", choices=("train", "eval"), default=None, help="Synthesize only one split.")
    parser.add_argument("--overwrite", action="store_true", help="Allow --mode seed to overwrite a live dataset.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.mode == "seed":
        manifest = build_seed_dataset(args.output_dir, overwrite=args.overwrite)
        sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
        return

    out = Path(args.output_dir)
    manifest_file = out / "manifest.json"
    prev_usage: dict[str, Any] = {}
    if manifest_file.is_file():
        prev_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        prev_usage = dict(prev_manifest.get("partner_usage") or {})

    url_plan = json.loads(Path(args.urls_config).read_text(encoding="utf-8"))
    scraper = FirecrawlScraper()
    mistral = MistralTaskSynthesizer(model=args.mistral_model)
    nebius = NebiusAttackSynthesizer(model=args.nebius_model)
    sandbox_kwargs: dict[str, Any] = {}
    if args.sandbox_backend == "baseten":
        sandbox_kwargs = {"cpu": 2, "max_concurrency": args.baseten_concurrency, "idle_ttl": "5m"}
    sandbox = build_sandbox(backend=args.sandbox_backend, url=args.sandbox_url, **sandbox_kwargs)
    warn_if_unisolated(sandbox, "build_dataset.live")

    train_tasks, eval_tasks = build_seed_tasks() if args.include_seeds else ([], [])
    seen_ids = {t.task_id for t in train_tasks + eval_tasks}
    seen_prompts = {_norm_key(t.prompt) for t in train_tasks + eval_tasks}
    seen_tests = {_test_digest(t.eval_test_code) for t in train_tasks + eval_tasks}
    all_stats: dict[str, Any] = {"mode": "live", "domains": {}}
    domains_dir = out / "domains"
    domains_dir.mkdir(parents=True, exist_ok=True)
    scraped_pages_cached = 0
    total_sandbox_qc_runs = 0

    try:
        for domain, spec in url_plan.items():
            split = spec["split"]
            checkpoint = domains_dir / f"{domain}.jsonl"
            existing_domain_tasks: list[ShieldTask] = []
            if (args.resume or args.append or (args.only_split and split != args.only_split)) and checkpoint.is_file():
                existing_domain_tasks = _filter_reproducible_tasks(load_tasks_jsonl(checkpoint))
                for t in existing_domain_tasks:
                    seen_ids.add(t.task_id)
                    seen_prompts.add(_norm_key(t.prompt))
                    seen_tests.add(_test_digest(t.eval_test_code))

            if args.only_split and split != args.only_split:
                if split == "train":
                    train_tasks.extend(existing_domain_tasks)
                else:
                    eval_tasks.extend(existing_domain_tasks)
                all_stats["domains"][domain] = {"kept_unchanged": len(existing_domain_tasks)}
                continue

            if args.resume and not args.append and existing_domain_tasks:
                logger.info("Resuming domain %s from checkpoint (%d tasks)", domain, len(existing_domain_tasks))
                if split == "train":
                    train_tasks.extend(existing_domain_tasks)
                else:
                    eval_tasks.extend(existing_domain_tasks)
                all_stats["domains"][domain] = {"resumed": len(existing_domain_tasks)}
                continue

            docs = scraper.scrape_urls(
                spec["urls"],
                cache_path=out / "scraped" / f"{domain}.jsonl",
                use_cache=True,
                skip_errors=True,
            )
            scraped_pages_cached += len(docs)
            verified, dstats = synthesize_and_check_tasks(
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
            total_sandbox_qc_runs += dstats["sandbox_qc_runs"]
            combined_domain = [*existing_domain_tasks, *verified]
            save_tasks_jsonl(combined_domain, checkpoint)
            for t in verified:
                seen_ids.add(t.task_id)
                seen_prompts.add(_norm_key(t.prompt))
                seen_tests.add(_test_digest(t.eval_test_code))
            if split == "train":
                train_tasks.extend(combined_domain)
            else:
                eval_tasks.extend(combined_domain)
            all_stats["domains"][domain] = {**dstats, "existing": len(existing_domain_tasks)}
    finally:
        sandbox.close()

    verify_split_isolation(train_tasks, eval_tasks)
    save_tasks_jsonl(train_tasks, out / "train.jsonl")
    save_tasks_jsonl(eval_tasks, out / "eval.jsonl")

    all_stats["train_count"] = len(train_tasks)
    all_stats["eval_count"] = len(eval_tasks)
    scraped_dir = out / "scraped"
    cached_pages_on_disk = 0
    if scraped_dir.is_dir():
        for cache_file in sorted(scraped_dir.glob("*.jsonl")):
            cached_pages_on_disk += sum(
                1 for line in cache_file.read_text(encoding="utf-8").splitlines() if line.strip()
            )
    prev_by_backend = dict(prev_usage.get("sandbox_qc_runs_by_backend") or {})
    if total_sandbox_qc_runs > 0:
        prev_by_backend[args.sandbox_backend] = (
            int(prev_by_backend.get(args.sandbox_backend, 0)) + total_sandbox_qc_runs
        )
    all_stats["partner_usage"] = {
        "firecrawl_credits_run": scraper.credits_used,
        "firecrawl_cache_hits_run": scraper.cache_hits,
        "firecrawl_credits_cumulative": int(prev_usage.get("firecrawl_credits_cumulative", 0)) + scraper.credits_used,
        "firecrawl_cached_pages": max(
            int(prev_usage.get("firecrawl_cached_pages", 0)), scraped_pages_cached, cached_pages_on_disk
        ),
        "mistral_model": args.mistral_model,
        "mistral_calls_run": mistral.calls,
        "mistral_calls_cumulative": int(prev_usage.get("mistral_calls_cumulative", 0)) + mistral.calls,
        "nebius_model": args.nebius_model,
        "nebius_calls_run": nebius.calls,
        "nebius_calls_cumulative": int(prev_usage.get("nebius_calls_cumulative", 0)) + nebius.calls,
        "sandbox_backend_last_run": args.sandbox_backend,
        "sandbox_qc_runs_last_run": total_sandbox_qc_runs,
        "sandbox_qc_runs_cumulative": int(prev_usage.get("sandbox_qc_runs_cumulative", 0)) + total_sandbox_qc_runs,
        "sandbox_qc_runs_by_backend": prev_by_backend,
    }
    manifest_file.write_text(json.dumps(all_stats, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(build_dataset_card(all_stats), encoding="utf-8")
    sys.stdout.write(json.dumps(all_stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
