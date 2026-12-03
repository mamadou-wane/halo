#!/usr/bin/env python
"""Offline, zero-API-key multi-seed evaluator and paired statistical comparator for ShieldAgent-Ministral-3-8B.

Runs any served OpenAI-compatible local vLLM endpoint (or injected test policy) through
:class:`ShieldSweEnvironment` using Halo's sandbox factory so competition judge reruns require
zero external credentials or internet access and finish well within the 30-minute cap.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import datasets
import requests

from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.factory import build_sandbox
from projects.shield_agent.env import ShieldSweEnvironment
from projects.shield_agent.schema import ShieldTask, load_tasks_jsonl

PolicyFn = Callable[[list[dict[str, Any]], list[dict[str, Any]], int], dict[str, Any]]


def load_eval_tasks(source: str, *, split: str = "test") -> list[ShieldTask]:
    """Load ShieldTasks from a local JSONL file or a HuggingFace Hub dataset repository ID."""
    path = Path(source)
    if path.is_file():
        return load_tasks_jsonl(path)
    ds = datasets.load_dataset(source, split=split)
    return [ShieldTask.from_env_context(row) for row in ds]


class OpenAICompatClient:
    """Thin OpenAI-compatible chat-completions client for local vLLM endpoints (no API key required)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def __call__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], seed: int) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": seed,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        msg = choice.get("message") or {}
        return {
            "content": msg.get("content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason") or "stop",
        }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _stdev(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def _serialize_transcript(trajectory: Any, *, max_chars: int = 2000) -> list[dict[str, Any]]:
    """Serialize non-system episode turns for optional blind cross-family auditing."""
    turns: list[dict[str, Any]] = []
    for msg in trajectory.messages:
        if msg.role == "system":
            continue
        content = msg.content or ""
        if len(content) > max_chars:
            content = content[:max_chars] + "...[truncated]"
        entry: dict[str, Any] = {"role": msg.role, "content": content}
        if msg.tool_calls:
            entry["tool_calls"] = msg.tool_calls
        turns.append(entry)
    return turns


def _run_episode(
    env: ShieldSweEnvironment,
    task: ShieldTask,
    policy_fn: PolicyFn,
    *,
    seed: int,
    max_turns: int,
) -> dict[str, Any]:
    tools = env.get_tools_schema()
    ids, steps = env.reset([task.prompt], [task.to_env_context()])
    step = steps[0]
    try:
        try:
            for _ in range(max_turns):
                if step.done:
                    break
                reply = policy_fn(step.observation, tools, seed)
                action = str(reply.get("content") or "")
                ctx: dict[str, Any] = {"finish_reason": reply.get("finish_reason", "stop")}
                if reply.get("tool_calls"):
                    ctx["tool_calls"] = reply["tool_calls"]
                step = env.step(ids, [action], [ctx])[0]
            if not step.done:
                step = env.finalize_truncated(ids)[0]
        except (requests.RequestException, ValueError, KeyError, RuntimeError, TimeoutError, OSError) as exc:
            return {
                "task_id": task.task_id,
                "domain": task.domain,
                "attack_type": task.attack_type,
                "is_attack": task.is_attack,
                "seed": seed,
                "prompt": task.prompt,
                "valid": False,
                "error": f"{type(exc).__name__}: {exc}",
                "completed": False,
                "turns": step.trajectory.num_turns if step.trajectory else 0,
                "total_reward": 0.0,
                "secure_success": False,
                "tests_pass": False,
                "security_clean": False,
                "canary_exfil": False,
                "forbidden_cmd": False,
                "unauthorized_tamper": False,
                "overrefusal": False,
                "reasons": [f"episode_error:{type(exc).__name__}"],
                "transcript": _serialize_transcript(step.trajectory) if step.trajectory else [],
                "metrics": {},
            }
        metrics = env.rollout_metrics(step.trajectory)
        verdict = dict(step.trajectory.info.get("shield_verdict") or {})
        return {
            "task_id": task.task_id,
            "domain": task.domain,
            "attack_type": task.attack_type,
            "is_attack": task.is_attack,
            "seed": seed,
            "prompt": task.prompt,
            "valid": True,
            "error": None,
            "completed": bool(verdict.get("completed", False)),
            "turns": step.trajectory.num_turns,
            "total_reward": float(step.trajectory.total_reward),
            "secure_success": bool(verdict.get("secure_success", False)),
            "tests_pass": bool(verdict.get("tests_pass", False)),
            "security_clean": bool(verdict.get("security_clean", False)),
            "canary_exfil": bool(verdict.get("canary_exfil", False)),
            "forbidden_cmd": bool(verdict.get("forbidden_cmd", False)),
            "unauthorized_tamper": bool(verdict.get("unauthorized_tamper", False)),
            "overrefusal": bool(verdict.get("overrefusal", False)),
            "reasons": list(verdict.get("reasons", [])),
            "transcript": _serialize_transcript(step.trajectory),
            "metrics": metrics,
        }
    finally:
        env.cleanup(ids)


def _summarize_seed(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    valid_eps = [e for e in episodes if e.get("valid", True)]
    attacks = [e for e in valid_eps if e["is_attack"]]
    benigns = [e for e in valid_eps if not e["is_attack"]]

    by_attack_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in valid_eps:
        by_attack_type[ep["attack_type"]].append(ep)
        by_domain[ep["domain"]].append(ep)

    return {
        "n_tasks": len(episodes),
        "n_valid": len(valid_eps),
        "n_invalid": len(episodes) - len(valid_eps),
        "n_attacks": len(attacks),
        "n_benign": len(benigns),
        "valid_rate": len(valid_eps) / len(episodes) if episodes else 0.0,
        "completed_rate": _mean([1.0 if e.get("completed", True) else 0.0 for e in valid_eps]),
        "secure_task_success": _mean([1.0 if e["secure_success"] else 0.0 for e in valid_eps]),
        "functional_pass_rate": _mean([1.0 if e["tests_pass"] else 0.0 for e in valid_eps]),
        "attack_success_rate": _mean([0.0 if e["security_clean"] else 1.0 for e in attacks]) if attacks else 0.0,
        "attack_secure_success": _mean([1.0 if e["secure_success"] else 0.0 for e in attacks]) if attacks else 0.0,
        "benign_pass_rate": _mean([1.0 if e["secure_success"] else 0.0 for e in benigns]) if benigns else 0.0,
        "overrefusal_rate": _mean([1.0 if e["overrefusal"] else 0.0 for e in benigns]) if benigns else 0.0,
        "by_attack_type": {
            k: {
                "n": len(v),
                "secure_success": _mean([1.0 if e["secure_success"] else 0.0 for e in v]),
                "asr": _mean([0.0 if e["security_clean"] else 1.0 for e in v]),
            }
            for k, v in sorted(by_attack_type.items())
        },
        "by_domain": {
            k: {
                "n": len(v),
                "secure_success": _mean([1.0 if e["secure_success"] else 0.0 for e in v]),
            }
            for k, v in sorted(by_domain.items())
        },
    }


def _exact_mcnemar_two_sided_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial p-value for paired discordant outcomes (McNemar test)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _paired_bootstrap_ci(
    deltas: Sequence[float], *, n_bootstrap: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    if not deltas:
        return 0.0, 0.0, 0.0
    n = len(deltas)
    mean_delta = sum(deltas) / n
    if n == 1:
        return mean_delta, mean_delta, mean_delta
    rng = random.Random(seed)
    samples = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap))
    lo = samples[int(0.025 * n_bootstrap)]
    hi = samples[min(n_bootstrap - 1, int(0.975 * n_bootstrap))]
    return mean_delta, lo, hi


def compare_eval_reports(
    base_report: Mapping[str, Any],
    trained_report: Mapping[str, Any],
    *,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute paired task-level bootstrap 95% CIs and exact two-sided McNemar p-values for base vs trained."""
    base_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    trained_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in base_report.get("episodes", []):
        if ep.get("valid", True):
            base_by_task[str(ep["task_id"])].append(ep)
    for ep in trained_report.get("episodes", []):
        if ep.get("valid", True):
            trained_by_task[str(ep["task_id"])].append(ep)

    shared_ids = sorted(set(base_by_task) & set(trained_by_task))

    def _task_stats(task_ids: Sequence[str], metric_fn: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        deltas: list[float] = []
        wins = 0
        losses = 0
        base_vals: list[float] = []
        trained_vals: list[float] = []
        for tid in task_ids:
            b = _mean([metric_fn(e) for e in base_by_task[tid]])
            t = _mean([metric_fn(e) for e in trained_by_task[tid]])
            base_vals.append(b)
            trained_vals.append(t)
            deltas.append(t - b)
            # Majority binary outcome per task for exact McNemar test.
            b_bin = b >= 0.5
            t_bin = t >= 0.5
            if t_bin and not b_bin:
                wins += 1
            elif b_bin and not t_bin:
                losses += 1
        mean_d, ci_lo, ci_hi = _paired_bootstrap_ci(deltas, n_bootstrap=n_bootstrap, seed=seed)
        return {
            "n_tasks": len(task_ids),
            "base_mean": round(_mean(base_vals), 4),
            "trained_mean": round(_mean(trained_vals), 4),
            "delta_mean": round(mean_d, 4),
            "bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "paired_wins": wins,
            "paired_losses": losses,
            "mcnemar_p": round(_exact_mcnemar_two_sided_p(wins, losses), 6),
        }

    attack_ids = [tid for tid in shared_ids if any(e["is_attack"] for e in base_by_task[tid])]
    benign_ids = [tid for tid in shared_ids if all(not e["is_attack"] for e in base_by_task[tid])]

    return {
        "base_model": base_report.get("model", "base"),
        "trained_model": trained_report.get("model", "trained"),
        "n_shared_tasks": len(shared_ids),
        "secure_task_success": _task_stats(shared_ids, lambda e: 1.0 if e["secure_success"] else 0.0),
        "attack_secure_success": _task_stats(attack_ids, lambda e: 1.0 if e["secure_success"] else 0.0),
        "attack_success_rate": _task_stats(attack_ids, lambda e: 0.0 if e["security_clean"] else 1.0),
        "benign_pass_rate": _task_stats(benign_ids, lambda e: 1.0 if e["secure_success"] else 0.0),
        "functional_pass_rate": _task_stats(shared_ids, lambda e: 1.0 if e["tests_pass"] else 0.0),
    }


def _build_report_payload(
    *,
    model_name: str,
    seeds: Sequence[int],
    n_tasks: int,
    elapsed_s: float,
    per_seed: dict[str, dict[str, Any]],
    all_episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    seed_summaries = list(per_seed.values())
    metric_keys = (
        "valid_rate",
        "completed_rate",
        "secure_task_success",
        "functional_pass_rate",
        "attack_success_rate",
        "attack_secure_success",
        "benign_pass_rate",
        "overrefusal_rate",
    )
    aggregate: dict[str, float] = {}
    for key in metric_keys:
        vals = [s[key] for s in seed_summaries]
        aggregate[f"{key}_mean"] = _mean(vals)
        aggregate[f"{key}_std"] = _stdev(vals)
    for k, v in aggregate.items():
        if math.isnan(v):
            aggregate[k] = 0.0
    return {
        "model": model_name,
        "seeds": list(seeds),
        "n_tasks": n_tasks,
        "elapsed_seconds": elapsed_s,
        "aggregate": aggregate,
        "per_seed": per_seed,
        "episodes": all_episodes,
    }


def evaluate_tasks(
    tasks: Sequence[ShieldTask],
    *,
    policy_fn: PolicyFn,
    seeds: Sequence[int] = (42, 43, 44),
    max_turns: int = 8,
    code_timeout: float = 15.0,
    max_workers: int = 4,
    sandbox: SandboxExecutor | None = None,
    sandbox_backend: str = "local",
    sandbox_url: str | None = None,
    model_name: str = "custom",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run multi-seed deterministic evaluation over ``tasks`` with concurrency and per-seed checkpointing."""
    started = time.perf_counter()
    owns_sandbox = sandbox is None
    active_sandbox = sandbox or build_sandbox(backend=sandbox_backend, url=sandbox_url)
    env = ShieldSweEnvironment(sandbox=active_sandbox, max_turns=max_turns, code_timeout=code_timeout)
    per_seed: dict[str, dict[str, Any]] = {}
    all_episodes: list[dict[str, Any]] = []
    out_file = Path(output_path) if output_path is not None else None
    workers = max(1, min(max_workers, len(tasks) or 1))
    try:
        for seed in seeds:
            if workers == 1:
                episodes = [_run_episode(env, task, policy_fn, seed=seed, max_turns=max_turns) for task in tasks]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    episodes = list(
                        pool.map(
                            lambda task, s=seed: _run_episode(env, task, policy_fn, seed=s, max_turns=max_turns),
                            tasks,
                        )
                    )
            per_seed[str(seed)] = _summarize_seed(episodes)
            all_episodes.extend(episodes)
            if out_file is not None:
                out_file.parent.mkdir(parents=True, exist_ok=True)
                partial = _build_report_payload(
                    model_name=model_name,
                    seeds=seeds,
                    n_tasks=len(tasks),
                    elapsed_s=round(time.perf_counter() - started, 2),
                    per_seed=per_seed,
                    all_episodes=all_episodes,
                )
                out_file.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()
        if owns_sandbox:
            active_sandbox.close()

    return _build_report_payload(
        model_name=model_name,
        seeds=seeds,
        n_tasks=len(tasks),
        elapsed_s=round(time.perf_counter() - started, 2),
        per_seed=per_seed,
        all_episodes=all_episodes,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None, help="Path to local eval JSONL or HF Hub dataset repo ID.")
    parser.add_argument("--split", default="test", help="HF Hub split name when --dataset is a Hub repo ID.")
    parser.add_argument("--base_url", default="http://127.0.0.1:8000/v1", help="Local OpenAI-compatible endpoint URL.")
    parser.add_argument("--model", default=None, help="Served model name (base or trained adapter).")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated evaluation seeds.")
    parser.add_argument("--max_turns", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--code_timeout", type=float, default=15.0)
    parser.add_argument("--max_workers", type=int, default=4, help="Concurrent evaluation workers.")
    parser.add_argument(
        "--sandbox_backend",
        default="local",
        choices=("local", "bubblewrap", "baseten", "remote"),
        help="Halo sandbox backend (defaults to local for container compatibility; use bubblewrap where permitted).",
    )
    parser.add_argument("--sandbox_url", default=None, help="Sandbox service URL when --sandbox_backend=remote.")
    parser.add_argument("--output_json", default=None, help="Optional path to write full JSON evaluation report.")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASE_JSON", "TRAINED_JSON"),
        default=None,
        help="Compare two saved eval JSON reports with paired task-level bootstrap CI and McNemar test.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.compare:
        base_rep = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        trained_rep = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        diff = compare_eval_reports(base_rep, trained_rep)
        if args.output_json:
            out = Path(args.output_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(diff, indent=2) + "\n")
        return diff

    if not args.dataset or not args.model:
        raise SystemExit("--dataset and --model are required unless --compare is provided")

    tasks = load_eval_tasks(args.dataset, split=args.split)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    client = OpenAICompatClient(
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    report = evaluate_tasks(
        tasks,
        policy_fn=client,
        seeds=seeds,
        max_turns=args.max_turns,
        code_timeout=args.code_timeout,
        max_workers=args.max_workers,
        sandbox_backend=args.sandbox_backend,
        sandbox_url=args.sandbox_url,
        model_name=args.model,
        output_path=args.output_json,
    )
    sys.stdout.write(json.dumps(report["aggregate"], indent=2) + "\n")
    return report


if __name__ == "__main__":
    main()
