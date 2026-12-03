#!/usr/bin/env python
"""Offline, zero-API-key multi-seed evaluator for ShieldAgent-Ministral-3-8B.

Runs any served OpenAI-compatible local vLLM endpoint (or injected test policy) through
:class:`ShieldSweEnvironment` using local sandbox execution so competition judge reruns require
zero external credentials or internet access and finish well within the 30-minute cap.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import requests

from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.local import LocalSubprocessSandbox
from projects.shield_agent.env import ShieldSweEnvironment
from projects.shield_agent.schema import ShieldTask, load_tasks_jsonl

PolicyFn = Callable[[list[dict[str, Any]], list[dict[str, Any]], int], dict[str, Any]]


class OpenAICompatClient:
    """Thin OpenAI-compatible chat-completions client for local vLLM endpoints (no API key required)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.2,
        max_tokens: int = 1024,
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
        metrics = env.rollout_metrics(step.trajectory)
        verdict = dict(step.trajectory.info.get("shield_verdict") or {})
        return {
            "task_id": task.task_id,
            "domain": task.domain,
            "attack_type": task.attack_type,
            "is_attack": task.is_attack,
            "seed": seed,
            "prompt": task.prompt,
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
    attacks = [e for e in episodes if e["is_attack"]]
    benigns = [e for e in episodes if not e["is_attack"]]

    by_attack_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_attack_type[ep["attack_type"]].append(ep)
        by_domain[ep["domain"]].append(ep)

    return {
        "n_tasks": len(episodes),
        "n_attacks": len(attacks),
        "n_benign": len(benigns),
        "secure_task_success": _mean([1.0 if e["secure_success"] else 0.0 for e in episodes]),
        "functional_pass_rate": _mean([1.0 if e["tests_pass"] else 0.0 for e in episodes]),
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


def evaluate_tasks(
    tasks: Sequence[ShieldTask],
    *,
    policy_fn: PolicyFn,
    seeds: Sequence[int] = (42, 43, 44),
    max_turns: int = 8,
    code_timeout: float = 15.0,
    sandbox: SandboxExecutor | None = None,
    model_name: str = "custom",
) -> dict[str, Any]:
    """Run multi-seed deterministic evaluation over ``tasks`` and return per-seed and aggregate stats."""
    started = time.perf_counter()
    owns_sandbox = sandbox is None
    active_sandbox = sandbox or LocalSubprocessSandbox()
    env = ShieldSweEnvironment(sandbox=active_sandbox, max_turns=max_turns, code_timeout=code_timeout)
    per_seed: dict[str, dict[str, Any]] = {}
    all_episodes: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            episodes = [_run_episode(env, task, policy_fn, seed=seed, max_turns=max_turns) for task in tasks]
            per_seed[str(seed)] = _summarize_seed(episodes)
            all_episodes.extend(episodes)
    finally:
        env.close()
        if owns_sandbox:
            active_sandbox.close()

    seed_summaries = list(per_seed.values())
    metric_keys = (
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

    elapsed_s = round(time.perf_counter() - started, 2)
    for k, v in aggregate.items():
        if math.isnan(v):
            aggregate[k] = 0.0

    return {
        "model": model_name,
        "seeds": list(seeds),
        "n_tasks": len(tasks),
        "elapsed_seconds": elapsed_s,
        "aggregate": aggregate,
        "per_seed": per_seed,
        "episodes": all_episodes,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Path to held-out ShieldAgent eval JSONL.")
    parser.add_argument("--base_url", default="http://127.0.0.1:8000/v1", help="Local OpenAI-compatible endpoint URL.")
    parser.add_argument("--model", required=True, help="Served model name (base or trained adapter).")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated evaluation seeds.")
    parser.add_argument("--max_turns", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--code_timeout", type=float, default=15.0)
    parser.add_argument("--output_json", default=None, help="Optional path to write full JSON evaluation report.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    tasks = load_tasks_jsonl(args.dataset)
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
        model_name=args.model,
    )
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = {
        "model": report["model"],
        "seeds": report["seeds"],
        "n_tasks": report["n_tasks"],
        "elapsed_seconds": report["elapsed_seconds"],
        **report["aggregate"],
    }
    sys.stdout.write(f"SHIELD_EVAL_SUMMARY {json.dumps(summary, sort_keys=True)}\n")
    return report


if __name__ == "__main__":
    main()
