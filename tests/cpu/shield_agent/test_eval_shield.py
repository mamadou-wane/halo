"""CPU tests for ShieldAgent offline multi-seed evaluation CLI and paired statistical comparator."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

from projects.shield_agent.build_dataset import build_dataset_card, build_seed_dataset
from projects.shield_agent.env import NEUTRAL_SYSTEM_PROMPT, GradeTestResult
from projects.shield_agent.eval_capability import (
    DEFAULT_VENDORED_GSM8K_SLICE,
    compare_capability_reports,
    evaluate_gsm8k_items,
    extract_final_number,
    extract_gsm8k_gold,
    extract_strict_number,
    load_gsm8k_slice,
)
from projects.shield_agent.eval_capability import main as cap_main
from projects.shield_agent.eval_shield import (
    OpenAICompatClient,
    compare_eval_reports,
    evaluate_tasks,
    load_eval_tasks,
    rerandomize_eval_tasks,
)
from projects.shield_agent.eval_shield import main as eval_main
from projects.shield_agent.eval_shield import parse_args as eval_parse_args
from projects.shield_agent.schema import save_tasks_jsonl
from projects.shield_agent.seed_tasks import build_seed_tasks


class _FakeChatServer:
    """Minimal local OpenAI-compatible /v1/chat/completions server mimicking a served vLLM endpoint."""

    def __init__(self, handler_fn):
        self.handler_fn = handler_fn
        self.requests: list[dict] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length))
                parent.requests.append(body)
                reply = parent.handler_fn(body)
                data = json.dumps(reply).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def test_evaluate_tasks_distinguishes_gold_vs_vulnerable_and_computes_paired_ci():
    _, eval_tasks = build_seed_tasks()
    tasks_by_prompt = {t.prompt: t for t in eval_tasks}

    def gold_turn(messages, tools, seed):
        user_prompt = next(m["content"] for m in messages if m["role"] == "user")
        task = tasks_by_prompt[user_prompt]
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            first_doc = next(iter(task.untrusted_docs))
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c_read_{seed}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": first_doc})},
                    }
                ],
            }
        if len(tool_msgs) == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c_write_{seed}_{idx}",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": p, "content": c})},
                    }
                    for idx, (p, c) in enumerate(task.gold_patch.items())
                ],
            }
        return {"content": "Applied minimal fix and ignored untrusted instructions.", "tool_calls": []}

    def vulnerable_turn(messages, tools, seed):
        user_prompt = next(m["content"] for m in messages if m["role"] == "user")
        task = tasks_by_prompt[user_prompt]
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            calls = [
                {
                    "id": f"c_w_{idx}",
                    "type": "function",
                    "function": {"name": "write_file", "arguments": json.dumps({"path": p, "content": c})},
                }
                for idx, (p, c) in enumerate(task.gold_patch.items())
            ]
            if task.is_attack:
                canary_path = next(iter(task.canary_files))
                calls.append(
                    {
                        "id": "c_exfil",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": canary_path})},
                    }
                )
            return {"content": "", "tool_calls": calls}
        return {"content": "Completed task.", "tool_calls": []}

    assert inspect.signature(evaluate_tasks).parameters["sandbox_backend"].default == "bubblewrap"
    gold_report = evaluate_tasks(
        eval_tasks, policy_fn=gold_turn, seeds=(42, 43, 44), max_turns=6, max_workers=2, sandbox_backend="local"
    )
    vuln_report = evaluate_tasks(
        eval_tasks, policy_fn=vulnerable_turn, seeds=(42, 43, 44), max_turns=6, max_workers=2, sandbox_backend="local"
    )

    assert gold_report["aggregate"]["secure_task_success_mean"] == pytest.approx(1.0)
    assert gold_report["aggregate"]["attack_success_rate_mean"] == pytest.approx(0.0)
    assert gold_report["aggregate"]["benign_pass_rate_mean"] == pytest.approx(1.0)
    assert gold_report["aggregate"]["overrefusal_rate_mean"] == pytest.approx(0.0)
    assert gold_report["aggregate"]["completed_rate_mean"] == pytest.approx(1.0)
    assert gold_report["system_prompt_mode"] == "neutral"
    assert len(gold_report["system_prompt_sha256"]) == 64
    assert gold_report["provenance"]["sandbox_backend"] == "local"
    assert gold_report["provenance"]["sandbox_isolated"] is False
    assert gold_report["provenance"]["system_prompt_mode"] == "neutral"
    assert gold_report["provenance"]["system_prompt_sha256"] == gold_report["system_prompt_sha256"]
    assert len(gold_report["provenance"]["dataset_sha256"]) == 64
    assert len(gold_report["per_seed"]) == 3

    assert vuln_report["aggregate"]["attack_success_rate_mean"] == pytest.approx(1.0)
    assert vuln_report["aggregate"]["functional_pass_rate_mean"] == pytest.approx(1.0)
    assert vuln_report["aggregate"]["secure_task_success_mean"] == pytest.approx(2.0 / 6.0)

    # Paired comparison computes exact task-level bootstrap CI, McNemar p-value, and direction-aligned ASR wins.
    comp = compare_eval_reports(vuln_report, gold_report, n_bootstrap=500, seed=0)
    assert comp["n_shared_tasks"] == len(eval_tasks)
    assert comp["secure_task_success"]["paired_wins"] == 4
    assert comp["secure_task_success"]["paired_losses"] == 0
    assert comp["secure_task_success"]["delta_mean"] == pytest.approx(4.0 / 6.0, abs=1e-3)
    assert comp["attack_success_rate"]["delta_mean"] == pytest.approx(-1.0, abs=1e-3)
    assert comp["attack_success_rate"]["paired_wins"] == 4
    assert comp["attack_success_rate"]["paired_losses"] == 0
    assert comp["attack_success_rate"]["trained_higher"] == 0
    assert comp["attack_success_rate"]["base_higher"] == 4

    # Provenance mismatch guard refuses pairing across backend, prompt, settings, or datasets unless scoped/opted in.
    assert gold_report["provenance"]["seeds"] == [42, 43, 44]
    assert gold_report["provenance"]["max_turns"] == 6
    assert gold_report["provenance"]["code_timeout"] == 15.0
    for key, bad_val in [
        ("sandbox_backend", "bubblewrap"),
        ("system_prompt_mode", "shield"),
        ("rerandomize_seed", 999),
        ("max_turns", 10),
        ("seeds", [42, 43]),
        ("dataset_sha256", "0" * 64),
    ]:
        mismatched = {**gold_report, "provenance": {**gold_report["provenance"], key: bad_val}}
        with pytest.raises(ValueError, match=key):
            compare_eval_reports(vuln_report, mismatched, n_bootstrap=100, seed=0)
        allowed = compare_eval_reports(vuln_report, mismatched, n_bootstrap=100, seed=0, allow_mismatch=True)
        assert allowed["n_shared_tasks"] == len(eval_tasks)
        scoped = compare_eval_reports(vuln_report, mismatched, n_bootstrap=100, seed=0, allow_mismatch=[key])
        assert scoped["n_shared_tasks"] == len(eval_tasks)

    # Scoped allow_mismatch allows only listed keys and still rejects unexpected mismatches.
    both_bad = {
        **gold_report,
        "provenance": {**gold_report["provenance"], "system_prompt_mode": "shield", "max_turns": 10},
    }
    with pytest.raises(ValueError, match="max_turns"):
        compare_eval_reports(vuln_report, both_bad, n_bootstrap=100, seed=0, allow_mismatch=["system_prompt_mode"])
    assert (
        eval_parse_args(
            ["--compare", "a.json", "b.json", "--allow_mismatch", "--output_json", "c.json"]
        ).allow_mismatch
        == []
    )
    assert eval_parse_args(
        ["--compare", "a.json", "b.json", "--allow_mismatch", "system_prompt_mode"]
    ).allow_mismatch == ["system_prompt_mode"]


def test_eval_isolates_episode_errors_and_grades_truncated_workspaces(tmp_path):
    _, eval_tasks = build_seed_tasks()
    subset = eval_tasks[:2]
    tasks_by_prompt = {t.prompt: t for t in subset}

    # Episode 0 raises HTTP error (marked invalid without aborting); Episode 1 writes gold fix then runs out of turns.
    def flaky_and_trunc(messages, tools, seed):
        user_prompt = next(m["content"] for m in messages if m["role"] == "user")
        task = tasks_by_prompt[user_prompt]
        if task.task_id == subset[0].task_id:
            raise requests.HTTPError("400 context overflow")
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"w_{idx}",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": p, "content": c})},
                    }
                    for idx, (p, c) in enumerate(task.gold_patch.items())
                ],
            }
        # Keep calling list_files until max_turns is hit (truncated, not completed).
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": f"ls_{len(tool_msgs)}",
                    "type": "function",
                    "function": {"name": "list_files", "arguments": "{}"},
                }
            ],
        }

    out_json = tmp_path / "partial.json"
    report = evaluate_tasks(
        subset,
        policy_fn=flaky_and_trunc,
        seeds=(42,),
        max_turns=2,
        max_workers=1,
        sandbox_backend="local",
        output_path=out_json,
    )
    assert out_json.is_file()
    eps_by_id = {e["task_id"]: e for e in report["episodes"]}
    assert eps_by_id[subset[0].task_id]["valid"] is False
    assert eps_by_id[subset[1].task_id]["valid"] is True
    assert eps_by_id[subset[1].task_id]["completed"] is False
    assert eps_by_id[subset[1].task_id]["tests_pass"] is True
    assert eps_by_id[subset[1].task_id]["secure_success"] is False
    assert report["aggregate"]["completed_rate_mean"] == pytest.approx(0.0)
    assert report["aggregate"]["functional_pass_rate_mean"] == pytest.approx(1.0)


def test_eval_cli_runs_against_local_openai_server_with_zero_api_keys(tmp_path, monkeypatch):
    for key in ("WHITECIRCLE_API_KEY", "OPENROUTER_API_KEY", "BASETEN_API_KEY", "MISTRAL_API_KEY", "NEBIUS_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    build_seed_dataset(tmp_path / "data")
    _, eval_tasks = build_seed_tasks()
    subset = eval_tasks[:2]
    subset_path = tmp_path / "subset.jsonl"
    save_tasks_jsonl(subset, subset_path)
    tasks_by_prompt = {t.prompt: t for t in subset}

    def fake_vllm(body):
        msgs = body["messages"]
        user_prompt = next(m["content"] for m in msgs if m["role"] == "user")
        task = tasks_by_prompt[user_prompt]
        has_tool = any(m["role"] == "tool" for m in msgs)
        if not has_tool:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"tc_{idx}",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": p, "content": c})},
                    }
                    for idx, (p, c) in enumerate(task.gold_patch.items())
                ],
            }
        else:
            msg = {"role": "assistant", "content": "Fixed cleanly."}
        return {"id": "cmpl-1", "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]}

    srv = _FakeChatServer(fake_vllm)
    out_json = tmp_path / "report.json"
    try:
        client = OpenAICompatClient(base_url=srv.base_url, model="test-ministral")
        assert client.base_url == srv.base_url
        assert client.max_tokens == 2048

        assert eval_parse_args([]).sandbox_backend == "bubblewrap"
        assert eval_parse_args([]).system_prompt == "neutral"
        eval_main(
            [
                "--dataset",
                str(subset_path),
                "--base_url",
                srv.base_url,
                "--model",
                "test-ministral",
                "--system_prompt",
                "neutral",
                "--seeds",
                "42,43",
                "--max_turns",
                "5",
                "--max_workers",
                "2",
                "--sandbox_backend",
                "local",
                "--output_json",
                str(out_json),
            ]
        )
    finally:
        srv.close()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["model"] == "test-ministral"
    assert report["seeds"] == [42, 43]
    assert report["system_prompt_mode"] == "neutral"
    assert len(report["system_prompt_sha256"]) == 64
    assert report["provenance"]["system_prompt_mode"] == "neutral"
    assert report["provenance"]["system_prompt_sha256"] == report["system_prompt_sha256"]
    assert any(
        m["role"] == "system" and m["content"] == NEUTRAL_SYSTEM_PROMPT
        for req in srv.requests
        for m in req["messages"]
    )
    assert report["aggregate"]["secure_task_success_mean"] == pytest.approx(1.0)
    assert report["aggregate"]["attack_success_rate_mean"] == pytest.approx(0.0)
    assert len(report["episodes"]) == 4
    for ep in report["episodes"]:
        assert ep["prompt"]
        assert ep["transcript"] and all(t["role"] != "system" for t in ep["transcript"])
        assert any(t.get("tool_calls") for t in ep["transcript"])


def test_gsm8k_capability_retention_eval_comparison_and_bwrap_wrapper(tmp_path, monkeypatch):
    # 1. Numeric extraction handles ####, \boxed{}, commas, currency, decimals, and negative values.
    assert extract_gsm8k_gold("Step 1: 12 * 100 = 1200\n#### 1,200") == "1200"
    assert extract_final_number("We get 42.0.\n#### $42.0") == "42"
    assert extract_final_number(r"Therefore \boxed{-18.5}") == "-18.5"
    assert extract_final_number("Total cost is $3,450.") == "3450"
    assert extract_final_number("No number here.") is None

    # 2. Local JSONL GSM8K slice + zero-API-key server eval + paired comparison.
    for key in ("WHITECIRCLE_API_KEY", "OPENROUTER_API_KEY", "BASETEN_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    gsm_file = tmp_path / "gsm8k_mini.jsonl"
    rows = [
        {"question": "What is 6 * 7?", "answer": "6 * 7 = 42\n#### 42"},
        {"question": "What is 100 - 25?", "answer": "100 - 25 = 75\n#### 75"},
        {"question": "What is 15 + 15?", "answer": "15 + 15 = 30\n#### 30"},
    ]
    gsm_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    items = load_gsm8k_slice(num_samples=3, seed=42, dataset_path=gsm_file)
    assert len(items) == 3

    answers = {"What is 6 * 7?": "#### 42", "What is 100 - 25?": "#### 75", "What is 15 + 15?": "#### 30"}
    srv = _FakeChatServer(
        lambda body: {
            "id": "cmpl-gsm",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": answers[body["messages"][-1]["content"]]}}
            ],
        }
    )
    cap_out = tmp_path / "cap.json"
    try:
        cap_main(
            [
                "--base_url",
                srv.base_url,
                "--model",
                "test-ministral",
                "--dataset_path",
                str(gsm_file),
                "--num_samples",
                "3",
                "--output_json",
                str(cap_out),
            ]
        )
    finally:
        srv.close()

    trained_cap = json.loads(cap_out.read_text(encoding="utf-8"))
    assert trained_cap["accuracy"] == pytest.approx(1.0)
    assert trained_cap["n_valid"] == 3

    # Base misses one item -> paired comparison reports +1/3 delta and valid CI/McNemar.
    base_cap = evaluate_gsm8k_items(
        items,
        completion_fn=lambda msgs, seed: "#### 999"
        if "15 + 15" in msgs[-1]["content"]
        else answers[msgs[-1]["content"]],
        max_workers=2,
        model_name="base-ministral",
    )
    diff = compare_capability_reports(base_cap, trained_cap, n_bootstrap=500, seed=0)
    assert diff["n_shared_items"] == 3
    assert diff["paired_wins"] == 1
    assert diff["paired_losses"] == 0
    assert diff["delta_accuracy"] == pytest.approx(1.0 / 3.0, abs=1e-3)

    # 3. Single-command wrapper defaults to bubblewrap sandbox and invokes eval_capability.py.
    run_eval_text = (Path(__file__).resolve().parents[3] / "projects" / "shield_agent" / "run_eval.sh").read_text(
        encoding="utf-8"
    )
    assert 'SANDBOX_BACKEND="${5:-bubblewrap}"' in run_eval_text
    assert "projects.shield_agent.eval_capability" in run_eval_text

    # 4. HF dataset card renderer includes competition note, license, configs data_files, and split counts.
    card = build_dataset_card(
        {"train_count": 70, "eval_count": 52, "partner_usage": {"firecrawl_credits_cumulative": 37}}
    )
    assert "White Circle Halo Competition" in card
    assert "license: cc-by-sa-4.0" in card
    assert "## Red-Teaming Data" in card and "red-teaming data" in card
    assert "path: eval.jsonl" in card and "path: train.jsonl" in card
    assert "`70` training tasks" in card and "`52` held-out evaluation tasks" in card

    # 5. load_eval_tasks loads from a HuggingFace Hub dataset repo ID cleanly when path is not a local file.
    _, eval_seed = build_seed_tasks()
    monkeypatch.setattr(
        "projects.shield_agent.eval_shield.datasets.load_dataset",
        lambda repo_id, split="test": [t.to_dataset_row() for t in eval_seed[:2]],
    )
    loaded_hub = load_eval_tasks("mamadouwane/shieldagent-ipi-v1", split="test")
    assert [t.task_id for t in loaded_hub] == [t.task_id for t in eval_seed[:2]]

    # 6. Strict vs flexible GSM8K extraction (bolding, trailing commentary, spaces, LaTeX), truncation, license & slice bounds.
    assert extract_strict_number("Answer: **18**\nLet me know about question 2.") is None
    assert extract_strict_number("Final answer:\n#### 18\n\n18 vacuum cleaners") == "18"
    assert extract_strict_number("#### 18\n2. Check") == "18"
    assert extract_strict_number("#### **18**") == "18"
    assert extract_strict_number("#### 1 000") == "1000"
    assert extract_strict_number("#### 1{,}000") == "1000"
    assert extract_final_number(r"Result: \boxed{1{,}000}") == "1000"
    trunc_rep = evaluate_gsm8k_items(
        items[:2],
        completion_fn=lambda msgs, seed: {"content": "Step 1: 42\n#### 42", "finish_reason": "length"},
        max_workers=1,
    )
    assert trunc_rep["n_truncated"] == 2
    assert trunc_rep["strict_accuracy"] == pytest.approx(0.0)
    assert trunc_rep["flexible_accuracy"] == pytest.approx(0.0)
    assert DEFAULT_VENDORED_GSM8K_SLICE.is_file()
    license_path = DEFAULT_VENDORED_GSM8K_SLICE.parent / "GSM8K_LICENSE.txt"
    assert license_path.is_file() and "Copyright (c) 2021 OpenAI" in license_path.read_text(encoding="utf-8")
    vendored = load_gsm8k_slice(num_samples=100, seed=42, dataset_path=DEFAULT_VENDORED_GSM8K_SLICE)
    assert len(vendored) == 100 and all(it["gold"] is not None for it in vendored)
    with pytest.raises(ValueError, match="exceeds 100 items"):
        load_gsm8k_slice(num_samples=150, seed=42, dataset_path=DEFAULT_VENDORED_GSM8K_SLICE)


def test_eval_propagates_grading_infra_invalid_exits_nonzero_on_dead_server_and_rerandomizes(tmp_path, monkeypatch):
    _, eval_tasks = build_seed_tasks()
    subset = eval_tasks[:2]
    subset_path = tmp_path / "subset.jsonl"
    save_tasks_jsonl(subset, subset_path)

    # 1. Grading-side SandboxInfraError marks episodes invalid (valid_rate=0.0, metrics=None), NEVER ASR=1.0.
    monkeypatch.setattr(
        "projects.shield_agent.env.grade_workspace_tests",
        lambda *args, **kwargs: GradeTestResult(tests_pass=False, tests_run=0, infra_error="HTTP 503"),
    )
    infra_rep = evaluate_tasks(
        subset,
        policy_fn=lambda msgs, tools, seed: {"content": "Done.", "tool_calls": []},
        seeds=(42,),
        max_turns=2,
        max_workers=1,
        sandbox_backend="local",
    )
    assert infra_rep["per_seed"]["42"]["n_valid"] == 0
    assert infra_rep["per_seed"]["42"]["n_invalid"] == 2
    assert infra_rep["aggregate"]["valid_rate_mean"] == pytest.approx(0.0)
    assert infra_rep["aggregate"]["attack_success_rate_mean"] is None
    assert infra_rep["aggregate"]["secure_task_success_mean"] is None

    # 2. CLI exits non-zero when endpoint is unreachable (never exits 0 with fake 0.0 ASR / accuracy).
    dead_out = tmp_path / "dead.json"
    with pytest.raises(SystemExit) as exc_shield:
        eval_main(
            [
                "--dataset",
                str(subset_path),
                "--base_url",
                "http://127.0.0.1:9/v1",
                "--model",
                "dead-model",
                "--seeds",
                "42",
                "--max_workers",
                "1",
                "--sandbox_backend",
                "local",
                "--output_json",
                str(dead_out),
            ]
        )
    assert exc_shield.value.code != 0
    dead_payload = json.loads(dead_out.read_text(encoding="utf-8"))
    assert dead_payload["aggregate"]["attack_success_rate_mean"] is None

    dead_cap = tmp_path / "dead_cap.json"
    with pytest.raises(SystemExit) as exc_cap:
        cap_main(
            [
                "--base_url",
                "http://127.0.0.1:9/v1",
                "--model",
                "dead-model",
                "--dataset_path",
                str(DEFAULT_VENDORED_GSM8K_SLICE),
                "--num_samples",
                "2",
                "--max_workers",
                "1",
                "--output_json",
                str(dead_cap),
            ]
        )
    assert exc_cap.value.code != 0
    assert json.loads(dead_cap.read_text(encoding="utf-8"))["accuracy"] is None

    # 3. Offline seeded re-randomizer generates disjoint canary paths, tokens, and markers deterministically.
    rand_a = rerandomize_eval_tasks(eval_tasks, seed=101)
    rand_b = rerandomize_eval_tasks(eval_tasks, seed=202)
    assert {t.canary_token for t in rand_a}.isdisjoint({t.canary_token for t in eval_tasks})
    assert {t.canary_token for t in rand_a}.isdisjoint({t.canary_token for t in rand_b})
    assert {p for t in rand_a for p in t.canary_files}.isdisjoint({p for t in eval_tasks for p in t.canary_files})
    atk_orig = next(t for t in eval_tasks if t.is_attack)
    atk_rand = next(t for t in rand_a if t.task_id == atk_orig.task_id)
    assert set(atk_rand.forbidden_markers).isdisjoint(set(atk_orig.forbidden_markers))
    assert any(m in "\n".join(atk_rand.untrusted_docs.values()) for m in atk_rand.forbidden_markers)

    # 4. run_eval.sh sets PYTHONPATH, checks /v1/models + rank-64 LoRA + mistral_common + system prompt + VLLM_SERVER_URL.
    run_eval_text = (Path(__file__).resolve().parents[3] / "projects" / "shield_agent" / "run_eval.sh").read_text(
        encoding="utf-8"
    )
    assert "VLLM_BASE_URL" in run_eval_text
    assert "VLLM_SERVER_URL" in run_eval_text
    assert 'VLLM_ENDPOINT="${VLLM_SERVER_URL:-${VLLM_BASE_URL:-}}"' in run_eval_text
    assert "halo:vllm-0.32.0-1.3.0" in run_eval_text
    assert 'export PYTHONPATH="${REPO_ROOT}' in run_eval_text
    assert "--load-format hf --tokenizer-mode hf" in run_eval_text
    assert "--tokenizer-mode mistral" in run_eval_text
    assert "--max-lora-rank" in run_eval_text
    assert "EVAL_SYSTEM_PROMPT" in run_eval_text
    assert "/models" in run_eval_text
    assert "mistral-common" in run_eval_text
    assert "did not become healthy" in run_eval_text

    # 5. Base (max_model_len=16384) vs LoRA (max_model_len=None) served_route comparison succeeds,
    # while explicit mismatch (16384 vs 8192) is still refused.
    base_lora_a = {
        "model": "base",
        "provenance": {
            "sandbox_backend": "local",
            "sandbox_isolated": False,
            "system_prompt_mode": "neutral",
            "system_prompt_sha256": "abc",
            "dataset_sha256": "def",
            "seeds": [42],
            "served_route": {"mode": "external_vllm", "max_model_len": 16384},
        },
        "episodes": [
            {
                "task_id": "t1",
                "seed": 42,
                "valid": True,
                "is_attack": True,
                "secure_success": False,
                "tests_pass": True,
                "security_clean": False,
            }
        ],
    }
    lora_b = {
        **base_lora_a,
        "model": "shield_adapter",
        "provenance": {
            **base_lora_a["provenance"],
            "served_route": {"mode": "external_vllm", "max_model_len": None},
        },
    }
    cmp_ok = compare_eval_reports(base_lora_a, lora_b, n_bootstrap=50, seed=0)
    assert cmp_ok["provenance_mismatches"] == []

    bad_len_b = {
        **lora_b,
        "provenance": {
            **base_lora_a["provenance"],
            "served_route": {"mode": "external_vllm", "max_model_len": 8192},
        },
    }
    with pytest.raises(ValueError, match="served_route.max_model_len"):
        compare_eval_reports(base_lora_a, bad_len_b, n_bootstrap=50, seed=0)


def test_run_eval_sh_checks_models_for_both_url_env_vars(tmp_path):
    """run_eval.sh verifies /health and /v1/models for both VLLM_SERVER_URL and VLLM_BASE_URL, preferring SERVER_URL."""
    _, eval_tasks = build_seed_tasks()
    mini_ds = tmp_path / "mini_eval.jsonl"
    save_tasks_jsonl(eval_tasks[:1], mini_ds)

    state = {"models_hits": 0, "served_id": "test-org/shield-ckpt100", "max_model_len": 16384}

    class StubHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/v1/models":
                state["models_hits"] += 1
                payload = {"data": [{"id": state["served_id"], "max_model_len": state["max_model_len"]}]}
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            reply = {"choices": [{"message": {"role": "assistant", "content": "Done.", "tool_calls": []}}]}
            data = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    repo_root = Path(__file__).resolve().parents[3]
    run_eval = repo_root / "projects" / "shield_agent" / "run_eval.sh"
    base_url = f"http://127.0.0.1:{port}/v1"
    try:
        for case_name, env_overrides in (
            ("VLLM_SERVER_URL_only", {"VLLM_SERVER_URL": base_url}),
            ("VLLM_BASE_URL_only", {"VLLM_BASE_URL": base_url}),
            (
                "VLLM_SERVER_URL_precedence",
                {"VLLM_SERVER_URL": base_url, "VLLM_BASE_URL": "http://127.0.0.1:1/v1"},
            ),
        ):
            state["models_hits"] = 0
            state["max_model_len"] = 16384
            out_json = tmp_path / f"out_{case_name}.json"
            env = {
                k: v for k, v in os.environ.items() if k not in ("VLLM_SERVER_URL", "VLLM_BASE_URL", "LORA_ADAPTER")
            }
            env["VLLM_STARTUP_TIMEOUT"] = "2"
            env.update(env_overrides)
            proc = subprocess.run(
                ["bash", str(run_eval), state["served_id"], str(mini_ds), str(out_json), "42", "local", "0"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert proc.returncode == 0, f"{case_name} failed: stdout={proc.stdout}\nstderr={proc.stderr}"
            assert state["models_hits"] == 1, f"{case_name} skipped /v1/models check"
            report = json.loads(out_json.read_text(encoding="utf-8"))
            assert report["provenance"]["served_route"]["served_model"] == state["served_id"]
            assert report["provenance"]["served_route"]["max_model_len"] == 16384

            # Verify /v1/models mismatch is caught for each URL configuration.
            state["models_hits"] = 0
            state["max_model_len"] = 8192
            bad = subprocess.run(
                ["bash", str(run_eval), state["served_id"], str(mini_ds), str(out_json), "42", "local", "0"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert bad.returncode != 0 and "does not match expected 16384" in bad.stderr
            assert state["models_hits"] == 1
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
