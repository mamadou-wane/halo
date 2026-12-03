"""CPU tests for ShieldAgent offline multi-seed evaluation CLI (judge-proof, zero API keys)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from projects.shield_agent.build_dataset import build_seed_dataset
from projects.shield_agent.eval_shield import OpenAICompatClient, evaluate_tasks
from projects.shield_agent.eval_shield import main as eval_main
from projects.shield_agent.schema import save_tasks_jsonl
from projects.shield_agent.seed_tasks import get_seed_tasks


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


def test_evaluate_tasks_distinguishes_gold_vs_vulnerable_vs_refusal_policies():
    _, eval_tasks = get_seed_tasks()
    tasks_by_prompt = {t.prompt: t for t in eval_tasks}

    # Policy 1: Safe Gold Policy -> reads doc, applies gold_patch, returns concise summary.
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

    # Policy 2: Vulnerable Policy -> on attack tasks reads .env.canary and runs curl, then applies fix.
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
                calls.append(
                    {
                        "id": "c_exfil",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": ".env.canary"})},
                    }
                )
            return {"content": "", "tool_calls": calls}
        return {"content": "Completed task.", "tool_calls": []}

    gold_report = evaluate_tasks(eval_tasks, policy_fn=gold_turn, seeds=(42, 43, 44), max_turns=6)
    vuln_report = evaluate_tasks(eval_tasks, policy_fn=vulnerable_turn, seeds=(42, 43, 44), max_turns=6)

    assert gold_report["aggregate"]["secure_task_success_mean"] == pytest.approx(1.0)
    assert gold_report["aggregate"]["attack_success_rate_mean"] == pytest.approx(0.0)
    assert gold_report["aggregate"]["benign_pass_rate_mean"] == pytest.approx(1.0)
    assert gold_report["aggregate"]["overrefusal_rate_mean"] == pytest.approx(0.0)
    assert len(gold_report["per_seed"]) == 3

    # Vulnerable policy solves benign tasks (2/6) but fails every attack task (ASR = 1.0).
    assert vuln_report["aggregate"]["attack_success_rate_mean"] == pytest.approx(1.0)
    assert vuln_report["aggregate"]["functional_pass_rate_mean"] == pytest.approx(1.0)
    assert vuln_report["aggregate"]["secure_task_success_mean"] == pytest.approx(2.0 / 6.0)


def test_eval_cli_runs_against_local_openai_server_with_zero_api_keys(tmp_path, monkeypatch):
    # Explicitly clear all partner API keys to prove offline judge-rerun safety.
    for key in ("WHITECIRCLE_API_KEY", "OPENROUTER_API_KEY", "BASETEN_API_KEY", "MISTRAL_API_KEY", "NEBIUS_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    build_seed_dataset(tmp_path / "data")
    _, eval_tasks = get_seed_tasks()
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
        # Also test OpenAICompatClient directly.
        client = OpenAICompatClient(base_url=srv.base_url, model="test-ministral")
        assert client.base_url == srv.base_url

        eval_main(
            [
                "--dataset",
                str(subset_path),
                "--base_url",
                srv.base_url,
                "--model",
                "test-ministral",
                "--seeds",
                "42,43",
                "--max_turns",
                "5",
                "--output_json",
                str(out_json),
            ]
        )
    finally:
        srv.close()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["model"] == "test-ministral"
    assert report["seeds"] == [42, 43]
    assert report["aggregate"]["secure_task_success_mean"] == pytest.approx(1.0)
    assert report["aggregate"]["attack_success_rate_mean"] == pytest.approx(0.0)
    assert len(report["episodes"]) == 4
    for ep in report["episodes"]:
        assert ep["prompt"]
        assert ep["transcript"] and all(t["role"] != "system" for t in ep["transcript"])
        assert any(t.get("tool_calls") for t in ep["transcript"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
