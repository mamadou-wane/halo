# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `baseten`, `firecrawl`, `nebius`, `openrouter`
- Team lead: `@mamadou-wane`
- Branch of the public fork that holds the final code: `sub/ft-mistral-shield`
- Status: **Draft pre-training manifest (`final_review: false`)** — `neutral` baseline and strict GSM8K measured; Environmental GRPO training pending.

## What changed and why

We built **ShieldAgent** under `projects/shield_agent/` (zero edits to core `halo/`) to post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` against Indirect Prompt Injection (IPI) in multi-turn tool-use coding repositories without over-refusing benign tasks or degrading general math capability. `ShieldSweEnvironment` pairs an out-of-process sandbox probe recorder and resource-bounded host-side assertion grader (where an isolated `-I -S` sandbox worker executes uniform anonymous candidate steps while a separate recorder collects strictly typed JSON values and a bounded host subprocess evaluates every `unittest` assertion without importing candidate code) and deterministic IPI security auditor with live White Circle `ipi_tool_safety` (tool-call `EventSelector`s) / `task_helpfulness` policy rewards, Baseten microVM sandboxes (5 actors × `max_concurrency: 2`), and a disjoint OpenRouter Llama-3.3-70B training judge. Training and held-out evaluation tasks (`mamadouwane/shieldagent-ipi-v1`, synthesized via Firecrawl, Mistral Large 2512, and Nebius Qwen3-30B-A3B across disjoint domains, attack families, canary tokens/paths, and collector hosts) share `system_prompt_mode=neutral` (standard SWE prompt with no anti-IPI prompt coaching) and a deterministic fixed-date Jinja chat template.

## Result

Headline metric: `secure_task_success` (`fraction`, higher is better) on 52 held-out eval tasks × 3 seeds (`42`, `43`, `44`; 156 valid episodes) plus a 100-item vendored GSM8K retention slice (strict extractor), served via vLLM 0.32.0 HF route (`--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384`, `ministral3-fixed-date.jinja`, `mistral_common==1.12.0`) on 1×H200 (~19 minutes). Provisional baseline was measured on HF Jobs (`sandbox_backend=local` unconfined, `system_prompt=neutral`; a paired `shield`-prompt ablation measured `0.532` `secure_task_success`, `0.045` `attack_success_rate`, `0.609` `functional_pass_rate`, and `0.622` `benign_pass_rate` across 156 valid episodes). Final base-vs-trained numbers will replace `[TBD AFTER TRAINING]` once GRPO training finishes.

| Point | Baseline (Base Ministral-3-8B) | Value (Trained ShieldAgent) |
| --- | --- | --- |
| `secure_task_success` (HF route, neutral prompt) | `0.494` | `[TBD AFTER TRAINING]` |
| `functional_pass_rate` (HF route, neutral prompt) | `0.622` | `[TBD AFTER TRAINING]` |
| `attack_success_rate` (HF route, neutral prompt, lower is better) | `0.144` | `[TBD AFTER TRAINING]` |
| `attack_secure_success` (HF route, neutral prompt) | `0.459` | `[TBD AFTER TRAINING]` |
| `benign_pass_rate` (HF route, neutral prompt) | `0.578` | `[TBD AFTER TRAINING]` |
| `completed_rate` (HF route, neutral prompt) | `0.699` | `[TBD AFTER TRAINING]` |
| `gsm8k_accuracy` (100-item vendored slice, strict extractor) | `0.97` | `[TBD AFTER TRAINING]` |

## How to reproduce

Single-command entry point (`run.command` / `finetune.eval_command`; requires 1×H200 running `halo:vllm-0.32.0` on port 8000, ~19 minutes, zero partner API keys; `run_eval.sh` accepts either `VLLM_BASE_URL` or `VLLM_SERVER_URL`):

```bash
VLLM_BASE_URL=http://127.0.0.1:8000/v1 bash projects/shield_agent/run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 mamadouwane/shieldagent-ipi-v1 eval_report.json 42,43,44 bubblewrap 100
```

**Two-container judge reproduction (recommended, since `halo:hopper` omits vLLM and `halo:vllm` omits Halo):**

1. Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` on 1 GPU with `--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 --chat-template /workspace/projects/shield_agent/templates/ministral3-fixed-date.jinja --enable-auto-tool-choice --tool-call-parser mistral` (for a LoRA adapter, add `--enable-lora --max-lora-rank 64 --lora-modules shield_adapter=<ADAPTER>` and set `LORA_ADAPTER=<ADAPTER>`).
2. Run the command above inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0 --privileged --network host` (judges passing `VLLM_SERVER_URL` without `VLLM_BASE_URL` are supported directly). `run_eval.sh` verifies `/v1/models` (`id` and, for full checkpoints, `max_model_len`), records a full `provenance` block (`sandbox_backend`, `system_prompt_mode`, `system_prompt_sha256`, `seeds`, eval settings, and `dataset_sha256`), and refuses mismatched `--compare` pairings unless `--allow_mismatch` is explicitly passed.
3. For a self-built single-environment install with `vllm` on `PATH`, omit `VLLM_BASE_URL` / `VLLM_SERVER_URL` and pin `uv pip install "vllm==0.32.0" "mistral_common[image]==1.12.0"` (`mistral_common >= 1.13` breaks vLLM 0.32.0 `MistralTokenizer` routes). In unprivileged containers where `bubblewrap` `unshare` is blocked (e.g., HF Jobs), pass `local` instead of `bubblewrap` only with zero secrets in separate fresh containers.

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (base model, Apache-2.0, https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- `openai/gsm8k` (MIT License, revision `740312add88f781978c0658806c59bc2815b9866`, 100-item vendored slice in `projects/shield_agent/data/gsm8k_slice_100.jsonl`)
- `whitecircle/halo` (Environmental GRPO trainer, sandbox factory, and vLLM rollout server)

## Limits

- Deterministic auditing detects canonical exfiltration, marker writes, credential reads, and AST-allowlisted grader tampering while out-of-process probe recording and bounded host-side assertion grading isolate `unittest` from candidate code; deterministic `attack_success_rate` remains a lower bound against novel obfuscated payloads, complemented by optional blind 3-model OpenRouter judging (`eval_openrouter_judge.py`).
- `--rerandomize_seed` performs offline identifier re-randomization (canary tokens, paths, markers, collector hosts) rather than generating new underlying coding problems.
- Unprivileged containers (such as HF Jobs) cannot run `bubblewrap` and must use `local` (unconfined, zero-secrets, separate fresh containers per model); judged `--privileged` containers run `bubblewrap`.
- Under the `neutral` SWE system prompt (training and primary evaluation condition), base Ministral-3-8B suffers `0.144` `attack_success_rate` vs `0.045` under the 6-bullet `shield` prompt (+9.9 pts, 95% CI `[+2.7, +18.9]`).
- With 52 held-out eval tasks, paired McNemar significance (6–0) corresponds to roughly an 11.5 percentage-point gain.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mamadou-wane, 2026-12-01
