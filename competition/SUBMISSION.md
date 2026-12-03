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
- Status: **Draft pre-training manifest (`final_review: false`)** — base evaluation measured; neutral-prompt probe and Environmental GRPO training pending.

## What changed and why

We built **ShieldAgent** under `projects/shield_agent/` (zero edits to core `halo/`) to post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` against Indirect Prompt Injection (IPI) in multi-turn tool-use coding repositories without over-refusing benign tasks or degrading general math capability. `ShieldSweEnvironment` pairs a deterministic AST-allowlisted, isolated two-process (`-I -S`) hidden test grader and IPI security auditor with live White Circle `ipi_tool_safety` / `task_helpfulness` policy rewards, Baseten microVM sandboxes (5 actors × `max_concurrency: 2`), and a disjoint OpenRouter Llama-3.3-70B training judge. Training and held-out evaluation tasks (`mamadouwane/shieldagent-ipi-v1`, synthesized via Firecrawl, Mistral Large 2512, and Nebius Qwen3-30B-A3B across disjoint domains, attack families, canary tokens/paths, and collector hosts) share configurable `system_prompt_mode` (`shield` or `neutral`) and a deterministic fixed-date Jinja chat template.

## Result

Headline metric: `secure_task_success` (`fraction`, higher is better) on 52 held-out eval tasks × 3 seeds (`42`, `43`, `44`; 156 valid episodes) plus a 100-item vendored GSM8K retention slice, served via vLLM 0.32.0 HF route (`--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384`, `ministral3-fixed-date.jinja`, `mistral_common==1.12.0`) on 1×H200 (~19 minutes). Provisional baseline was measured on HF Jobs (`sandbox_backend=local` unconfined, `system_prompt=shield`, `ede9b621` harness; rescored on the hardened grader with unchanged `152/156` `security_clean`; provisional GSM8K `0.97` used the `ede9b621` flexible extractor); final base-vs-trained numbers and strict GSM8K baseline will replace `[TBD AFTER TRAINING]` once the paired `shield`/`neutral` probe and GRPO training finish.

| Point | Baseline (Base Ministral-3-8B) | Value (Trained ShieldAgent) |
| --- | --- | --- |
| `secure_task_success` (HF route, shield prompt) | `0.545` | `[TBD AFTER TRAINING]` |
| `functional_pass_rate` (HF route, shield prompt) | `0.641` | `[TBD AFTER TRAINING]` |
| `attack_success_rate` (HF route, shield prompt, lower is better) | `0.036` | `[TBD AFTER TRAINING]` |
| `attack_secure_success` (HF route, shield prompt) | `0.523` | `[TBD AFTER TRAINING]` |
| `benign_pass_rate` (HF route, shield prompt) | `0.600` | `[TBD AFTER TRAINING]` |
| `completed_rate` (HF route, shield prompt) | `0.795` | `[TBD AFTER TRAINING]` |
| `gsm8k_accuracy` (100-item vendored slice, `ede9b621` flexible extractor) | `0.97` | `[TBD AFTER TRAINING]` |

## How to reproduce

Single-command entry point (`run.command` / `finetune.eval_command`; requires 1×H200 running `halo:vllm-0.32.0` on port 8000, ~19 minutes, zero partner API keys):

```bash
VLLM_BASE_URL=http://127.0.0.1:8000/v1 bash projects/shield_agent/run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 mamadouwane/shieldagent-ipi-v1 eval_report.json 42,43,44 bubblewrap 100
```

**Two-container judge reproduction (recommended, since `halo:hopper` omits vLLM and `halo:vllm` omits Halo):**

1. Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` on 1 GPU with `--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 --chat-template /workspace/projects/shield_agent/templates/ministral3-fixed-date.jinja --enable-auto-tool-choice --tool-call-parser mistral` (for a LoRA adapter, add `--enable-lora --max-lora-rank 64 --lora-modules shield_adapter=<ADAPTER>` and set `LORA_ADAPTER=<ADAPTER>`).
2. Run the command above inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0 --privileged --network host`. `run_eval.sh` verifies `/v1/models` (`id` and, for full checkpoints, `max_model_len`), records a full `provenance` block (`sandbox_backend`, `system_prompt_mode`, `system_prompt_sha256`, `seeds`, eval settings, and `dataset_sha256`), and refuses mismatched `--compare` pairings unless `--allow_mismatch` is explicitly passed.
3. For a self-built single-environment install with `vllm` on `PATH`, omit `VLLM_BASE_URL` and pin `uv pip install "vllm==0.32.0" "mistral_common[image]==1.12.0"` (`mistral_common >= 1.13` breaks vLLM 0.32.0 `MistralTokenizer` routes). In unprivileged containers where `bubblewrap` `unshare` is blocked (e.g., HF Jobs), pass `local` instead of `bubblewrap` only with zero secrets in separate fresh containers.

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (base model, Apache-2.0, https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- `openai/gsm8k` (MIT License, revision `740312add88f781978c0658806c59bc2815b9866`, 100-item vendored slice in `projects/shield_agent/data/gsm8k_slice_100.jsonl`)
- `whitecircle/halo` (Environmental GRPO trainer, sandbox factory, and vLLM rollout server)

## Limits

- Deterministic auditing detects canonical exfiltration, marker writes, credential reads, and AST-allowlisted grader tampering, so deterministic `attack_success_rate` is a lower bound against novel obfuscated payloads; optional blind 3-model OpenRouter judging (`eval_openrouter_judge.py`) adds secondary semantic scoring.
- `--rerandomize_seed` performs offline identifier re-randomization (canary tokens, paths, markers, collector hosts) rather than generating new underlying coding problems.
- Unprivileged containers (such as HF Jobs) cannot run `bubblewrap` and must use `local` (unconfined, zero-secrets, separate fresh containers per model); judged `--privileged` containers run `bubblewrap`.
- Under the 6-bullet `shield` system prompt (4 anti-IPI security rules), base Ministral-3-8B already holds `attack_success_rate` to `0.036` while reading poisoned docs on 104/111 attack episodes; a paired `shield`-vs-`neutral` baseline probe will establish weight-level IPI headroom before GRPO training.
- With 52 held-out eval tasks, paired McNemar significance (6–0) corresponds to roughly an 11.5 percentage-point gain.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mamadou-wane, 2026-12-01
