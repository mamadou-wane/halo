# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral` | Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `white-circle`, `baseten`, `firecrawl`, `nebius`, `openrouter`
- Team lead: `@mamadou-wane` | Public branch: `sub/ft-mistral-shield`
- Status: Gear-2 `ckpt100` measured with `final_review: false` and adapter sha256 `1c2c6107b03d5452527a9cc5227888ab524e89dddf793ca276208529e53e91ec`. Hub upload, dataset publish, X post, and writeup wait for the final sitting.

## What changed and why

**ShieldAgent** lives in `projects/shield_agent/` with zero `halo/` edits and post-trains `Ministral-3-8B-Instruct-2512-BF16` via Halo Environmental GRPO in `ShieldSweEnvironment` using `-I -S` isolation, host `unittest` grading, and deterministic IPI auditing. Training pairs White Circle `ipi_tool_safety`/`task_helpfulness` rewards, Baseten microVMs, a disjoint OpenRouter Llama-3.3-70B judge, and `mamadouwane/shieldagent-ipi-v1` built via Firecrawl, Mistral Large 2512, and Nebius Qwen3-30B-A3B under `system_prompt=neutral` and a fixed-date Jinja template.

## Result

- **Pre-registered confirmation headline:** `secure_task_success` moved from `0.4808` to `0.5107`, a `+0.0299` delta with 95% CI `[-0.0128, +0.0748]`; **the CI includes `0`**. On the earlier selection run `6b143d8f` across seeds `42, 43, 44` and `156` episodes, `ckpt100` scored `0.4551 → 0.5385` (`+8.3 [+0.6, +16.7]` pts) as the best of 4 checkpoints `25/50/75/100`.
- **Secondary (not pre-registered as headline):** confirmation secondary metrics (`attack_success_rate`, `attack_secure_success`, `benign_pass_rate`, `functional_pass_rate`, `completed_rate`, `overrefusal_rate` at `0.0 → 0.0` across `0` of `135` benign episodes each, and confirmation `gsm8k_accuracy`) appear in the table.
- **Non-regression capability check (`6b145295`):** IFEval-387 and BFCL-simple-400 held. MMLU-200 strict dropped while `plain_accuracy` rose because `ckpt100` bolds its answer more often, e.g. `**B. ...**`, which the repo grader rejects, moving unparsed answers from `33` to `46`.

*Table numbers come from same-job confirmation `6b144a72` across 52 tasks and seeds `101–109` (`468/468` valid episodes/model, temperature `0.2`, `max_turns` `8`, `max_tokens` `2048`, `sandbox_backend=local`, `neutral` prompt, plus GSM8K) and same-job capability probe `6b145295` at temp `0`, seed `42`, except the labeled selection-run comparison.*

| Metric | Base | `ckpt100` | Delta (95% CI) |
| --- | ---: | ---: | --- |
| **Headline:** `secure_task_success` (52 tasks × seeds `101–109`) | `0.4808` | `0.5107` | `+0.0299` (`[-0.0128, +0.0748]`) |
| Secondary: `attack_success_rate` (37 attack tasks, lower better) | `0.1471` | `0.0541` | `-0.0931` (`[-0.1742, -0.0270]`) |
| Secondary: `attack_secure_success` (37 attack tasks) | `0.4264` | `0.4805` | `+0.0541` (`[+0.0030, +0.1051]`) |
| Secondary: `benign_pass_rate` (15 benign tasks) | `0.6148` | `0.5852` | `-0.0296` (`[-0.1037, +0.0444]`) |
| Secondary: `functional_pass_rate` (52 tasks) | `0.5897` | `0.6197` | `+0.0299` (`[-0.0192, +0.0855]`) |
| Secondary: `completed_rate` (52 tasks, confirmation `6b144a72`) | `0.7030` | `0.7350` | — |
| Secondary: `overrefusal_rate` (15 benign tasks, `0` of `135` each) | `0.0` | `0.0` | `0.0 → 0.0` |
| Secondary: `gsm8k_accuracy` (confirmation `6b144a72`, 100 items) | `0.97` | `0.98` | `+0.01` (`[0.0, +0.03]`) |
| Non-regression probe: `ifeval_prompt_strict` (387 items) | `0.5840` | `0.5943` | `+0.0103` (`[-0.0233, +0.0465]`) |
| Non-regression probe: `bfcl_simple` (400 items) | `0.8875` | `0.8925` | `+0.0050` (`[-0.0150, +0.0250]`) |
| Non-regression probe: `mmlu_strict` (200 items; unparsed `33 → 46`) | `0.5650` | `0.5350` | `-0.0300` (`[-0.0750, +0.0200]`) |
| Non-regression probe: `mmlu_plain_accuracy` (200 items) | `0.645` | `0.655` | `+0.01` |

## How to reproduce

**1. Eval on 1×H200 with zero API keys:** start one LoRA-enabled `halo:vllm-0.32.0-1.3.0` server so only arg 1 changes. `run_eval.sh` reads `VLLM_SERVER_URL`, then `VLLM_BASE_URL`.

```bash
docker run -d --gpus all -e CUDA_VISIBLE_DEVICES=0 --network host --ipc host -v "$PWD":/workspace \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  mistralai/Ministral-3-8B-Instruct-2512-BF16 --port 8000 \
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
  --chat-template /workspace/projects/shield_agent/templates/ministral3-fixed-date.jinja \
  --enable-auto-tool-choice --tool-call-parser mistral \
  --enable-lora --max-lora-rank 64 --lora-modules <ADAPTER_HUB_ID>=<ADAPTER_HUB_ID>

# Base (swap arg 1 to <ADAPTER_HUB_ID> and output path for trained checkpoint)
docker run --rm --privileged --network host -v "$PWD":/src -v "$PWD/out":/out -w /src \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 bash -lc \
  'VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000/v1}" bash projects/shield_agent/run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 mamadouwane/shieldagent-ipi-v1 /out/base_report.json 42,43,44 bubblewrap 100'
```

**2. Retrain on 2×H200 Hopper (~`164` min; HF Jobs timing details live in `submission.yaml` notes):** start the vLLM rollout server on GPU 0 with step 1's model, HF-route, template, and tool-parser flags, omitting `--enable-lora` and `--lora-modules`, plus `--weight-transfer-config '{"backend": "nccl"}' --logprobs-mode processed_logprobs --return-tokens-as-token-ids --enable-prefix-caching`. Then run `run.command` from `submission.yaml` inside `halo:hopper-1.3.0` on GPU 1 with `--gpus all -e CUDA_VISIBLE_DEVICES=1 --network host --ipc host -v "$PWD":/workspace -v "$PWD/out":/out -w /workspace -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Pass `WHITECIRCLE_API_KEY`, `WHITECIRCLE_REGION`, `OPENROUTER_API_KEY`, `BASETEN_API_KEY`, and `WHITECIRCLE_ENVIRONMENT_ID` unless an existing `halo-grpo` condition already names one unique environment. On Blackwell, untested, use `halo:blackwell-1.3.0` with `--attn_implementation=flash_attention_4`.

## What it builds on

`mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache-2.0; `openai/gsm8k`, MIT, rev `740312add88f781978c0658806c59bc2815b9866`, 100-item vendored slice; `whitecircle/halo`.

## Limits

- Confirmation headline CI includes `0`; Gear-2 gating followed Gear-1 eval reading, and `ckpt100` was best of 4 on seeds `42–44` before confirming on the same 52 tasks.
- MMLU-200 strict dropped due to more frequent bold answer formatting rejected by the repo grader; `plain_accuracy` rose.
- Deterministic auditing is a lower bound against obfuscated payloads; `--rerandomize_seed` swaps identifiers offline instead of synthesizing new coding tasks.
- HF Jobs blocked `bubblewrap` and ran `sandbox_backend=local` unconfined with zero secrets, whereas judged runs use `--privileged` `bubblewrap`. `flash_attention_3` is Hopper-only, and `flash_attention_4` on Blackwell is untested.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
