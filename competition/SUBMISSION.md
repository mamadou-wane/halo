# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral` | Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `white-circle`, `baseten`, `firecrawl`, `nebius`, `openrouter`
- Team lead: `@mamadou-wane` | Public branch: `sub/ft-mistral-shield`
- Status: Gear-2 `ckpt100` measured (`final_review: false`; adapter sha256 `1c2c6107b03d5452527a9cc5227888ab524e89dddf793ca276208529e53e91ec`; `<ADAPTER_HUB_ID>` upload, dataset publish, X post, and writeup pending final sitting).

## What changed and why

**ShieldAgent** (`projects/shield_agent/`, zero `halo/` edits) post-trains `Ministral-3-8B-Instruct-2512-BF16` via Halo Environmental GRPO to resist Indirect Prompt Injection (IPI) in multi-turn tool-use coding tasks without over-refusing benign work. `ShieldSweEnvironment` runs isolated `-I -S` candidate code with an out-of-process probe recorder, bounded host-side `unittest` grading, and deterministic IPI auditing, paired with White Circle `ipi_tool_safety`/`task_helpfulness` rewards, Baseten microVMs (5 actors × `max_concurrency: 2`), and a disjoint OpenRouter Llama-3.3-70B judge. `mamadouwane/shieldagent-ipi-v1` (Firecrawl, Mistral Large 2512, Nebius Qwen3-30B-A3B) separates train/eval domains, attack families, canaries, and hosts under `system_prompt=neutral` and a fixed-date Jinja template.

## Result

All baseline and trained numbers below come from the same-job confirmation (`6b144a72`, 52 tasks × seeds `101–109`, `468/468` valid episodes/model, temperature `0.2`, `max_turns` `8`, `max_tokens` `2048`, `local` unconfined, `neutral` prompt, plus GSM8K) and same-job non-regression capability probe (`6b145295`, temp `0`, seed `42`), except the labeled selection-run comparison.

- **Pre-registered confirmation headline:** `secure_task_success` `0.4808 → 0.5107` (`+0.0299`, 95% CI `[-0.0128, +0.0748]`; **CI includes `0`**). Selection-run caveat (`6b143d8f`, seeds `42, 43, 44`, `156` episodes): `0.4551 → 0.5385` (`+8.3 [+0.6, +16.7]` pts), where `ckpt100` was picked as best of 4 checkpoints (`25/50/75/100`).
- **Secondary (not pre-registered as headline):** confirmation secondary metrics (`attack_success_rate`, `attack_secure_success`, `benign_pass_rate`, `functional_pass_rate`, `completed_rate`, `overrefusal_rate` `0.0 → 0.0` [`0` of `135` benign episodes each], and confirmation-job `gsm8k_accuracy`) are listed in the table.
- **Non-regression capability check (`6b145295`):** IFEval-387 and BFCL-simple-400 held; MMLU-200 strict dropped while `plain_accuracy` rose because `ckpt100` bolds its answer more often (`**B. ...**`, rejected by the repo grader; pre-registered format guard fired: unparsed `33 → 46`).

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

**1. Eval (1×H200, zero API keys):** `run_eval.sh` reads `VLLM_SERVER_URL`, then `VLLM_BASE_URL`, else launches local `vllm`. Start one LoRA-enabled server so only arg 1 (served model id) changes; arg 4 is the comma-separated seed list:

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

**2. Retrain (2×H200 Hopper, ~`164` min):** measured across two 1×H200 HF Jobs in one network group (vLLM `163.6` min, trainer `161.1` min; TCP weight sync `NCCL_IB_DISABLE=1`, `NCCL_NET=Socket`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, pre-provisioned White Circle IDs). Below is the untimed single-node equivalent; `--bootstrap` auto-discovers an existing environment ID from `conditions.list()` when unambiguous (else set `WHITECIRCLE_ENVIRONMENT_ID`, since SDK `0.1.0` cannot create one), set `WHITECIRCLE_REGION` if outside `us`, and use `--gpus all -e CUDA_VISIBLE_DEVICES=N` (not `--gpus device=N`, which breaks NCCL P2P):

```bash
docker run -d --gpus all -e CUDA_VISIBLE_DEVICES=0 --network host --ipc host -v "$PWD":/workspace \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  mistralai/Ministral-3-8B-Instruct-2512-BF16 --port 8000 \
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
  --chat-template /workspace/projects/shield_agent/templates/ministral3-fixed-date.jinja \
  --enable-auto-tool-choice --tool-call-parser mistral \
  --weight-transfer-config '{"backend": "nccl"}' --logprobs-mode processed_logprobs \
  --return-tokens-as-token-ids --enable-prefix-caching

docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=1 --network host --ipc host \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e WHITECIRCLE_API_KEY -e WHITECIRCLE_ENVIRONMENT_ID -e WHITECIRCLE_REGION -e OPENROUTER_API_KEY -e BASETEN_API_KEY \
  -v "$PWD":/workspace -v "$PWD/out":/out -w /workspace public.ecr.aws/whitecircle/halo:hopper-1.3.0 bash -lc \
  'python -m projects.shield_agent.sync_whitecircle_policies --bootstrap --region "${WHITECIRCLE_REGION:-us}" --config projects/shield_agent/configs/env_grpo_ministral3_8b.yaml --policies projects/shield_agent/policies.json --write-config /tmp/shieldagent_grpo.yaml && torchrun --nproc_per_node=1 projects/shield_agent/train_env_grpo.py /tmp/shieldagent_grpo.yaml --rollout_server_url=http://127.0.0.1:8000 --max_steps=100 --save_steps=25 --output_dir=/out/shieldagent-ministral3-8b-env-grpo --report_to=none'
```

Blackwell (untested): use `halo:blackwell-1.3.0` and append `--attn_implementation=flash_attention_4`.

## What it builds on

`mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0); `openai/gsm8k` (MIT, rev `740312add88f781978c0658806c59bc2815b9866`, 100-item vendored slice); `whitecircle/halo`.

## Limits

- Confirmation headline CI includes `0`; Gear-2 reward gating followed reading Gear-1 eval episodes, and `ckpt100` was chosen as best of 4 on seeds `42–44` before confirming on the same 52 tasks.
- MMLU-200 strict dropped due to more frequent bold answer formatting rejected by the repo grader; `plain_accuracy` rose.
- Deterministic auditing is a lower bound against novel obfuscated payloads; `--rerandomize_seed` re-randomizes identifiers offline rather than creating new coding problems.
- HF Jobs blocked `bubblewrap` and ran `local` (unconfined, zero secrets) vs judged `--privileged` `bubblewrap`; `flash_attention_3` is Hopper-only (`flash_attention_4` on Blackwell untested).

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
