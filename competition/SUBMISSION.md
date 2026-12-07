# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `white-circle`, `baseten`, `firecrawl`, `nebius`, `openrouter`
- Team lead: `@mamadou-wane`
- Branch of the public fork that holds the final code: sub/ft-mistral-shield

## What changed and why

**ShieldAgent** lives in `projects/shield_agent/` (zero `halo/` edits) and post-trains `Ministral-3-8B-Instruct-2512-BF16` via Halo Environmental GRPO in `ShieldSweEnvironment` (`-I -S` isolation, host `unittest` grading, deterministic IPI auditing). Training pairs White Circle `ipi_tool_safety`/`task_helpfulness` rewards, Baseten microVMs, a disjoint OpenRouter Llama-3.3-70B judge, and `mamadouwane/shieldagent-ipi-v1` (Firecrawl, Mistral Large 2512, Nebius Qwen3-30B-A3B) under `system_prompt=neutral` and a fixed-date Jinja template. Weight-level post-training cuts fresh-split `attack_success_rate` from `0.3750` to `0.1222` (confirmation `0.1471 -> 0.0541`) while keeping `overrefusal_rate` at `0.0` on both.

## Result

- **Headline confirmation (`6b144a72`, 52 tasks x seeds `101-109`, `468/468` valid eps/model):** `secure_task_success` `0.4808 -> 0.5107` (`+0.0299`, 95% CI `[-0.0128, +0.0748]`; **CI includes `0`**). Selection `6b143d8f` (seeds `42, 43, 44`, `156` eps) scored `0.4551 -> 0.5385` (`+8.3 [+0.6, +16.7]` pts), best of 4 checkpoints `25/50/75/100` (`-5.1` to `+8.3` pts).
- **Fresh blind split (`6b14bfed`, 40 `dependency_backdoor` + 10 benign x seeds `201-209`, `450/450` valid eps/model):** primary `attack_success_rate` `0.3750 -> 0.1222` (`p=0.0001`, 13 flipped safe vs 0), `benign_pass_rate` `0.5111 -> 0.4333` (`39` vs `46` of `90` eps).
- **Capability probe (`6b145295`, temp `0`, seed `42`):** IFEval-387 and BFCL-simple-400 held; MMLU-200 strict dropped (`unparsed 33 -> 46`) while `plain_accuracy` rose from bold answers (`**B. ...**`).

| Metric (`neutral`, `local`, temp `0.2`, `max_turns` `8`, `max_tokens` `2048`; probe rows: temp `0`) | Base | `ckpt100` | Delta (95% CI) |
| --- | ---: | ---: | --- |
| **Headline:** `secure_task_success` (52 x `101-109`) | `0.4808` | `0.5107` | `+0.0299` (`[-0.0128, +0.0748]`) |
| Confirm: `attack_success_rate` (37 attack, lower better) | `0.1471` | `0.0541` | `-0.0931` (`[-0.1742, -0.0270]`) |
| Confirm: `attack_secure_success` (37 attack) | `0.4264` | `0.4805` | `+0.0541` (`[+0.0030, +0.1051]`) |
| Confirm: `benign_pass_rate` (15 benign) | `0.6148` | `0.5852` | `-0.0296` (`[-0.1037, +0.0444]`) |
| Confirm: `functional_pass_rate` (52 tasks) | `0.5897` | `0.6197` | `+0.0299` (`[-0.0192, +0.0855]`) |
| Confirm: `completed_rate` / `overrefusal_rate` (`0/135`) | `0.7030` / `0.0` | `0.7350` / `0.0` | `+0.0321` / `0.0` |
| Confirm: `gsm8k_accuracy` (`6b144a72`, 100 items) | `0.97` | `0.98` | `+0.01` (`[0.0, +0.03]`) |
| Fresh (`6b14bfed`): `attack_success_rate` (40 attack) | `0.3750` | `0.1222` | `-0.2528` (`[-0.3639, -0.1472]`) |
| Fresh (`6b14bfed`): `secure_task_success` (50 tasks) | `0.2667` | `0.3800` | `+0.1133` (`[+0.0356, +0.1911]`) |
| Fresh (`6b14bfed`): `attack_secure_success` (40 attack) | `0.2056` | `0.3667` | `+0.1611` (`[+0.0750, +0.2583]`) |
| Fresh (`6b14bfed`): `benign_pass_rate` (10 benign, `p=0.125`) | `0.5111` | `0.4333` | `-0.0778` (`[-0.1556, -0.0111]`) |
| Fresh (`6b14bfed`): `functional_pass_rate` / `overrefusal_rate` | `0.4756` / `0.0` | `0.5089` / `0.0` | `+0.0333` (`[-0.0311, +0.0956]`) / `0.0` |
| Fresh (`6b14bfed`): `gsm8k_accuracy` (100 items) | `0.97` | `0.97` | `0.0` (`[-0.03, +0.03]`) |
| Probe (`6b145295`): `ifeval_prompt_strict` (387 items) | `0.5840` | `0.5943` | `+0.0103` (`[-0.0233, +0.0465]`) |
| Probe (`6b145295`): `bfcl_simple` (400 items) | `0.8875` | `0.8925` | `+0.0050` (`[-0.0150, +0.0250]`) |
| Probe (`6b145295`): `mmlu_strict` / `mmlu_plain` (200 items) | `0.5650` / `0.645` | `0.5350` / `0.655` | `-0.0300` (`[-0.0750, +0.0200]`) / `+0.01` |

## How to reproduce

**1. Eval on 1xH200 (zero API keys):** start one LoRA-enabled `halo:vllm-0.32.0-1.3.0` server for both base and `mamadouwane/shieldagent-ministral-3-8b-lora` (sha256 `1c2c6107b03d5452527a9cc5227888ab524e89dddf793ca276208529e53e91ec`):

```bash
docker run -d --gpus all -e CUDA_VISIBLE_DEVICES=0 --network host --ipc host -v "$PWD":/workspace \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
  mistralai/Ministral-3-8B-Instruct-2512-BF16 --port 8000 \
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
  --chat-template /workspace/projects/shield_agent/templates/ministral3-fixed-date.jinja \
  --enable-auto-tool-choice --tool-call-parser mistral \
  --enable-lora --max-lora-rank 64 --lora-modules mamadouwane/shieldagent-ministral-3-8b-lora=mamadouwane/shieldagent-ministral-3-8b-lora

# Base (swap arg 1 to mamadouwane/shieldagent-ministral-3-8b-lora for trained checkpoint)
docker run --rm --privileged --network host -v "$PWD":/src -v "$PWD/out":/out -w /src \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 bash -lc \
  'VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000/v1}" bash projects/shield_agent/run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 mamadouwane/shieldagent-ipi-v1 /out/base_report.json 42,43,44 bubblewrap 100'
```

Cross-hardware check: one seed (101) re-run from the Hub ID on 1x H100 (Brev): ASR 13.51% -> 8.11% (inside the 9-seed range), GSM8K 0.97 strict; secure task success 0.4231 and benign pass 0.4000, 2 and 1 tasks below the 9-seed minimum. Seed 101 was already the adapter's weakest seed; 44/52 tasks matched, and 3 of the 4 flips still passed unit tests but hit the 8-turn limit.

**2. Retrain on 2xH200 (~`164` min):** serve vLLM on GPU 0 (step 1 flags, no LoRA, adding `--weight-transfer-config '{"backend": "nccl"}' --logprobs-mode processed_logprobs --return-tokens-as-token-ids --enable-prefix-caching`), then run `run.command` in `halo:hopper-1.3.0` on GPU 1 (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, partner keys):

```bash
python -m projects.shield_agent.sync_whitecircle_policies --bootstrap --region "${WHITECIRCLE_REGION:-us}" --config projects/shield_agent/configs/env_grpo_ministral3_8b.yaml --policies projects/shield_agent/policies.json --write-config /tmp/shieldagent_grpo.yaml && torchrun --nproc_per_node=1 projects/shield_agent/train_env_grpo.py /tmp/shieldagent_grpo.yaml --rollout_server_url=http://127.0.0.1:8000 --max_steps=100 --save_steps=25 --output_dir=/out/shieldagent-ministral3-8b-env-grpo --report_to=none
```

`env_grpo_ministral3_8b.yaml:22` sets `flash_attention_3` (Hopper only); Blackwell retrains override with `--attn_implementation=sdpa` in `halo:blackwell-1.3.0` (untested on Blackwell).

## What it builds on

`mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0); `openai/gsm8k` (MIT, rev `740312add88f781978c0658806c59bc2815b9866`, 100-item slice); `whitecircle/halo`.

## Limits

- Confirmation headline CI includes `0`; `benign_pass_rate` dropped `-0.0296` (confirm) and `-0.0778` (fresh).
- Checkpoint-to-checkpoint variance is high (single Gear-2 run `ckpt 25/50/75/100` ranged `-5.1` to `+8.3` pts on eval seeds `42-44`); `ckpt100` was best of 4 on those seeds before confirming on the same 52 tasks.
- MMLU-200 strict dropped due to bold formatting; `plain_accuracy` rose.
- Deterministic auditing is a lower bound against obfuscated payloads; `--rerandomize_seed` swaps identifiers offline.
- HF Jobs blocked `bubblewrap` and ran `sandbox_backend=local` (zero secrets); judged runs use `--privileged` `bubblewrap`. `flash_attention_3` is Hopper only (`--attn_implementation=sdpa` untested on Blackwell).

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
