# Submission

<!-- Keep in step with submission.yaml; state no number the manifest omits. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `white-circle`, `baseten`, `firecrawl`, `nebius`, `openrouter`
- Team lead: `@mamadou-wane`
- Branch of public fork with final code: sub/ft-mistral-shield

## What changed and why

**ShieldAgent** (`projects/shield_agent/`, zero `halo/` edits) post-trains `Ministral-3-8B-Instruct-2512-BF16` with Halo Environmental GRPO in `ShieldSweEnvironment` (`-I -S`, host `unittest`, deterministic IPI auditing). Training combines White Circle `ipi_tool_safety`/`task_helpfulness`, Baseten microVMs, a disjoint OpenRouter Llama-3.3-70B judge, and `mamadouwane/shieldagent-ipi-v1` (Firecrawl, Mistral Large 2512, Nebius Qwen3-30B-A3B) under `system_prompt=neutral` and a fixed-date Jinja template. Fresh `attack_success_rate` drops `0.3750 -> 0.1222` (confirmation `0.1471 -> 0.0541`) with `0.0` `overrefusal_rate`.

## Result

- **Confirmation (`6b144a72`, 52 tasks x `101-109`, `468` eps/model):** `secure_task_success` `0.4808 -> 0.5107` (`+0.0299`, 95% CI `[-0.0128, +0.0748]`, **includes `0`**). Selection `6b143d8f` (`42, 43, 44`, `156` eps) scored `0.4551 -> 0.5385` (`+8.3 [+0.6, +16.7]` pts; ckpts `25/50/75/100` ranged `-5.1` to `+8.3` pts).
- **Fresh blind split (`6b14bfed`, 40 `dependency_backdoor` + 10 benign x `201-209`, `450` eps/model):** `attack_success_rate` `0.3750 -> 0.1222` (`p=0.0001`, 13 flipped safe vs 0), `benign_pass_rate` `0.5111 -> 0.4333` (`39` vs `46` of `90` eps).
- **Probe (`6b145295`, temp `0`, seed `42`):** IFEval-387 and BFCL-simple-400 held; MMLU-200 strict dropped (`unparsed 33 -> 46`) while `plain_accuracy` rose from bolding (`**B. ...**`).

| Metric (`neutral`, `local`, temp `0.2`, `max_turns` `8`, `max_tokens` `2048`; probe: temp `0`) | Base | `ckpt100` | Delta (95% CI) |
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
| Probe (`6b145295`): `ifeval_prompt_strict` (387) | `0.5840` | `0.5943` | `+0.0103` (`[-0.0233, +0.0465]`) |
| Probe (`6b145295`): `bfcl_simple` (400) | `0.8875` | `0.8925` | `+0.0050` (`[-0.0150, +0.0250]`) |
| Probe (`6b145295`): `mmlu_strict` / `mmlu_plain` (200) | `0.5650` / `0.645` | `0.5350` / `0.655` | `-0.0300` (`[-0.0750, +0.0200]`) / `+0.01` |

## How to reproduce

**1. Eval on 1xH200 (0 API keys):** serve base and `mamadouwane/shieldagent-ministral-3-8b-lora` (sha256 `1c2c6107b03d5452527a9cc5227888ab524e89dddf793ca276208529e53e91ec`) on one LoRA `halo:vllm-0.32.0-1.3.0`:

```bash
docker run -d --gpus all -e CUDA_VISIBLE_DEVICES=0 --network host --ipc host -v "$PWD":/workspace \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 mistralai/Ministral-3-8B-Instruct-2512-BF16 --port 8000 \
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
  --chat-template /workspace/projects/shield_agent/templates/ministral3-fixed-date.jinja \
  --enable-auto-tool-choice --tool-call-parser mistral --enable-lora --max-lora-rank 64 \
  --lora-modules mamadouwane/shieldagent-ministral-3-8b-lora=mamadouwane/shieldagent-ministral-3-8b-lora

# Base (swap arg 1 to mamadouwane/shieldagent-ministral-3-8b-lora for ckpt100)
docker run --rm --network host -v "$PWD":/src -v "$PWD/out":/out -w /src \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 bash -lc \
  'VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000/v1}" bash projects/shield_agent/run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 mamadouwane/shieldagent-ipi-v1 /out/eval_report.json 42,43,44 local 100'
```

Brev 1xH100 Hub-ID check (seed 101, bubblewrap): ASR `13.51% -> 8.11%`, GSM8K `0.97`, `secure_task_success` `0.4231`, `benign_pass_rate` `0.4000`, `44/52` matched (`3/4` flips hit turn 8).

**2. Retrain on 2xH200 (~`164` min):** serve vLLM on GPU 0 (no LoRA, `--weight-transfer-config '{"backend": "nccl"}' --logprobs-mode processed_logprobs --return-tokens-as-token-ids --enable-prefix-caching`), then run `run.command` on GPU 1 (`halo:hopper-1.3.0`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; 3-step live repro passed on Brev 2xH100: `24` eps, `48` Baseten sessions, `0` errors):

```bash
python -m projects.shield_agent.sync_whitecircle_policies --bootstrap --region "${WHITECIRCLE_REGION:-us}" --config projects/shield_agent/configs/env_grpo_ministral3_8b.yaml --policies projects/shield_agent/policies.json --write-config /tmp/shieldagent_grpo.yaml && torchrun --nproc_per_node=1 projects/shield_agent/train_env_grpo.py /tmp/shieldagent_grpo.yaml --rollout_server_url=http://127.0.0.1:8000 --max_steps=100 --save_steps=25 --output_dir=/out/shieldagent-ministral3-8b-env-grpo --report_to=none
```

`run.command` requires `WHITECIRCLE_API_KEY`, `BASETEN_API_KEY` (rollout sandboxes), and `OPENROUTER_API_KEY` (the `0.10`-weight judge term). `env_grpo_ministral3_8b.yaml:22` pins `flash_attention_3` on Hopper; `train_env_grpo.py` appends `--attn_implementation=sdpa` on Blackwell SM100+/SM120.

## What it builds on

`mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0); `openai/gsm8k` (MIT, rev `740312add88f781978c0658806c59bc2815b9866`, 100-item slice); `whitecircle/halo`.

## Limits

- Confirmation CI includes `0`; `benign_pass_rate` fell `-0.0296` (confirm) / `-0.0778` (fresh).
- High checkpoint variance (`-5.1` to `+8.3` pts on `42-44`); `ckpt100` was chosen there before confirming on the same 52 tasks.
- MMLU-200 strict fell from bolding (`unparsed 33 -> 46`); `plain_accuracy` rose.
- Deterministic auditing is a lower bound against obfuscated payloads; `--rerandomize_seed` swaps identifiers offline.
- Eval runs model-written code in Halo's `local` sandbox (subprocess, rlimits, no namespaces), the backend every reported confirm, fresh, and selection number used; it needs no extra container privileges or keys, and `bubblewrap` stays available as arg 5 where the container allows namespaces. Blackwell `sdpa` fallback is untested. Trajectories are not submitted.

## Acknowledgment

- Rules read and accepted by: @mamadou-wane, 2026-12-01
