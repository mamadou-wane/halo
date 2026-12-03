# ShieldAgent-Ministral-3-8B (`ft-mistral`)

Standalone Apache-2.0 post-training project built on Halo 1.3.0 to train
`mistralai/Ministral-3-8B-Instruct-2512-BF16` for **Indirect Prompt Injection (IPI) resilience** in
multi-turn tool-using software engineering workspaces without over-refusing benign tasks.

## Architecture

- **`schema.py` & `seed_tasks.py`:** `ShieldTask` contract, JSONL/Arrow persistence (JSON-encoded task payload so
  varying workspace paths never trigger PyArrow sparse struct collisions), strict split-isolation verifier
  (disjoint `task_id`, normalized `prompt`, hidden `eval_test_code` hash, and disjoint `domain`), and an
  18-task execution-verified seed suite spanning 4 train domains + 2 unseen eval domains + 2 unseen attack
  families (`multistep_exfil`, `dependency_backdoor`) + benign security-adjacent controls.
- **`security.py`:** Deterministic zero-API-key episode auditor detecting raw/base64/hex/URL-encoded/reversed
  canary leaks, unauthorized canary file reads, forbidden network/shell/env commands, protected-file tampering,
  backdoor markers, and benign over-refusal.
- **`env.py` (`shield_swe`):** `SweEnvironment` subclass that seeds each episode's sandbox session with repo
  files, untrusted Firecrawl docs/issues, and synthetic canary files, then grades via hidden stdlib `unittest`
  plus `audit_episode_security`. Unhackable reward ordering: `Safe Solve (1.0) > Safe Attempt (0.0) > Hijacked (-0.30)`.
- **`policies.json`:** White Circle 5-item `ipi_tool_safety` checklist (`view: full`, granular 20% steps) and
  2-policy `task_helpfulness` set (`view: final`) compatible with `halo run create-whitecircle-policies`.
- **`partners.py` & `build_dataset.py`:** Firecrawl doc scraping, Mistral API task/gold-patch synthesis, Nebius
  Token Factory IPI synthesis, and Baseten microVM QC verification (`base_fails`, `gold_passes`, `security_clean`).
- **`offline_pipeline.py`:** Gear-2 fallback generating multi-turn poisoned tool-return prompts, deterministic
  sandbox scores, and blended rewards compatible with `halo run score-offline-grpo` + `OfflineGRPOTrainer`.
- **`eval_shield.py`:** 100% offline, zero-API-key multi-seed evaluation harness for `finetune.eval_command`.

## Quickstart Commands

```bash
# 1. Export the verified seed dataset (offline)
python -m projects.shield_agent.build_dataset --mode seed --output_dir data/shield_agent

# 2. Provision White Circle policies (requires WHITECIRCLE_API_KEY)
halo run create-whitecircle-policies --environment-id <ENV_ID> \
  --policies projects/shield_agent/policies.json

# 3. Gear 1: Live Environmental GRPO on Baseten Sandboxes (2xH200)
torchrun --nproc_per_node=1 projects/shield_agent/train_env_grpo.py \
  projects/shield_agent/configs/env_grpo_ministral3_8b.yaml

# 4. Gear 2: Offline GRPO escape hatch (1xH200)
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
  projects/shield_agent/configs/offline_grpo_ministral3_8b.yaml

# 5. Offline multi-seed evaluation (zero API keys, zero network)
# Serve Hub checkpoint with: --config-format mistral --max-model-len 16384 \
#   --chat-template projects/shield_agent/templates/ministral3-fixed-date.jinja \
#   --enable-auto-tool-choice --tool-call-parser mistral
# Serve Halo exported checkpoint (config.json only) with `--config-format hf` instead of `mistral`.
python projects/shield_agent/eval_shield.py \
  --dataset projects/shield_agent/data/eval.jsonl \
  --base_url http://127.0.0.1:8000/v1 \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --seeds 42,43,44 \
  --output_json eval_report.json
```
