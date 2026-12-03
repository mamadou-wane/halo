#!/usr/bin/env bash
# Single-command offline evaluator for ShieldAgent-Ministral-3-8B (`finetune.eval_command`).
# Launches local vLLM with pinned fixed-date chat template + mistral tool parser, waits for /health,
# runs multi-seed ShieldAgent eval inside a bubblewrap sandbox (bwrap confirmed supported in rerun container),
# optionally runs the offline GSM8K general-capability retention check on the same server, and tears vLLM down on exit.
#
# Usage:
#   bash projects/shield_agent/run_eval.sh <MODEL_ID_OR_DIR> [DATASET_JSONL] [OUTPUT_JSON] [SEEDS] [SANDBOX_BACKEND] [GSM8K_SAMPLES]
set -euo pipefail

MODEL="${1:?Usage: bash projects/shield_agent/run_eval.sh <MODEL_ID_OR_DIR> [DATASET_JSONL] [OUTPUT_JSON] [SEEDS] [SANDBOX_BACKEND] [GSM8K_SAMPLES]}"
DATASET="${2:-mamadouwane/shieldagent-ipi-v1}"
OUTPUT_JSON="${3:-eval_report.json}"
SEEDS="${4:-42,43,44}"
SANDBOX_BACKEND="${5:-bubblewrap}"
GSM8K_SAMPLES="${6:-100}"
PORT="${VLLM_PORT:-8000}"
MAX_WORKERS="${EVAL_MAX_WORKERS:-4}"
TEMPLATE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/templates/ministral3-fixed-date.jinja"

# Hub Mistral repos ship params.json (`--config-format mistral`); Halo exports ship config.json (`--config-format hf`).
CONFIG_FORMAT="mistral"
if [ -d "${MODEL}" ] && [ ! -f "${MODEL}/params.json" ]; then
  CONFIG_FORMAT="hf"
fi

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

vllm serve "${MODEL}" \
  --port "${PORT}" \
  --config-format "${CONFIG_FORMAT}" \
  --max-model-len 16384 \
  --chat-template "${TEMPLATE}" \
  --enable-auto-tool-choice \
  --tool-call-parser mistral \
  >/tmp/shield_vllm_eval.log 2>&1 &
VLLM_PID=$!

for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    cat /tmp/shield_vllm_eval.log >&2
    exit 1
  fi
  sleep 2
done

python3 projects/shield_agent/eval_shield.py \
  --dataset "${DATASET}" \
  --base_url "http://127.0.0.1:${PORT}/v1" \
  --model "${MODEL}" \
  --seeds "${SEEDS}" \
  --max_workers "${MAX_WORKERS}" \
  --sandbox_backend "${SANDBOX_BACKEND}" \
  --output_json "${OUTPUT_JSON}"

if [ "${GSM8K_SAMPLES}" -gt 0 ]; then
  CAP_OUT="${OUTPUT_JSON%.json}_gsm8k.json"
  python3 projects/shield_agent/eval_capability.py \
    --base_url "http://127.0.0.1:${PORT}/v1" \
    --model "${MODEL}" \
    --num_samples "${GSM8K_SAMPLES}" \
    --output_json "${CAP_OUT}"
fi
