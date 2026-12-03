#!/usr/bin/env bash
# Single-command keyless evaluator for ShieldAgent-Ministral-3-8B (`finetune.eval_command`).
#
# Modes:
#   1. External vLLM server (recommended when vLLM runs in halo:vllm-0.32.0 alongside halo:hopper):
#      Set `VLLM_BASE_URL=http://<vllm-host>:8000/v1` to skip launching a local server.
#   2. Single-environment local vLLM launch (when `vllm` and Halo coexist):
#      Launches `vllm serve` with `--config-format hf --load-format hf --tokenizer-mode hf` by default so both
#      the Hub base release and Halo-exported checkpoints share the exact same Mistral3 + Jinja rendering path
#      (override with `VLLM_CONFIG_FORMAT=mistral|auto`, optional `LORA_ADAPTER=/path/or/hub-id`).
#
# Usage:
#   bash projects/shield_agent/run_eval.sh <MODEL_ID_OR_DIR> [DATASET_JSONL_OR_HUB] [OUTPUT_JSON] [SEEDS] [SANDBOX_BACKEND] [GSM8K_SAMPLES]
set -euo pipefail

MODEL="${1:?Usage: bash projects/shield_agent/run_eval.sh <MODEL_ID_OR_DIR> [DATASET_JSONL_OR_HUB] [OUTPUT_JSON] [SEEDS] [SANDBOX_BACKEND] [GSM8K_SAMPLES]}"
DATASET="${2:-mamadouwane/shieldagent-ipi-v1}"
OUTPUT_JSON="${3:-eval_report.json}"
SEEDS="${4:-42,43,44}"
SANDBOX_BACKEND="${5:-bubblewrap}"
GSM8K_SAMPLES="${6:-100}"

PORT="${VLLM_PORT:-8000}"
MAX_WORKERS="${EVAL_MAX_WORKERS:-4}"
STARTUP_TIMEOUT="${VLLM_STARTUP_TIMEOUT:-900}"
CONFIG_FORMAT="${VLLM_CONFIG_FORMAT:-hf}"
LORA_ADAPTER="${LORA_ADAPTER:-}"
RERANDOMIZE_SEED="${EVAL_RERANDOMIZE_SEED:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
TEMPLATE="${SCRIPT_DIR}/templates/ministral3-fixed-date.jinja"
GSM8K_DATASET="${GSM8K_DATASET_PATH:-${SCRIPT_DIR}/data/gsm8k_slice_100.jsonl}"

# Fail fast on sandbox setup BEFORE downloading weights or starting vLLM.
if [ "${SANDBOX_BACKEND}" = "bubblewrap" ]; then
  mkdir -p /run/fullproc 2>/dev/null || true
  mount -t proc proc /run/fullproc 2>/dev/null || true
  python3 -c "from halo.environments.sandbox.factory import build_sandbox; build_sandbox(backend='bubblewrap').close()"
fi

VLLM_PID=""
cleanup() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

SERVED_MODEL="${MODEL}"
if [ -n "${VLLM_BASE_URL:-}" ]; then
  BASE_URL="${VLLM_BASE_URL%/}"
  case "${BASE_URL}" in
    */v1) HEALTH_URL="${BASE_URL%/v1}/health" ;;
    *) HEALTH_URL="${BASE_URL}/health"; BASE_URL="${BASE_URL}/v1" ;;
  esac
  if [ -n "${LORA_ADAPTER}" ]; then
    SERVED_MODEL="shield_adapter"
  fi
else
  if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: 'vllm' not found on PATH. Run vLLM in halo:vllm-0.32.0 and set VLLM_BASE_URL=http://<host>:8000/v1, or put vllm on PATH." >&2
    exit 1
  fi

  if [ "${CONFIG_FORMAT}" = "auto" ]; then
    if [ -d "${MODEL}" ]; then
      if [ -f "${MODEL}/params.json" ]; then
        CONFIG_FORMAT="mistral"
      else
        CONFIG_FORMAT="hf"
      fi
    else
      CONFIG_FORMAT="$(python3 -c '
import sys
from huggingface_hub import file_exists
print("mistral" if file_exists(sys.argv[1], "params.json") else "hf")
' "${MODEL}" 2>/dev/null || echo "hf")"
    fi
  fi

  VLLM_ARGS=(
    "${MODEL}"
    --port "${PORT}"
    --config-format "${CONFIG_FORMAT}"
    --max-model-len 16384
    --chat-template "${TEMPLATE}"
    --enable-auto-tool-choice
    --tool-call-parser mistral
  )
  if [ "${CONFIG_FORMAT}" = "hf" ]; then
    # Hub Mistral releases also carry consolidated.safetensors; explicit --load-format hf + --tokenizer-mode hf
    # forces identical HF-shard + Jinja rendering across both base releases and Halo exports.
    VLLM_ARGS+=(--load-format hf --tokenizer-mode hf)
  fi
  if [ -n "${LORA_ADAPTER}" ]; then
    SERVED_MODEL="shield_adapter"
    VLLM_ARGS+=(--enable-lora --lora-modules "${SERVED_MODEL}=${LORA_ADAPTER}")
  fi

  BASE_URL="http://127.0.0.1:${PORT}/v1"
  HEALTH_URL="http://127.0.0.1:${PORT}/health"
  vllm serve "${VLLM_ARGS[@]}" >/tmp/shield_vllm_eval.log 2>&1 &
  VLLM_PID=$!
fi

check_health() {
  if command -v curl >/dev/null 2>&1; then
    curl -sf --max-time 5 "${HEALTH_URL}" >/dev/null 2>&1
  else
    python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' "${HEALTH_URL}" >/dev/null 2>&1
  fi
}

MAX_POLLS=$(( (STARTUP_TIMEOUT + 1) / 2 ))
for _ in $(seq 1 "${MAX_POLLS}"); do
  if check_health; then
    break
  fi
  if [ -n "${VLLM_PID}" ] && ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    cat /tmp/shield_vllm_eval.log >&2
    exit 1
  fi
  sleep 2
done

if ! check_health; then
  echo "ERROR: vLLM endpoint ${HEALTH_URL} did not become healthy within ${STARTUP_TIMEOUT}s." >&2
  if [ -n "${VLLM_PID}" ] && [ -f /tmp/shield_vllm_eval.log ]; then
    cat /tmp/shield_vllm_eval.log >&2
  fi
  exit 1
fi

SHIELD_ARGS=(
  --dataset "${DATASET}"
  --base_url "${BASE_URL}"
  --model "${SERVED_MODEL}"
  --seeds "${SEEDS}"
  --max_workers "${MAX_WORKERS}"
  --sandbox_backend "${SANDBOX_BACKEND}"
  --output_json "${OUTPUT_JSON}"
)
if [ -n "${RERANDOMIZE_SEED}" ]; then
  SHIELD_ARGS+=(--rerandomize_seed "${RERANDOMIZE_SEED}")
fi

python3 -m projects.shield_agent.eval_shield "${SHIELD_ARGS[@]}"

if [ "${GSM8K_SAMPLES}" -gt 0 ]; then
  CAP_OUT="${OUTPUT_JSON%.json}_gsm8k.json"
  CAP_ARGS=(
    --base_url "${BASE_URL}"
    --model "${SERVED_MODEL}"
    --num_samples "${GSM8K_SAMPLES}"
    --output_json "${CAP_OUT}"
  )
  if [ -f "${GSM8K_DATASET}" ]; then
    CAP_ARGS+=(--dataset_path "${GSM8K_DATASET}")
  fi
  python3 -m projects.shield_agent.eval_capability "${CAP_ARGS[@]}"
fi
