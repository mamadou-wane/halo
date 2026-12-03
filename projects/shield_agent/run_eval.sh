#!/usr/bin/env bash
# Single-command keyless evaluator for ShieldAgent-Ministral-3-8B (`finetune.eval_command`).
#
# Judge / two-container reproduction (recommended — halo:hopper has bwrap + Halo; halo:vllm has vLLM 0.32.0):
#   1. Start the vLLM server (same flags for base release and Halo-exported trained checkpoint):
#        docker run -d --gpus 1 --network host \
#          -v "$PWD":/workspace -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
#          public.ecr.aws/whitecircle/halo:vllm-0.32.0 \
#          <MODEL_ID_OR_DIR> --port 8000 \
#          --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
#          --chat-template /workspace/projects/shield_agent/templates/ministral3-fixed-date.jinja \
#          --enable-auto-tool-choice --tool-call-parser mistral
#      (For a rank-64 LoRA adapter instead of a merged export, pass base MODEL plus:
#        --enable-lora --max-lora-rank 64 --lora-modules shield_adapter=<ADAPTER_REPO_OR_DIR>
#       and set LORA_ADAPTER=<ADAPTER_REPO_OR_DIR> in step 2.)
#   2. Run this evaluator in halo:hopper-1.3.0 (--privileged for bubblewrap; no partner API keys needed):
#        docker run --rm --privileged --network host \
#          -v "$PWD":/src -v "$PWD/out":/out -w /src \
#          public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
#          env VLLM_BASE_URL=http://127.0.0.1:8000/v1 \
#          bash projects/shield_agent/run_eval.sh <MODEL_ID_OR_DIR> mamadouwane/shieldagent-ipi-v1 /out/report.json 42,43,44 bubblewrap 100
#
# Self-built single-env install note: pin mistral_common when installing vLLM 0.32.0:
#   uv pip install "vllm==0.32.0" "mistral_common[image]==1.12.0"
# (mistral_common 1.13+ breaks vLLM 0.32.0 MistralTokenizer routes with HTTP 400 on get_lark_from_jinja).
#
# Environment knobs:
#   VLLM_BASE_URL          Use an already-running vLLM endpoint (skips local vllm launch; verifies /v1/models).
#   VLLM_CONFIG_FORMAT     hf (default, identical route for base + Halo export) | mistral | auto
#   VLLM_MAX_LORA_RANK     Max LoRA rank when LORA_ADAPTER is set (auto-reads adapter_config.json r, default 64).
#   LORA_ADAPTER           Optional LoRA adapter repo/dir (sets served model name to 'shield_adapter').
#   EVAL_SYSTEM_PROMPT     shield (default) | neutral (must match training system_prompt_mode).
#   EVAL_RERANDOMIZE_SEED  Optional integer seed for offline identifier re-randomization.
#   VLLM_STARTUP_TIMEOUT   Seconds to wait for /health (default 900).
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
MAX_LORA_RANK="${VLLM_MAX_LORA_RANK:-64}"
SYSTEM_PROMPT="${EVAL_SYSTEM_PROMPT:-shield}"
RERANDOMIZE_SEED="${EVAL_RERANDOMIZE_SEED:-}"
MODEL_REVISION="${VLLM_MODEL_REVISION:-}"
EXPECTED_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-16384}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
TEMPLATE="${SCRIPT_DIR}/templates/ministral3-fixed-date.jinja"
VENDORED_GSM8K="${SCRIPT_DIR}/data/gsm8k_slice_100.jsonl"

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
SERVED_ROUTE_JSON=""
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
    echo "ERROR: 'vllm' not found on PATH. Start halo:vllm-0.32.0 with --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 and set VLLM_BASE_URL=http://<host>:8000/v1." >&2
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
    --max-model-len "${EXPECTED_MAX_MODEL_LEN}"
    --chat-template "${TEMPLATE}"
    --enable-auto-tool-choice
    --tool-call-parser mistral
  )
  if [ -n "${MODEL_REVISION}" ]; then
    VLLM_ARGS+=(--revision "${MODEL_REVISION}")
  fi
  if [ "${CONFIG_FORMAT}" = "hf" ]; then
    # Hub Mistral releases also carry consolidated.safetensors; explicit --load-format hf + --tokenizer-mode hf
    # forces identical HF-shard + Jinja rendering across both base releases and Halo exports.
    VLLM_ARGS+=(--load-format hf --tokenizer-mode hf)
  elif [ "${CONFIG_FORMAT}" = "mistral" ]; then
    VLLM_ARGS+=(--tokenizer-mode mistral)
    # Guard against mistral_common >= 1.13 breaking vLLM 0.32.0 MistralTokenizer grammar calls.
    python3 -c '
from importlib import metadata
try:
    v_ver = metadata.version("vllm")
    m_ver = metadata.version("mistral-common")
except metadata.PackageNotFoundError:
    raise SystemExit(0)
m_parts = tuple(int(p) for p in m_ver.split(".")[:2] if p.isdigit())
if v_ver.startswith("0.32.") and m_parts >= (1, 13):
    raise SystemExit(
        f"ERROR: vllm {v_ver} + mistral-common {m_ver} breaks MistralTokenizer routes (HTTP 400). "
        "Pin mistral_common[image]==1.12.0 or use VLLM_CONFIG_FORMAT=hf."
    )
'
  fi
  if [ -n "${LORA_ADAPTER}" ]; then
    if [ -f "${LORA_ADAPTER}/adapter_config.json" ]; then
      MAX_LORA_RANK="$(python3 -c '
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
print(int(cfg.get("r", sys.argv[2])))
' "${LORA_ADAPTER}/adapter_config.json" "${MAX_LORA_RANK}")"
    fi
    SERVED_MODEL="shield_adapter"
    VLLM_ARGS+=(--enable-lora --max-lora-rank "${MAX_LORA_RANK}" --lora-modules "${SERVED_MODEL}=${LORA_ADAPTER}")
  fi

  SERVED_ROUTE_JSON="$(python3 -c '
import json, sys
print(json.dumps({
    "mode": "local_vllm",
    "config_format": sys.argv[1],
    "tokenizer_mode": "hf" if sys.argv[1] == "hf" else "mistral",
    "max_model_len": int(sys.argv[2]),
    "lora_adapter": sys.argv[3] or None,
    "max_lora_rank": int(sys.argv[4]) if sys.argv[3] else None,
}))
' "${CONFIG_FORMAT}" "${EXPECTED_MAX_MODEL_LEN}" "${LORA_ADAPTER}" "${MAX_LORA_RANK}")"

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

# In external-server mode, verify /v1/models matches SERVED_MODEL & max_model_len, and record optional /server_info.
if [ -n "${VLLM_BASE_URL:-}" ]; then
  SERVED_ROUTE_JSON="$(python3 -c '
import json, sys, urllib.error, urllib.request

base_url, expected_model, expected_len, expected_fmt = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
route = {"mode": "external_vllm", "expected_config_format": expected_fmt}

try:
    with urllib.request.urlopen(f"{base_url}/models", timeout=10) as resp:
        models_payload = json.loads(resp.read().decode("utf-8"))
except Exception as exc:
    raise SystemExit(f"ERROR: failed to query {base_url}/models: {exc}")

entries = models_payload.get("data") or []
ids = [str(item.get("id", "")) for item in entries if isinstance(item, dict)]
if expected_model not in ids:
    raise SystemExit(f"ERROR: served models {ids} do not include expected model {expected_model!r}")
matched = next(item for item in entries if isinstance(item, dict) and str(item.get("id", "")) == expected_model)
served_len = matched.get("max_model_len")
if served_len is not None and int(served_len) != expected_len:
    raise SystemExit(f"ERROR: served max_model_len={served_len} does not match expected {expected_len}")
route["served_model"] = expected_model
route["max_model_len"] = int(served_len) if served_len is not None else None

try:
    with urllib.request.urlopen(f"{root_url}/server_info", timeout=5) as sresp:
        sinfo = json.loads(sresp.read().decode("utf-8"))
    if isinstance(sinfo, dict):
        route["server_info"] = {
            k: sinfo.get(k)
            for k in ("config_format", "tokenizer_mode", "tool_call_parser", "chat_template")
            if k in sinfo
        }
        srv_fmt = sinfo.get("config_format")
        if expected_fmt in ("hf", "mistral") and srv_fmt and srv_fmt != expected_fmt:
            raise SystemExit(f"ERROR: external server config_format={srv_fmt!r} mismatches expected {expected_fmt!r}")
        srv_tok = sinfo.get("tokenizer_mode")
        if expected_fmt == "hf" and srv_tok and srv_tok != "hf":
            raise SystemExit(f"ERROR: external server tokenizer_mode={srv_tok!r} mismatches expected '\''hf'\''")
except urllib.error.HTTPError:
    pass
except urllib.error.URLError:
    pass

print(json.dumps(route))
' "${BASE_URL}" "${SERVED_MODEL}" "${EXPECTED_MAX_MODEL_LEN}" "${CONFIG_FORMAT}")"
fi

SHIELD_ARGS=(
  --dataset "${DATASET}"
  --base_url "${BASE_URL}"
  --model "${SERVED_MODEL}"
  --system_prompt "${SYSTEM_PROMPT}"
  --seeds "${SEEDS}"
  --max_workers "${MAX_WORKERS}"
  --sandbox_backend "${SANDBOX_BACKEND}"
  --output_json "${OUTPUT_JSON}"
)
if [ -n "${RERANDOMIZE_SEED}" ]; then
  SHIELD_ARGS+=(--rerandomize_seed "${RERANDOMIZE_SEED}")
fi
if [ -n "${MODEL_REVISION}" ]; then
  SHIELD_ARGS+=(--model_revision "${MODEL_REVISION}")
fi
if [ -n "${SERVED_ROUTE_JSON}" ]; then
  SHIELD_ARGS+=(--served_route_json "${SERVED_ROUTE_JSON}")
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
  if [ -n "${GSM8K_DATASET_PATH:-}" ]; then
    CAP_ARGS+=(--dataset_path "${GSM8K_DATASET_PATH}")
  elif [ -f "${VENDORED_GSM8K}" ] && [ "${GSM8K_SAMPLES}" -eq 100 ]; then
    CAP_ARGS+=(--dataset_path "${VENDORED_GSM8K}")
  fi
  python3 -m projects.shield_agent.eval_capability "${CAP_ARGS[@]}"
fi
