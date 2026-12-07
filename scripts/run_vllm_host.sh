#!/usr/bin/env bash
# How the model was served on our stand: vLLM 0.19.1 from a host virtualenv on a shared A100 MIG slice,
# same arguments as the compose profile "llm". Listens on the docker0 address so only containers reach it.
#   VLLM_BIN=~/venv/bin/vllm WEIGHTS=~/hw3/models/Qwen3-8B scripts/run_vllm_host.sh
set -euo pipefail
cd "$(dirname "$0")/.."
KEY=$(grep -E '^LLM_API_KEY=' .env | cut -d= -f2-)
export VLLM_NO_USAGE_STATS=1
exec "${VLLM_BIN:-vllm}" serve "${WEIGHTS:-./weights/Qwen3-8B}" --served-model-name qwen3-8b \
  --host "${VLLM_HOST:-172.17.0.1}" --port "${VLLM_PORT:-8100}" --max-model-len 8192 \
  --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.6}" --enable-auto-tool-choice --tool-call-parser hermes \
  --api-key "$KEY"
