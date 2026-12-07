#!/usr/bin/env bash
# Offline judging on a single GPU slice: stop the agent model, serve the judge model on the same
# address, judge the given runs, then bring the agent model back.
#   VLLM_BIN=... AGENT_WEIGHTS=... JUDGE_WEIGHTS=... scripts/judge_phase.sh <run_dir> [<run_dir> ...]
set -euo pipefail
cd "$(dirname "$0")/.."
KEY=$(grep -E '^LLM_API_KEY=' .env | cut -d= -f2-)
VLLM_BIN="${VLLM_BIN:-vllm}"
HOST="${VLLM_HOST:-172.17.0.1}"; PORT="${VLLM_PORT:-8100}"
LOGS="${LOGS:-./results/judge_logs}"; mkdir -p "$LOGS"

stop_model() {   # $1 = served model name
  local pid
  pid=$(pgrep -f "served-model-name $1" | head -n 1 || true)
  [ -z "$pid" ] && return 0
  local pgid; pgid=$(ps -o pgid= -p "$pid" | tr -d ' ')
  kill -TERM -- "-$pgid" 2>/dev/null || kill -TERM "$pid"
  for _ in $(seq 1 60); do pgrep -g "$pgid" >/dev/null || break; sleep 1; done
  pgrep -g "$pgid" >/dev/null && kill -KILL -- "-$pgid" 2>/dev/null || true
  echo "stopped $1 (pgid $pgid)"
}

start_model() {  # $1 weights, $2 served name, $3 gpu util, $4 log
  VLLM_NO_USAGE_STATS=1 setsid nohup "$VLLM_BIN" serve "$1" --served-model-name "$2" --host "$HOST" --port "$PORT" \
    --max-model-len 8192 --gpu-memory-utilization "$3" --enable-auto-tool-choice --tool-call-parser hermes \
    --api-key "$KEY" > "$4" 2>&1 < /dev/null &
  for _ in $(seq 1 120); do
    curl -s -m 2 -H "Authorization: Bearer $KEY" "http://$HOST:$PORT/v1/models" | grep -q "$2" && { echo "ready: $2"; return 0; }
    sleep 5
  done
  echo "model $2 did not start"; return 1
}

stop_model qwen3-8b
start_model "${JUDGE_WEIGHTS:?}" qwen3-32b-awq 0.85 "$LOGS/vllm_judge.log"
for run in "$@"; do
  docker compose --profile tools run --rm --no-deps -e JUDGE_MODEL=qwen3-32b-awq tools \
    python -m nimbus.evaluation.judge --run "$run" | tail -n 3
done
stop_model qwen3-32b-awq
start_model "${AGENT_WEIGHTS:?}" qwen3-8b 0.6 "$LOGS/vllm_agent.log"
