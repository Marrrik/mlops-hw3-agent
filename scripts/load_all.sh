#!/usr/bin/env bash
# Load test at concurrency 1, 4 and 8 for one configuration, sampling vLLM /metrics every 2 s.
#   scripts/load_all.sh <config> [levels...]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-baseline}"; shift || true
LEVELS="${*:-1 4 8}"
VLLM_METRICS="${VLLM_METRICS:-http://172.17.0.1:8100/metrics}"
mkdir -p results/load/$CONFIG
for c in $LEVELS; do
  out="results/load/$CONFIG/vllm_metrics_c${c}_$(date -u +%Y%m%dT%H%M%SZ).prom"
  ( while true; do
      echo "# ts $(date -u +%s.%N)"
      curl -s -m 2 "$VLLM_METRICS" | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|gpu_cache_usage_perc|prompt_tokens_total|generation_tokens_total|request_success_total)' || true
      sleep 2
    done ) > "$out" &
  sampler=$!
  docker compose --profile tools run --rm --no-deps tools python -m nimbus.evaluation.load --config "$CONFIG" --concurrency "$c"
  kill $sampler 2>/dev/null || true
  wait $sampler 2>/dev/null || true
done
