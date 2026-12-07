#!/usr/bin/env bash
# Pre-release check.
#   scripts/release_check.sh <config>          stage 1 only: functional and failure tests on the LLM simulator
#   scripts/release_check.sh <config> --llm    + stage 2: compact gate scenarios with the real model (needs LLM_* in .env)
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:?config name}"
[ -f "configs/$CONFIG.yaml" ] || { echo "no configs/$CONFIG.yaml"; exit 1; }
echo "== stage 1: make test (simulator, no secrets)"
make test
if [ "${2:-}" = "--llm" ]; then
  echo "== stage 2: gate scenarios with the real model, config $CONFIG"
  CASES=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/release_gate.yaml'))['gate_case_files'])" 2>/dev/null \
          || grep -E '^gate_case_files:' configs/release_gate.yaml | awk '{print $2}')
  ONLY=$(grep -E '^gate_cases:' configs/release_gate.yaml | awk '{print $2}')
  RUN_ID="gate_$(date -u +%Y%m%dT%H%M%SZ)"
  docker compose --profile tools run --rm --no-deps tools python -m nimbus.evaluation.run_eval \
    --config "$CONFIG" --attempts 1 --cases "$CASES" --only "$ONLY" --run-id "$RUN_ID" --out results/gate
  docker compose --profile tools run --rm --no-deps tools python -m nimbus.ops.gate "results/gate/$CONFIG/$RUN_ID" ${3:-} ${4:-}
fi
