#!/usr/bin/env bash
# Runs after the final eval with the agent model up:
#  1) the four requests analysed in the report + trace export
#  2) overload beyond the admission limit (16 concurrent clients, limit 8)
#  3) release gate for the candidate (stage 1 tests + stage 2 gate scenarios)
#  4) release baseline -> candidate and rollback, with dialog counts before/after
set -uo pipefail
cd "$(dirname "$0")/.."
T="docker compose --profile tools run --rm --no-deps tools"
mkdir -p results/release

echo "=== 1. trace demos"
$T python -m nimbus.evaluation.trace_demos baseline

echo "=== 2. overload: 16 concurrent clients, admission limit 8, queue 10 s"
$T python -m nimbus.evaluation.load --config baseline --concurrency 16 --requests 48 --warmup 4

echo "=== 3. release gate for candidate"
bash scripts/release_check.sh candidate --llm results/summary/final_eval.json \
  2>&1 | grep -vE "^(PASSED|#|\s*$)" | tail -n 40

echo "=== 4. release candidate, one request, rollback, one request"
bash scripts/release.sh candidate
$T python -m nimbus.client.cli --user alice ask "Сколько дней хранится корзина на Team?"
bash scripts/release.sh --rollback
$T python -m nimbus.client.cli --user alice ask "Сколько дней хранится корзина на Team?"
docker compose exec -T postgres psql -U nimbus -d agent -c \
  "select config_version, count(*) from requests where namespace='default' group by 1 order by 1"
