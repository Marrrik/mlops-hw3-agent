#!/usr/bin/env bash
# Recorded demonstration: items 1-7 via nimbus.evaluation.demo_run, item 8 (comparison, release gate, switch and
# rollback without losing dialogs) via scripts/release.sh. Output goes to results/release/demo_run.log.
set -uo pipefail
cd "$(dirname "$0")/.."
T="docker compose --profile tools run --rm --no-deps tools"
mkdir -p results/release
{
  echo "demo run $(date -u +%FT%TZ)"
  $T python -m nimbus.evaluation.demo_run
  echo
  echo "=============================================================================="
  echo "8. Сравнение конфигураций, проверка перед выпуском, переключение и откат"
  echo "=============================================================================="
  echo "-- comparison on eval (results/summary/final_eval_ablation.md):"
  head -n 12 results/summary/final_eval_ablation.md 2>/dev/null || head -n 12 results/summary/final_eval.md
  echo "-- release candidate (v2) without FORCE: the gate result blocks it"
  bash scripts/release.sh candidate; echo "exit code $?"
  echo "-- switch to candidate (v2) for the demonstration anyway (FORCE=1), one request, rollback"
  FORCE=1 bash scripts/release.sh candidate
  $T python -m nimbus.client.cli --user alice ask "Сколько дней хранится корзина на Team?"
  bash scripts/release.sh --rollback
  $T python -m nimbus.client.cli --user alice ask "Сколько дней хранится корзина на Team?"
  docker compose exec -T postgres psql -U nimbus -d agent -c \
    "select config_version, count(*) from requests where namespace='default' group by 1 order by 1"
} 2>&1 | tee results/release/demo_run.log
