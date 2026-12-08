#!/usr/bin/env bash
# Switch the deployed agent configuration with a controlled restart; dialogs stay in Postgres.
#   scripts/release.sh <config>     release <config>
#   scripts/release.sh --rollback   go back to the configuration that was active before the last release
set -euo pipefail
cd "$(dirname "$0")/.."
HIST=results/release/history.log
mkdir -p results/release
current=$(grep -E '^AGENT_CONFIG=' .env | cut -d= -f2-)
if [ "${1:-}" = "--rollback" ]; then
  target=$(grep -E ' from=' "$HIST" | tail -n 1 | sed -E 's/.* from=([^ ]+).*/\1/')
  action=rollback
else
  target="${1:?config name or --rollback}"
  action=release
fi
[ -f "configs/$target.yaml" ] || { echo "no configs/$target.yaml"; exit 1; }
TOOLS="docker compose --profile tools run --rm --no-deps tools"
echo "== before: active=$current"
$TOOLS python -m nimbus.ops.release_info | tee -a "$HIST.details"
sed -i "s/^AGENT_CONFIG=.*/AGENT_CONFIG=$target/" .env
# same image as the running container: only the configuration changes, then a controlled restart
running=$(docker inspect nimbus-hw3-app-1 --format '{{.Config.Image}}' 2>/dev/null || true)
export APP_VERSION="${running##*:}"
docker compose up -d --wait --no-deps app   # recreate only the app container with the new AGENT_CONFIG
echo "== after: active=$target"
$TOOLS python -m nimbus.ops.release_info | tee -a "$HIST.details"
echo "$(date -u +%FT%TZ) action=$action to=$target from=$current" >> "$HIST"
tail -n 3 "$HIST"
