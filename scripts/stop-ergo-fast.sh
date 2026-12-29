#!/usr/bin/env bash
# stop-ergo-fast.sh — Cleanly stop ergo-serve on all 4 DGX Sparks
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="${ERGO_FLEET_ENV:-$ROOT/launch/fleet.env}"
[[ -f "$ENV_FILE" ]] && source "$ENV_FILE"

HOSTS=(
    "${ERGO_RANK0_HOST:-spark1}"
    "${ERGO_RANK1_HOST:-spark2}"
    "${ERGO_RANK2_HOST:-spark3}"
    "${ERGO_RANK3_HOST:-spark4}"
)

for h in "${HOSTS[@]}"; do
    ssh -o ConnectTimeout=5 "$h" "pkill -x ergo-serve 2>/dev/null || true"
done
echo "[stop-ergo-fast] Stopped ergo-serve on ${HOSTS[*]}."
