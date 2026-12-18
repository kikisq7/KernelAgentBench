#!/usr/bin/env bash
# Entry point: ssh-check, ensure hold, then delegate to wait-h200-and-run-qr-gpu.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BENCH="$ROOT/.venv/bin/kernel-agent-bench"
ORCD="$ROOT/config/orcd.yaml"

echo "[$(date '+%H:%M:%S')] ssh-check (approve Duo if prompted)"
"$BENCH" ssh-check --orcd "$ORCD"

echo "[$(date '+%H:%M:%S')] hold H200 (reuses pending job if still valid)"
"$BENCH" hold-h200 --orcd "$ORCD"

exec "$ROOT/scripts/wait-h200-and-run-qr-gpu.sh" "$@"