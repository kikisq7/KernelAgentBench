#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BENCH="$ROOT/.venv/bin/kernel-agent-bench"
ORCD="$ROOT/config/orcd.yaml"
LOG="$ROOT/results/logs"
mkdir -p "$LOG"

echo "=== QR GPU: ssh-check, hold H200, continue blocked evals ==="
"$BENCH" ssh-check --orcd "$ORCD"
"$BENCH" hold-h200 --orcd "$ORCD"

for trial in \
  householder-qr-v2-cpp-composer-2.5-r1 \
  householder-qr-v2-julia-ka-opus-5.5-r1
do
  echo "--- continue: $trial ---"
  "$BENCH" continue --trial "$trial" 2>&1 | tee -a "$LOG/${trial}.launch.log"
done
echo "=== GPU launch done ==="