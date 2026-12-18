#!/usr/bin/env bash
# Run from Terminal (needs Duo once for ORCD). CPU trials do not use the cluster.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BENCH="$ROOT/.venv/bin/kernel-agent-bench"
ORCD="$ROOT/config/orcd.yaml"
STUDY="$ROOT/config/study-qr.yaml"
LOG="$ROOT/results/logs"
mkdir -p "$LOG"

echo "=== KernelAgentBench: unblock QR trials ==="
echo "Working directory: $ROOT"

# --- CPU (local) ---
for trial in \
  householder-qr-v2-cpp-cpu-composer-2.5-r1 \
  householder-qr-v2-python-cpu-composer-2.5-r1
do
  echo "--- continue CPU: $trial ---"
  "$BENCH" continue --trial "$trial" 2>&1 | tee -a "$LOG/${trial}.launch.log"
done

# --- GPU (ORCD H200) ---
echo "--- ssh-check (approve Duo if prompted) ---"
"$BENCH" ssh-check --orcd "$ORCD"

echo "--- hold H200 ---"
"$BENCH" hold-h200 --orcd "$ORCD"

for trial in \
  householder-qr-v2-cpp-composer-2.5-r1 \
  householder-qr-v2-julia-ka-opus-5.5-r1
do
  echo "--- continue GPU: $trial ---"
  "$BENCH" continue --trial "$trial" 2>&1 | tee -a "$LOG/${trial}.launch.log"
done

echo "=== done ==="