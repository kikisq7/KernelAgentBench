#!/usr/bin/env bash
# Wait until kab-h200-hold is RUNNING, then run the QR v2 GPU trial queue.
# Safe to nohup: keeps polling after you close Terminal (needs SSH mux or re-ssh-check).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BENCH="$ROOT/.venv/bin/kernel-agent-bench"
ORCD="$ROOT/config/orcd.yaml"
STUDY="$ROOT/config/study-qr.yaml"
LOG="$ROOT/results/logs"
PIDFILE="$ROOT/.kernel-agent-bench/qr-gpu-watcher.pid"
LOCKFILE="$ROOT/.kernel-agent-bench/qr-gpu-watcher.lock"
mkdir -p "$LOG" "$(dirname "$PIDFILE")"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >>"$LOG/qr-gpu-watcher.log"; echo "[$(date '+%H:%M:%S')] $*"; }

SSH_CTL="$HOME/.ssh/kab-sqcheng@orcd-login.mit.edu:22"
ssh_batch() {
  ssh -p 22 -o ControlMaster=auto -o ControlPath="$SSH_CTL" -o ControlPersist=8h \
    -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
    sqcheng@orcd-login.mit.edu "$@"
}

job_state() {
  local job=$1
  ssh_batch "squeue -j $(printf '%q' "$job") -h -o %T 2>/dev/null" || true
}

job_nodelist() {
  local job=$1
  ssh_batch "squeue -j $(printf '%q' "$job") -h -o %N 2>/dev/null" || true
}

job_reason() {
  local job=$1
  ssh_batch "squeue -j $(printf '%q' "$job") -h -o %R 2>/dev/null" || true
}

job_start_est() {
  local job=$1 line
  line=$(ssh_batch "squeue -j $(printf '%q' "$job") --start 2>/dev/null | tail -n 1" 2>/dev/null) || true
  printf '%s' "${line:-est unknown}"
}

read_job_from_orcd() {
  python3 -c "import re; t=open('$ORCD').read(); m=re.search(r'^salloc_job_id:\s*\"([^\"]*)\"', t, re.M); print(m.group(1) if m else '')"
}

if [[ -f "$LOCKFILE" ]]; then
  old=$(cat "$LOCKFILE" 2>/dev/null || true)
  if [[ -n "$old" ]] && kill -0 "$old" 2>/dev/null; then
    log "another watcher is already running (pid $old)"
    exit 0
  fi
fi
echo $$ >"$LOCKFILE"
trap 'rm -f "$LOCKFILE"' EXIT

log "=== QR GPU watcher starting (pid $$) ==="

if ! ssh_batch true 2>/dev/null; then
  log "SSH mux not usable; running ssh-check (may need Duo in this terminal)"
  "$BENCH" ssh-check --orcd "$ORCD"
fi

JOB="$(read_job_from_orcd)"
STATE="$(job_state "$JOB")"
if [[ -z "$STATE" ]]; then
  log "no live hold for job_id=${JOB:-empty}; requesting new allocation"
  JOB=$("$BENCH" hold-h200 --orcd "$ORCD")
  STATE="$(job_state "$JOB")"
fi
log "watching job $JOB (initial state: ${STATE:-missing})"

while true; do
  STATE="$(job_state "$JOB")"
  if [[ "$STATE" == "RUNNING" ]]; then
    NODE="$(job_nodelist "$JOB")"
    log "job $JOB RUNNING on node(s): $NODE"
    if [[ "$NODE" == *2433* ]]; then
      log "ERROR: running on excluded node2433; cancel with release-h200 and fix exclude in orcd.yaml"
      exit 1
    fi
    break
  fi
  if [[ -z "$STATE" ]]; then
    log "job $JOB left the queue; requesting new hold"
    JOB=$("$BENCH" hold-h200 --orcd "$ORCD")
    STATE="$(job_state "$JOB")"
    log "new job $JOB state=${STATE:-missing}"
    sleep 10
    continue
  fi
  if [[ "$STATE" != "PENDING" && "$STATE" != "CONFIGURING" && "$STATE" != "REQUEUED" ]]; then
    log "job $JOB ended in unexpected state: $STATE"
    exit 1
  fi
  log "job $JOB $STATE — $(job_reason "$JOB") | est: $(job_start_est "$JOB")"
  sleep 30
done

log "=== allocation ready; running GPU trial queue ==="

run_continue() {
  local trial=$1
  log "continue $trial"
  "$BENCH" continue --trial "$trial" 2>&1 | tee -a "$LOG/${trial}.queue.log"
}

run_start() {
  local model=$1 lang=$2 replicate=${3:-1}
  local trial="householder-qr-v2-${lang}-${model}-r${replicate}"
  log "start $trial"
  "$BENCH" start --study "$STUDY" --model "$model" --language "$lang" \
    --replicate "$replicate" --orcd "$ORCD" \
    2>&1 | tee -a "$LOG/${trial}.queue.log"
}

run_continue householder-qr-v2-cpp-composer-2.5-r1
run_continue householder-qr-v2-julia-ka-opus-5.5-r1

run_start opus-5.5 julia-cuda 1
run_start opus-5.5 cpp 1
run_start opus-5.5 python-triton 1

log "start householder-qr-v2-julia-cuda-composer-2.5-r2"
"$BENCH" start --study "$STUDY" --model composer-2.5 --language julia-cuda \
  --replicate 2 --orcd "$ORCD" \
  2>&1 | tee -a "$LOG/householder-qr-v2-julia-cuda-composer-2.5-r2.queue.log"

log "=== GPU watcher finished successfully ==="