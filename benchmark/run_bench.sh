#!/bin/bash
# Detached OptuML benchmark runner for cardenal.
# Usage: run_bench.sh <run-dir> [extra benchmark.py args...]
#
# Writes <run-dir>/run.log and <run-dir>/STATUS; STATUS ends in STATUS=DONE,
# STATUS=FAILED or STATUS=STALLED so a later session can tell what happened
# without reading the log.
#
# A watchdog kills the run if run.log goes untouched for STALL_LIMIT seconds.
# A single algorithm (RoughSetClassifier on a 914-column fingerprint matrix)
# once wedged the whole run for 19 h: the per-trial timeout is soft, so timed-out
# CV threads keep running and 128 of them starved the main loop via the GIL.
set -u
RUN_DIR="$1"; shift
REPO="$HOME/github/optuml"
PY="$HOME/miniconda3/envs/optuml/bin/python"
STALL_LIMIT=${STALL_LIMIT:-1800}   # seconds of no log output before abort
mkdir -p "$RUN_DIR"
cd "$REPO" || exit 1
LOG="$RUN_DIR/run.log"
: > "$LOG"

{
  echo "host=$(hostname)"
  echo "started=$(date -Is)"
  echo "commit=$(git rev-parse --short HEAD) (+uncommitted working tree)"
  echo "python=$($PY -V 2>&1)"
  echo "args=$*"
  echo "stall_limit_s=$STALL_LIMIT"
  echo "STATUS=RUNNING"
} > "$RUN_DIR/STATUS"

"$PY" -u benchmark/benchmark.py --output-dir "$RUN_DIR" "$@" > "$LOG" 2>&1 &
BENCH_PID=$!

# Watchdog: abort a run whose log has stopped growing.
STALLED=0
while kill -0 "$BENCH_PID" 2>/dev/null; do
  sleep 60
  kill -0 "$BENCH_PID" 2>/dev/null || break
  AGE=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  if [ "$AGE" -ge "$STALL_LIMIT" ]; then
    STALLED=1
    STALLED_AT=$(grep -v '^[[:space:]]*$' "$LOG" | tail -1)   # read before we append to the log
    {
      echo ""
      echo "=== WATCHDOG: no log output for ${AGE}s (limit ${STALL_LIMIT}s), aborting ==="
      echo "=== stalled on: ${STALLED_AT} ==="
    } >> "$LOG"
    kill "$BENCH_PID" 2>/dev/null
    sleep 10
    kill -9 "$BENCH_PID" 2>/dev/null
    break
  fi
done

wait "$BENCH_PID" 2>/dev/null
RC=$?

{
  echo "finished=$(date -Is)"
  echo "rc=$RC"
  if [ "$STALLED" -eq 1 ]; then
    echo "stalled_on=${STALLED_AT}"
    echo "STATUS=STALLED"
  elif [ "$RC" -eq 0 ]; then
    echo "STATUS=DONE"
  else
    echo "STATUS=FAILED"
  fi
} >> "$RUN_DIR/STATUS"
