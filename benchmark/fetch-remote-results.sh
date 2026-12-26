#!/bin/bash
# Check on / fetch a detached benchmark run from the remote host (see CLAUDE.md, memory).
#
#   benchmark/fetch-remote-results.sh status          # is it still running?
#   benchmark/fetch-remote-results.sh log [N]         # last N lines of the run log
#   benchmark/fetch-remote-results.sh fetch [dest]    # copy results here
#
# The run is launched with:
#   rsync -az --delete --exclude .git/ --exclude __pycache__/ --exclude '*.pyc' \
#         --exclude '*.log' --exclude dist/ --exclude .pytest_cache/ \
#         --exclude '*.egg-info/' --exclude benchmark/results/ --exclude runs/ \
#         ./ cardenal:github/optuml/
#   ssh cardenal 'tmux new-session -d -s optuml-bench \
#         "~/github/optuml/run_bench.sh ~/github/optuml/runs/<name>"'
set -u
HOST=${BENCH_HOST:-cardenal}
RUN=${BENCH_RUN:-runs/20261226-full}
REMOTE="github/optuml/$RUN"

case "${1:-status}" in
  status)
    ssh "$HOST" "cat $REMOTE/STATUS; echo '--- tmux ---'; tmux ls 2>&1; echo '--- last line ---'; tail -3 $REMOTE/run.log"
    ;;
  log)
    ssh "$HOST" "tail -${2:-60} $REMOTE/run.log"
    ;;
  fetch)
    DEST=${2:-benchmark/results}
    mkdir -p "$DEST"
    rsync -avz "$HOST:$REMOTE/" "$DEST/"
    echo "Fetched into $DEST — regenerate plots with:"
    echo "  conda run -n optuml python benchmark/benchmark-plot.py $DEST/benchmark_results.csv"
    ;;
  *)
    sed -n '2,10p' "$0"; exit 1
    ;;
esac
