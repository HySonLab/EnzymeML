#!/usr/bin/env bash
# Kill the v2 training run if this SLURM step's memory cgroup approaches its
# hard limit, so the kernel OOM killer never fires. An OOM in this cgroup can
# take down the whole OOD JupyterLab session, not just the training job.
#
# Usage:  bash scripts/cgroup_watchdog.sh [threshold_gib] [pattern]

set -uo pipefail

THRESH_GIB="${1:-50}"
PATTERN="${2:-run_sweep --row gated_base}"

CG=$(awk -F: '/memory/{print $3}' /proc/self/cgroup 2>/dev/null | head -1)
LIMIT_F="/sys/fs/cgroup/memory${CG}/memory.limit_in_bytes"
USAGE_F="/sys/fs/cgroup/memory${CG}/memory.usage_in_bytes"

if [[ ! -r "$USAGE_F" ]]; then
    echo "WATCHDOG: cannot read $USAGE_F — refusing to run blind"
    exit 1
fi

LIMIT_GIB=$(( $(cat "$LIMIT_F") / 1024 / 1024 / 1024 ))
echo "WATCHDOG: cgroup limit ${LIMIT_GIB} GiB, kill threshold ${THRESH_GIB} GiB, watching '${PATTERN}'"

# Our own argv contains PATTERN, so pgrep -f matches this script too. Exclude
# our PID (and our children) or the watchdog never sees the target exit — and
# a fired pkill would take out the watchdog itself.
targets() { pgrep -f "$PATTERN" | grep -vx "$$"; }

peak=0
while true; do
    if [[ -z "$(targets)" ]]; then
        echo "WATCHDOG: target gone; peak observed ${peak} GiB. Exiting."
        exit 0
    fi
    cur=$(( $(cat "$USAGE_F") / 1024 / 1024 / 1024 ))
    (( cur > peak )) && peak=$cur && echo "WATCHDOG: new peak ${peak} GiB"
    if (( cur >= THRESH_GIB )); then
        echo "WATCHDOG: ${cur} GiB >= ${THRESH_GIB} GiB — killing '${PATTERN}' to avoid cgroup OOM"
        targets | xargs -r kill -TERM 2>/dev/null
        sleep 5
        targets | xargs -r kill -KILL 2>/dev/null
        echo "WATCHDOG: killed. Re-run with a lower WORKERS value."
        exit 2
    fi
    sleep 20
done
