#!/usr/bin/env bash
# scripts/run_v2_sweep.sh — launch, track, and manage v2 ablation sweeps.
#
# Usage:
#   bash scripts/run_v2_sweep.sh start                  # launch both splits (default GPUs 0,1)
#   bash scripts/run_v2_sweep.sh start --split standard  # launch one split only
#   bash scripts/run_v2_sweep.sh start --split mechsplit --gpu 1
#   bash scripts/run_v2_sweep.sh start --row ar_baseline --split standard
#   bash scripts/run_v2_sweep.sh start --row ar_scalar_forgeas_nocofactor \
#       --split mechsplit --seed 42 --run-disabled --output-dir reports/cofactor_delta_YYYYMMDD
#   bash scripts/run_v2_sweep.sh status                 # check running sweeps
#   bash scripts/run_v2_sweep.sh logs                   # tail latest logs
#   bash scripts/run_v2_sweep.sh logs --split mechsplit  # tail one split's log
#   bash scripts/run_v2_sweep.sh stop                   # kill all running sweeps
#   bash scripts/run_v2_sweep.sh clean                  # delete all results + logs
#   bash scripts/run_v2_sweep.sh results                # print metrics summary
#
# Environment:
#   V2_EPOCHS       — override epoch count (default: 30)
#   V2_BATCH_SIZE   — override batch size (default: 4)
#   V2_LR           — override learning rate (default: 1e-4)
#   V2_NUM_WORKERS  — override data loader workers (default: 0)

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPORTS_DIR="${PROJECT_ROOT}/reports"
IDS_DIR="${PROJECT_ROOT}/enzymeforge_v2/ablation/ids"

EPOCHS="${V2_EPOCHS:-30}"
BATCH_SIZE="${V2_BATCH_SIZE:-16}"
LR="${V2_LR:-1e-4}"
NUM_WORKERS="${V2_NUM_WORKERS:-0}"

# Default GPU assignment: standard → cuda:0, mechsplit → cuda:1
GPU_STANDARD="${V2_GPU_STANDARD:-0}"
GPU_MECHSPLIT="${V2_GPU_MECHSPLIT:-1}"

# Splits and their configs
declare -A SPLIT_TRAIN_IDS=(
    [standard]="${IDS_DIR}/train_standard.txt"
    [mechsplit]="${IDS_DIR}/train_mechsplit.txt"
)
declare -A SPLIT_TEST_FLAG=(
    [standard]="--standard-test-ids-file"
    [mechsplit]="--mechsplit-test-ids-file"
)
declare -A SPLIT_TEST_IDS=(
    [standard]="${IDS_DIR}/standard.txt"
    [mechsplit]="${IDS_DIR}/mechsplit.txt"
)
declare -A SPLIT_GPU=(
    [standard]="${GPU_STANDARD}"
    [mechsplit]="${GPU_MECHSPLIT}"
)

# PID file location
PID_DIR="${REPORTS_DIR}/.sweep_pids"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
log() { echo "[v2-sweep] $(date +%H:%M:%S) $*"; }
die() { echo "[v2-sweep] ERROR: $*" >&2; exit 1; }

_pid_file() { echo "${PID_DIR}/${1}.pid"; }

_is_running() {
    local pidfile="$(_pid_file "$1")"
    [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null
}

_output_dir() { echo "${REPORTS_DIR}/ablation_sweep_${1}"; }
_log_file()   { echo "${REPORTS_DIR}/sweep_${1}.log"; }

# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

cmd_start() {
    local splits=()
    local row_flag=""
    local gpu_override=""

    local seed_flag=""
    local outdir_override=""

    # Parse sub-args
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --split)    splits+=("$2"); shift 2 ;;
            --row)      row_flag="--row $2"; shift 2 ;;
            --gpu)      gpu_override="$2"; shift 2 ;;
            --seed)     seed_flag="--seed $2"; shift 2 ;;
            --output-dir) outdir_override="$2"; shift 2 ;;
            --dry-run)  row_flag="${row_flag} --dry-run"; shift ;;
            # Rows that ship enabled=False (the cofactor-ablation pair) are
            # skipped by run_single_row unless this is passed through.
            --run-disabled) row_flag="${row_flag} --run-disabled"; shift ;;
            *)          die "Unknown start arg: $1" ;;
        esac
    done

    # Default: both splits
    if [[ ${#splits[@]} -eq 0 ]]; then
        splits=(standard mechsplit)
    fi

    mkdir -p "${PID_DIR}"

    for split in "${splits[@]}"; do
        if _is_running "$split"; then
            log "${split} sweep already running (PID $(cat "$(_pid_file "$split")")). Use 'stop' first."
            continue
        fi

        local gpu="${gpu_override:-${SPLIT_GPU[$split]}}"
        local outdir="${outdir_override:-$(_output_dir "$split")}"
        local logfile="$(_log_file "$split")"
        local train_ids="${SPLIT_TRAIN_IDS[$split]}"
        local test_flag="${SPLIT_TEST_FLAG[$split]}"
        local test_ids="${SPLIT_TEST_IDS[$split]}"

        [[ -f "$train_ids" ]] || die "Train IDs not found: $train_ids"
        [[ -f "$test_ids" ]]  || die "Test IDs not found: $test_ids"

        local sweep_args="${row_flag:---all}"

        log "Starting ${split} sweep on cuda:${gpu} → ${outdir}"
        log "  Log: ${logfile}"

        setsid python -u -m enzymeforge_v2.ablation.run_sweep \
            ${sweep_args} \
            ${seed_flag} \
            --output-dir "$outdir" \
            --train-uniprot-ids-file "$train_ids" \
            ${test_flag} "$test_ids" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --num-workers "$NUM_WORKERS" \
            --lr "$LR" \
            --device "cuda:${gpu}" \
            > "$logfile" 2>&1 &

        local pid=$!
        disown "$pid"
        echo "$pid" > "$(_pid_file "$split")"
        log "  PID: ${pid}"
    done
}

cmd_status() {
    echo ""
    echo "=== v2 Sweep Status ==="
    echo ""
    for split in standard mechsplit; do
        local pidfile="$(_pid_file "$split")"
        if _is_running "$split"; then
            local pid
            pid=$(cat "$pidfile")
            local elapsed
            elapsed=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ')
            local outdir="$(_output_dir "$split")"

            # Count completed rows
            local done=0
            local total=0
            if [[ -d "$outdir" ]]; then
                done=$(find "$outdir" -name "metrics.json" 2>/dev/null | wc -l)
                total=$(find "$outdir" -mindepth 1 -maxdepth 1 -type d ! -name "_empty_cache" 2>/dev/null | wc -l)
            fi

            # Current row from log
            local current=""
            local logfile="$(_log_file "$split")"
            if [[ -f "$logfile" ]]; then
                current=$(grep -oP '=== row \d+: \K\S+' "$logfile" | tail -1)
            fi

            echo "  ${split}: RUNNING  pid=${pid}  elapsed=${elapsed}  rows=${done}/${total}  current=${current:-?}"
        elif [[ -f "$pidfile" ]]; then
            echo "  ${split}: FINISHED (PID file exists but process exited)"
            rm -f "$pidfile"
        else
            # Check if results exist
            local outdir="$(_output_dir "$split")"
            if [[ -d "$outdir" ]]; then
                local done
                done=$(find "$outdir" -name "metrics.json" 2>/dev/null | wc -l)
                echo "  ${split}: DONE     ${done} rows completed"
            else
                echo "  ${split}: NOT STARTED"
            fi
        fi
    done

    echo ""
    echo "=== GPU Usage ==="
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
    echo ""
}

cmd_logs() {
    local split=""
    local lines=50

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --split) split="$2"; shift 2 ;;
            -n)      lines="$2"; shift 2 ;;
            *)       die "Unknown logs arg: $1" ;;
        esac
    done

    if [[ -n "$split" ]]; then
        local logfile="$(_log_file "$split")"
        [[ -f "$logfile" ]] || die "No log file: $logfile"
        tail -n "$lines" "$logfile"
    else
        # Show last N lines from both
        for s in standard mechsplit; do
            local logfile="$(_log_file "$s")"
            if [[ -f "$logfile" ]]; then
                echo "=== ${s} (last ${lines} lines) ==="
                tail -n "$lines" "$logfile"
                echo ""
            fi
        done
    fi
}

cmd_stop() {
    for split in standard mechsplit; do
        if _is_running "$split"; then
            local pid
            pid=$(cat "$(_pid_file "$split")")
            log "Killing ${split} sweep (PID ${pid})"
            kill "$pid" 2>/dev/null || true
            rm -f "$(_pid_file "$split")"
        else
            log "${split}: not running"
        fi
    done
}

cmd_clean() {
    cmd_stop 2>/dev/null || true

    log "Deleting sweep results and logs..."
    rm -rf "${REPORTS_DIR}/ablation_sweep_standard/"
    rm -rf "${REPORTS_DIR}/ablation_sweep_mechsplit/"
    rm -f  "${REPORTS_DIR}"/sweep_*.log
    rm -rf "${PID_DIR}"
    log "Done."
}

cmd_results() {
    echo ""
    echo "=== v2 Sweep Results ==="

    for split in standard mechsplit; do
        local outdir="$(_output_dir "$split")"
        if [[ ! -d "$outdir" ]]; then
            echo ""
            echo "--- ${split}: no results ---"
            continue
        fi

        echo ""
        echo "--- ${split} ---"
        printf "%-25s %8s %8s %8s %8s %8s %8s\n" \
            "row" "acc" "macro_f1" "top_1" "acc_L1" "acc_L2" "acc_L3"
        echo "--------------------------------------------------------------------------------"

        for metrics_file in "$outdir"/*/metrics.json; do
            [[ -f "$metrics_file" ]] || continue
            local row_name
            row_name=$(python3 -c "
import json, sys
d = json.load(open('$metrics_file'))
name = d.get('row_name', '?')
e = d.get('eval', {})
# Pick the relevant split
s = e.get('${split}', e.get('standard', e.get('mechsplit', {})))

def fmt(v):
    if v is None:
        return '       -'
    try:
        return f'{float(v):8.4f}'
    except (TypeError, ValueError):
        return f'{str(v):>8s}'

print(f\"{name:<25s} {fmt(s.get('accuracy'))} {fmt(s.get('macro_f1'))} {fmt(s.get('top_1'))} {fmt(s.get('acc_L1'))} {fmt(s.get('acc_L2'))} {fmt(s.get('acc_L3'))}\")
" 2>/dev/null) || continue
            echo "$row_name"
        done
    done
    echo ""
}

# ---------------------------------------------------------------------------
# Main dispatch
# ---------------------------------------------------------------------------
CMD="${1:-help}"
shift || true

case "$CMD" in
    start)   cmd_start "$@" ;;
    status)  cmd_status "$@" ;;
    logs)    cmd_logs "$@" ;;
    stop)    cmd_stop "$@" ;;
    clean)   cmd_clean "$@" ;;
    results) cmd_results "$@" ;;
    help|--help|-h)
        echo "Usage: bash scripts/run_v2_sweep.sh <command> [options]"
        echo ""
        echo "Commands:"
        echo "  start   [--split standard|mechsplit] [--row NAME] [--gpu N] [--dry-run]"
        echo "  status  — show running sweeps, progress, GPU usage"
        echo "  logs    [--split NAME] [-n LINES] — tail sweep logs"
        echo "  stop    — kill all running sweeps"
        echo "  clean   — stop + delete all results, logs, and checkpoints"
        echo "  results — print metrics table from completed rows"
        echo ""
        echo "Environment variables:"
        echo "  V2_EPOCHS=30  V2_BATCH_SIZE=4  V2_LR=1e-4"
        echo "  V2_GPU_STANDARD=0  V2_GPU_MECHSPLIT=1"
        ;;
    *)
        die "Unknown command: $CMD. Run with 'help' for usage."
        ;;
esac
