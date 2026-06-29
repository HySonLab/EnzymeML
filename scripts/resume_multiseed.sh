#!/usr/bin/env bash
# scripts/resume_multiseed.sh — Resume multi-seed from where it stopped.
# Checks which seed-row combos are missing and runs them.
set -euo pipefail
cd "$(dirname "$0")/.."

MECH_DIR="reports/reviewer_experiments/multiseed"
STD_DIR="reports/reviewer_experiments/multiseed_standard"
TRAIN_MECH="enzymeforge_v2/ablation/ids/train_mechsplit.txt"
TRAIN_STD="enzymeforge_v2/ablation/ids/train_standard.txt"
TEST_MECH="enzymeforge_v2/ablation/ids/mechsplit.txt"
TEST_STD="enzymeforge_v2/ablation/ids/standard.txt"
ROWS="baseline_no_forgeas ar_baseline gated_forgeas gated_ar_forgeas ar_scalar_forgeas"
SEEDS="43 44"

run_one() {
    local row="$1" seed="$2" gpu="$3" split="$4"
    local outdir train_ids test_flag test_ids
    if [[ "$split" == "mechsplit" ]]; then
        outdir="${MECH_DIR}/${row}_seed${seed}"
        train_ids="$TRAIN_MECH"
        test_flag="--mechsplit-test-ids-file $TEST_MECH --standard-test-ids-file $TEST_STD"
    else
        outdir="${STD_DIR}/${row}_seed${seed}"
        train_ids="$TRAIN_STD"
        test_flag="--standard-test-ids-file $TEST_STD"
    fi

    local metrics="${outdir}/${row}/metrics.json"
    if [[ -f "$metrics" ]]; then
        return 0  # already done
    fi

    local epochs=30
    if echo "$row" | grep -qE "ar_|gated_ar"; then
        epochs=50
    fi

    mkdir -p "$outdir"
    echo "  [$(date '+%H:%M')] ${split}/${row}/seed${seed} → cuda:${gpu} (${epochs} epochs)"

    nohup python -u -m enzymeforge_v2.ablation.run_sweep \
        --row "$row" \
        --seed "$seed" \
        --device "cuda:${gpu}" \
        --epochs "$epochs" \
        --batch-size 16 \
        --gradient-accumulation-steps 4 \
        --output-dir "$outdir" \
        --train-uniprot-ids-file "$train_ids" \
        $test_flag \
        --log-level WARNING \
        > "${outdir}/train.log" 2>&1 &
    echo "$!"
}

echo "=== $(date) === Resume multi-seed ==="

# ── Phase 1: MechSplit missing seeds ──
echo ""
echo "Phase 1: MechSplit"
for row in $ROWS; do
    for seed in $SEEDS; do
        f="${MECH_DIR}/${row}_seed${seed}/${row}/metrics.json"
        if [[ ! -f "$f" ]]; then
            # Assign GPU: alternate between 0 and 1
            # Run pairs: find another missing one for the other GPU
            echo "  MISSING: mechsplit/${row}/seed${seed}"
        fi
    done
done

# Run missing MechSplit pairs (2 at a time)
missing_mech=()
for row in $ROWS; do
    for seed in $SEEDS; do
        f="${MECH_DIR}/${row}_seed${seed}/${row}/metrics.json"
        [[ -f "$f" ]] || missing_mech+=("${row}:${seed}")
    done
done

echo "  Missing MechSplit: ${#missing_mech[@]} combos"
i=0
while [[ $i -lt ${#missing_mech[@]} ]]; do
    item0="${missing_mech[$i]}"
    row0="${item0%:*}"; seed0="${item0#*:}"

    item1=""
    if [[ $((i+1)) -lt ${#missing_mech[@]} ]]; then
        item1="${missing_mech[$((i+1))]}"
    fi

    pid0=$(run_one "$row0" "$seed0" 0 mechsplit)

    if [[ -n "$item1" ]]; then
        row1="${item1%:*}"; seed1="${item1#*:}"
        pid1=$(run_one "$row1" "$seed1" 1 mechsplit)
        echo "  Waiting for $row0 seed$seed0 (GPU0) + $row1 seed$seed1 (GPU1)..."
        wait "$pid0" "$pid1" 2>/dev/null || true
        i=$((i + 2))
    else
        echo "  Waiting for $row0 seed$seed0 (GPU0)..."
        wait "$pid0" 2>/dev/null || true
        i=$((i + 1))
    fi
done

echo ""
echo "Phase 1 complete. Checking MechSplit..."
mech_done=0
for row in $ROWS; do
    for seed in 42 $SEEDS; do
        if [[ "$seed" == "42" ]]; then
            f="reports/ablation_sweep_mechsplit/${row}/metrics.json"
        else
            f="${MECH_DIR}/${row}_seed${seed}/${row}/metrics.json"
        fi
        [[ -f "$f" ]] && mech_done=$((mech_done + 1))
    done
done
echo "  MechSplit: ${mech_done}/15"

# ── Phase 2: Standard missing seeds ──
echo ""
echo "Phase 2: Standard"
missing_std=()
for row in $ROWS; do
    for seed in $SEEDS; do
        f="${STD_DIR}/${row}_seed${seed}/${row}/metrics.json"
        [[ -f "$f" ]] || missing_std+=("${row}:${seed}")
    done
done

echo "  Missing Standard: ${#missing_std[@]} combos"
i=0
while [[ $i -lt ${#missing_std[@]} ]]; do
    item0="${missing_std[$i]}"
    row0="${item0%:*}"; seed0="${item0#*:}"

    item1=""
    if [[ $((i+1)) -lt ${#missing_std[@]} ]]; then
        item1="${missing_std[$((i+1))]}"
    fi

    pid0=$(run_one "$row0" "$seed0" 0 standard)

    if [[ -n "$item1" ]]; then
        row1="${item1%:*}"; seed1="${item1#*:}"
        pid1=$(run_one "$row1" "$seed1" 1 standard)
        echo "  Waiting for $row0 seed$seed0 (GPU0) + $row1 seed$seed1 (GPU1)..."
        wait "$pid0" "$pid1" 2>/dev/null || true
        i=$((i + 2))
    else
        echo "  Waiting for $row0 seed$seed0 (GPU0)..."
        wait "$pid0" 2>/dev/null || true
        i=$((i + 1))
    fi
done

echo ""
echo "Phase 2 complete. Checking Standard..."
std_done=0
for row in $ROWS; do
    for seed in 42 $SEEDS; do
        if [[ "$seed" == "42" ]]; then
            f="reports/ablation_sweep_standard/${row}/metrics.json"
        else
            f="${STD_DIR}/${row}_seed${seed}/${row}/metrics.json"
        fi
        [[ -f "$f" ]] && std_done=$((std_done + 1))
    done
done
echo "  Standard: ${std_done}/15"

# ── Phase 3: Collect ──
echo ""
echo "Phase 3: Collecting all results..."
python3 scripts/collect_all_multiseed.py --apply

echo ""
echo "=== $(date) === All multi-seed complete ==="
