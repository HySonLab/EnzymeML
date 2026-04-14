#!/bin/bash
# ==============================================================================
# EnzymeForge — Evaluate All Trained Checkpoints
# Iterates over checkpoints/{variant}/{split}/seed_{s}/best.pt, runs evaluation,
# saves per-run JSONs, then aggregates into results/master_results.csv.
# ==============================================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints"
RESULTS_DIR="${PROJECT_ROOT}/results"
DEVICE="${1:-cuda:0}"

mkdir -p "$RESULTS_DIR"

# ── Variant / split / seed definitions ────────────────────────────────────────
PRIMARY_VARIANTS=(
    baseline
    enzymeforge
    enhanced
    enzymeforge_v3_crossattn
    enzymeforge_v3_film
    enzymeforge_v3_full
    seq_only
)

ABLATION_VARIANTS=(
    cofactor_only
    seq_cofactor_only
)

ALL_SPLITS=(standard mechsplit matched_freq)
ABLATION_SPLITS=(standard mechsplit)
SEEDS=(42 123 456 789 1024)

EVALUATED=0
SKIPPED=0
FAILED=0

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

evaluate_one() {
    local variant="$1" split="$2" seed="$3"
    local ckpt="${CHECKPOINT_DIR}/${variant}/${split}/seed_${seed}/best.pt"
    local out_json="${RESULTS_DIR}/${variant}_${split}_seed_${seed}.json"

    if [[ ! -f "$ckpt" ]]; then
        log "SKIP  ${variant}/${split}/seed_${seed}  (no checkpoint)"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi

    if [[ -f "$out_json" ]]; then
        log "SKIP  ${variant}/${split}/seed_${seed}  (result exists)"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi

    log "EVAL  ${variant}/${split}/seed_${seed}"
    if python -m enzymeforge.evaluate.evaluate \
        --checkpoint "$ckpt" \
        --variant "$variant" \
        --split "$split" \
        --seed "$seed" \
        --device "$DEVICE" \
        --output "$out_json" 2>&1; then
        log "DONE  ${variant}/${split}/seed_${seed}"
        EVALUATED=$((EVALUATED + 1))
    else
        log "FAIL  ${variant}/${split}/seed_${seed}"
        FAILED=$((FAILED + 1))
    fi
}

# ── Main ──────────────────────────────────────────────────────────────────────
log "=========================================="
log "EnzymeForge — Evaluate All Checkpoints"
log "=========================================="

# Primary variants
for variant in "${PRIMARY_VARIANTS[@]}"; do
    for split in "${ALL_SPLITS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            evaluate_one "$variant" "$split" "$seed"
        done
    done
done

# Ablation variants
for variant in "${ABLATION_VARIANTS[@]}"; do
    for split in "${ABLATION_SPLITS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            evaluate_one "$variant" "$split" "$seed"
        done
    done
done

log "=========================================="
log "Evaluation complete."
log "  Evaluated: ${EVALUATED}"
log "  Skipped  : ${SKIPPED}"
log "  Failed   : ${FAILED}"
log "=========================================="

# ── Aggregate all JSONs into master CSV ───────────────────────────────────────
log "Aggregating results into ${RESULTS_DIR}/master_results.csv ..."

python3 -c "
import json, glob, csv, os

results_dir = '${RESULTS_DIR}'
json_files = sorted(glob.glob(os.path.join(results_dir, '*.json')))

if not json_files:
    print('No JSON result files found — skipping aggregation.')
    raise SystemExit(0)

# Collect all rows; discover all keys from the union of all JSONs
rows = []
all_keys = set()
for jf in json_files:
    try:
        with open(jf) as f:
            data = json.load(f)
        # Inject filename metadata if not already present
        fname = os.path.basename(jf).replace('.json', '')
        parts = fname.rsplit('_seed_', 1)
        if 'variant' not in data:
            # e.g. enzymeforge_v3_crossattn_standard_seed_42
            # split is the last token before _seed_
            tokens = parts[0].rsplit('_', 1)
            data.setdefault('variant', tokens[0])
            data.setdefault('split', tokens[1])
        if 'seed' not in data and len(parts) == 2:
            data['seed'] = int(parts[1])
        all_keys.update(data.keys())
        rows.append(data)
    except Exception as e:
        print(f'Warning: could not load {jf}: {e}')

# Deterministic column order: variant, split, seed first, then sorted rest
priority = ['variant', 'split', 'seed']
columns = [k for k in priority if k in all_keys]
columns += sorted(all_keys - set(priority))

out_csv = os.path.join(results_dir, 'master_results.csv')
with open(out_csv, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

print(f'Wrote {len(rows)} rows to {out_csv}')
"

log "Done."
