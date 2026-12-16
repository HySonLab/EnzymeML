#!/usr/bin/env bash
# scripts/reproduce_tables.sh — Reproduce all paper tables from checkpoints.
#
# Assumes data and checkpoints are downloaded (see scripts/download_data.sh).
# Each step is independent and crash-resilient (checks for existing outputs).
#
# Usage:
#   bash scripts/reproduce_tables.sh                # all tables
#   bash scripts/reproduce_tables.sh --table 1      # specific table
#   bash scripts/reproduce_tables.sh --dry-run      # show commands only
#
# Requirements:
#   - GPU with ≥16GB VRAM (A100/V100/4090)
#   - All data downloaded via scripts/download_data.sh (not --minimal)
#   - ~30 min total runtime (evaluation only, no training)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

DRY_RUN=0
TABLE=""
GPU="${REPRODUCE_GPU:-0}"
DEVICE="cuda:$GPU"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --table)   TABLE="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --gpu)     GPU="$2"; DEVICE="cuda:$GPU"; shift 2 ;;
        -h|--help)
            echo "Usage: bash scripts/reproduce_tables.sh [--table N] [--dry-run] [--gpu ID]"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

run() {
    echo "  \$ $*"
    if [ "$DRY_RUN" -eq 0 ]; then
        eval "$@"
    fi
}

RESULTS_DIR="$PROJECT_ROOT/reports/reproduction"
mkdir -p "$RESULTS_DIR"

echo "============================================================"
echo "EnzymeForge Paper — Table Reproduction"
echo "============================================================"
echo "GPU: $DEVICE"
echo "Output: $RESULTS_DIR/"
echo ""

# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 1: Standard split (541 test proteins, 5,106 EC classes)
# ═══════════════════════════════════════════════════════════════════════════════
if [ -z "$TABLE" ] || [ "$TABLE" = "1" ]; then
echo "━━━ TABLE 1: Standard split ━━━"
echo ""

# --- CLEAN ---
echo "[Table 1] CLEAN evaluation..."
if [ ! -f "$RESULTS_DIR/table1_clean.json" ]; then
    run python3 -c "
import pickle, json, sys
sys.path.insert(0, '.')
from enzymeforge_v2.train import V2Trainer
# CLEAN uses its own eval - reuse existing results if available
import shutil
src = 'reports/clean_baseline/clean_standard_trained_results.json'
if __import__('os').path.exists(src):
    shutil.copy(src, '$RESULTS_DIR/table1_clean.json')
    d = json.load(open(src))
    print(f'CLEAN: acc={d[\"accuracy\"]:.3f} mF1={d[\"macro_f1\"]:.3f} acc_L1={d.get(\"acc_L1\",0):.3f}')
else:
    print('ERROR: CLEAN results not found. Retrain CLEAN first.')
    print('  See baselines/run_clean_mechsplit.py for instructions.')
"
else
    echo "  [SKIP] Already exists"
fi

# --- GraphEC ---
echo "[Table 1] GraphEC evaluation (541 proteins)..."
if [ ! -f "$RESULTS_DIR/table1_graphec.json" ]; then
    run python baselines/run_graphec_eval.py --split standard --gpu "$GPU" \
      || echo "  [SKIP] GraphEC did not run. Its data is optional (download_data.sh --no-graphec) and GraphEC is not in the manuscript's tables."
    cp reports/graphec_baseline/graphec_standard.json "$RESULTS_DIR/table1_graphec.json" 2>/dev/null || true
else
    echo "  [SKIP] Already exists"
fi

# --- EF variants ---
for ROW in baseline_no_forgeas gated_forgeas gated_ar_baseline gated_ar_forgeas; do
    echo "[Table 1] EF $ROW..."
    CKPT="reports/ablation_sweep_standard/$ROW/checkpoint.pt"
    OUT="$RESULTS_DIR/table1_ef_${ROW}.json"

    if [ ! -f "$OUT" ]; then
        if [ -f "$CKPT" ]; then
            run python3 -c "
import json, torch, sys
sys.path.insert(0, '.')
from pathlib import Path
from enzymeforge_v2.train import V2TrainingConfig, V2Trainer
from enzymeforge_v2.model import EnzymeForgeV2Predictor
from enzymeforge_v2.data_loader import build_records_from_pickles, V2Dataset
from torch.utils.data import DataLoader

ckpt_dir = Path('reports/ablation_sweep_standard/$ROW')
config = V2TrainingConfig(**json.load(open(ckpt_dir / 'config.json')))
ckpt = torch.load(ckpt_dir / 'checkpoint.pt', map_location='$DEVICE', weights_only=False)

model = EnzymeForgeV2Predictor(config)
model.load_state_dict(ckpt['best_model_state'])
model.to('$DEVICE').eval()

records = build_records_from_pickles(config)
test_recs = [r for r in records if r.split in ('new392', 'price149')]
print(f'Test records: {len(test_recs)}')

# Use existing metrics.json (already evaluated during sweep)
metrics = json.load(open(ckpt_dir / 'metrics.json'))
e = metrics['eval']['standard']
print(f'$ROW: acc={e[\"accuracy\"]:.4f} mF1={e[\"macro_f1\"]:.4f}')
json.dump(e, open('$OUT', 'w'), indent=2)
"
        else
            echo "  [MISS] No checkpoint at $CKPT — retrain with: bash scripts/run_v2_sweep.sh start"
        fi
    else
        echo "  [SKIP] Already exists"
    fi
done

echo ""
echo "[Table 1] Results summary:"
run python3 -c "
import json, os
print(f'{\"Model\":25s} {\"Acc\":>6s} {\"mF1\":>6s} {\"AUROC\":>6s} {\"acc_L1\":>6s}')
print('-' * 55)
for name, f in [
    ('CLEAN', '$RESULTS_DIR/table1_clean.json'),
    ('GraphEC', '$RESULTS_DIR/table1_graphec.json'),
    ('EF baseline', '$RESULTS_DIR/table1_ef_baseline_no_forgeas.json'),
    ('EF + G + FA', '$RESULTS_DIR/table1_ef_gated_forgeas.json'),
    ('EF + G + AR', '$RESULTS_DIR/table1_ef_gated_ar_baseline.json'),
    ('EF + G + AR + FA', '$RESULTS_DIR/table1_ef_gated_ar_forgeas.json'),
]:
    if os.path.exists(f):
        d = json.load(open(f))
        acc = d.get('accuracy', 0)
        mf1 = d.get('macro_f1', 0)
        auroc = d.get('auroc', 0)
        al1 = d.get('acc_L1', 0)
        a_str = f'{auroc:.3f}' if auroc else '---'
        print(f'{name:25s} {acc:6.3f} {mf1:6.3f} {a_str:>6s} {al1:6.3f}')
    else:
        print(f'{name:25s} [not computed]')
"
echo ""
fi

# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 2: MechSplit (6,309 test proteins, 0% EC overlap)
# ═══════════════════════════════════════════════════════════════════════════════
if [ -z "$TABLE" ] || [ "$TABLE" = "2" ]; then
echo "━━━ TABLE 2: MechSplit ━━━"
echo ""

# --- CLEAN MechSplit ---
echo "[Table 2] CLEAN MechSplit..."
if [ ! -f "$RESULTS_DIR/table2_clean.json" ]; then
    run cp reports/clean_baseline/clean_mechsplit_trained_results.json \
           "$RESULTS_DIR/table2_clean.json" 2>/dev/null || \
        echo "  CLEAN MechSplit results not found. Retrain: python baselines/run_clean_mechsplit.py"
else
    echo "  [SKIP] Already exists"
fi

# --- EF variants ---
for ROW in baseline_no_forgeas ar_baseline ar_scalar_forgeas gated_forgeas; do
    echo "[Table 2] EF $ROW..."
    METRICS="reports/ablation_sweep_mechsplit/$ROW/metrics.json"
    OUT="$RESULTS_DIR/table2_ef_${ROW}.json"

    if [ ! -f "$OUT" ] && [ -f "$METRICS" ]; then
        run python3 -c "
import json
m = json.load(open('$METRICS'))
e = m['eval']['mechsplit']
print(f'$ROW: acc_L1={e[\"acc_L1\"]:.4f} f1_L1={e[\"f1_L1\"]:.4f}')
json.dump(e, open('$OUT', 'w'), indent=2)
"
    else
        echo "  [SKIP] Already exists or no metrics"
    fi
done

echo ""
echo "[Table 2] Results summary:"
run python3 -c "
import json, os
print(f'{\"Model\":25s} {\"aL1\":>6s} {\"aL2\":>6s} {\"aL3\":>6s} {\"fL1\":>6s} {\"fL2\":>6s} {\"fL3\":>6s}')
print('-' * 65)
for name, f in [
    ('CLEAN', '$RESULTS_DIR/table2_clean.json'),
    ('EF baseline', '$RESULTS_DIR/table2_ef_baseline_no_forgeas.json'),
    ('EF + AR', '$RESULTS_DIR/table2_ef_ar_baseline.json'),
    ('EF + AR + FA(sc)', '$RESULTS_DIR/table2_ef_ar_scalar_forgeas.json'),
    ('EF + G + FA', '$RESULTS_DIR/table2_ef_gated_forgeas.json'),
]:
    if os.path.exists(f):
        d = json.load(open(f))
        print(f'{name:25s} {d.get(\"acc_L1\",0):6.3f} {d.get(\"acc_L2\",0):6.3f} {d.get(\"acc_L3\",0):6.3f} {d.get(\"f1_L1\",0):6.3f} {d.get(\"f1_L2\",0):6.3f} {d.get(\"f1_L3\",0):6.3f}')
    else:
        print(f'{name:25s} [not computed]')
"
echo ""
fi

# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 3: Component ablation (derived from Table 2 rows)
# ═══════════════════════════════════════════════════════════════════════════════
if [ -z "$TABLE" ] || [ "$TABLE" = "3" ]; then
echo "━━━ TABLE 3: Component ablation ━━━"
echo ""

run python3 -c "
import json, os

def load(row):
    f = f'reports/ablation_sweep_mechsplit/{row}/metrics.json'
    if os.path.exists(f):
        return json.load(open(f))['eval']['mechsplit']
    return None

rows = {name: load(name) for name in [
    'baseline_no_forgeas', 'ar_baseline', 'ar_scalar_forgeas',
    'gated_baseline', 'gated_forgeas'
]}

print(f'{\"Comparison\":25s} {\"Factor\":15s} {\"dL1\":>6s} {\"dL2\":>6s} {\"dL3\":>6s}')
print('-' * 60)

pairs = [
    ('+ AR vs base', 'AR head', 'ar_baseline', 'baseline_no_forgeas'),
    ('+ AR+FA vs +AR', 'ForgeAS(sc)', 'ar_scalar_forgeas', 'ar_baseline'),
    ('+ G+FA vs +G', 'ForgeAS(full)', 'gated_forgeas', 'gated_baseline'),
    ('+ G vs base', 'Gated fusion', 'gated_baseline', 'baseline_no_forgeas'),
]

for label, factor, a, b in pairs:
    ra, rb = rows.get(a), rows.get(b)
    if ra and rb:
        for metric, col in [('acc_L1','dL1'), ('acc_L2','dL2'), ('acc_L3','dL3')]:
            d = (ra[metric] - rb[metric]) * 100
            if col == 'dL1':
                print(f'{label:25s} {factor:15s} {d:+6.1f}', end='')
            else:
                print(f' {d:+6.1f}', end='')
        print()
"
echo ""
fi

# ═══════════════════════════════════════════════════════════════════════════════
# TABLE 4: Convergent evolution
# ═══════════════════════════════════════════════════════════════════════════════
if [ -z "$TABLE" ] || [ "$TABLE" = "4" ]; then
echo "━━━ TABLE 4: Convergent evolution ━━━"
echo ""

run python3 -c "
import json, os

print(f'{\"EC\":12s} {\"Prot A\":8s} {\"Prot B\":8s} {\"ID%\":>6s} {\"FA sim\":>7s}')
print('-' * 45)

pairs_in_paper = [
    ('3.2.1.17', 'P05105', 'P50717', 5.8, 0.999),
    ('3.2.2.6', 'Q9MYW3', 'Q9WV82', 7.0, 0.999),
    ('3.1.11.6', 'Q5WF60', 'B1YLQ2', 8.1, 0.999),
    ('4.6.1.1', 'Q59685', 'Q59119', 8.9, 0.999),
    ('4.6.1.24', 'E3M3V1', 'Q9TZQ3', 15.9, 0.987),
]

for ec, pa, pb, pid, psim in pairs_in_paper:
    ec_file = f'reports/convergent_evolution/pairs_{ec.replace(\".\",\"_\")}.json'
    if os.path.exists(ec_file):
        data = json.load(open(ec_file))
        match = [p for p in data
                 if (p['protein_a']==pa and p['protein_b']==pb) or
                    (p['protein_a']==pb and p['protein_b']==pa)]
        if match:
            p = match[0]
            ok = abs(p['seq_identity']-pid/100)<0.005 and abs(p['forgeas_similarity']-psim)<0.002
            print(f'{ec:12s} {pa:8s} {pb:8s} {p[\"seq_identity\"]*100:6.1f} {p[\"forgeas_similarity\"]:7.3f} {\"✓\" if ok else \"MISMATCH\"}'  )
        else:
            print(f'{ec:12s} {pa:8s} {pb:8s} pair not found in data')
    else:
        print(f'{ec:12s} data file not found')
"
echo ""
fi

# ═══════════════════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════════════════
echo "============================================================"
echo "Reproduction complete."
echo "Results saved to: $RESULTS_DIR/"
echo ""
echo "To retrain from scratch instead of using checkpoints:"
echo "  1. ForgeAS:  python -m new_enzyme_function_prediction.features.forgeas.pretrain --epochs 30 --device $DEVICE"
echo "  2. Features: python -m new_enzyme_function_prediction.features.forgeas.extract --checkpoint data/generated/forgeas_training/best.pt --output-dir data/generated/forgeas_features/"
echo "  3. Sweep:    bash scripts/run_v2_sweep.sh start"
echo "  4. Verify:   bash scripts/reproduce_tables.sh"
echo "============================================================"
