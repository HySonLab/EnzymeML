#!/usr/bin/env bash
# ForgeAS EC-leakage ablation (reviewer):
# Retrain ForgeAS WITHOUT the 3,392 pretraining proteins that share an EC
# class with the MechSplit test set, re-extract features, retrain the
# downstream ar_scalar_forgeas model on MechSplit (seed 42), and compare
# acc_L1 against the published run (0.4838).
set -euo pipefail
cd "$(dirname "$0")/.."
DEV="${DEV:-cuda:0}"
OUT="reports/reviewer_experiments/leakage_ablation"
mkdir -p "$OUT"
if [[ -f enzymeforge/checkpoints/forgeas_noleak/forgeas_pretrained.pt \
   && -f enzymeforge/checkpoints/forgeas_noleak/calibrator.pkl ]]; then
    echo "=== [$(date)] Stage 1/4: SKIP (no-leak ForgeAS checkpoint already exists) ==="
else
    echo "=== [$(date)] Stage 1/4: ForgeAS pretrain (no-leak, 33,394 proteins) on $DEV ==="
    python -u -m new_enzyme_function_prediction.features.forgeas.pretrain \
        --filtered-fasta data/generated/forgeas_training/train_filtered_noleak.fasta \
        --esm-cache-dir data/generated/esm2_650m_pt \
        --output-dir enzymeforge/checkpoints/forgeas_noleak \
        --epochs 10 --virtual-batch-size 8 --lr 1e-4 --seed 42 --device "$DEV"
fi

NFEAT=$(find data/generated/forgeas_features_noleak -name '*.pt' 2>/dev/null | wc -l)
if [[ "$NFEAT" -ge 32232 ]]; then
    echo "=== [$(date)] Stage 2/4: SKIP ($NFEAT no-leak features already extracted) ==="
else
    echo "=== [$(date)] Stage 2/4: extract ForgeAS features for MechSplit universe (32,232) ==="
    python -u -m new_enzyme_function_prediction.features.forgeas.extract \
        --checkpoint enzymeforge/checkpoints/forgeas_noleak/forgeas_pretrained.pt \
        --calibrator enzymeforge/checkpoints/forgeas_noleak/calibrator.pkl \
        --uniprot-ids-file data/generated/forgeas_training/mechsplit_extract_ids.txt \
        --esm-cache-dir data/generated/esm2_650m_pt \
        --output-dir data/generated/forgeas_features_noleak \
        --device "$DEV"
fi

echo "=== [$(date)] Stage 3/4: downstream ar_scalar_forgeas_noleak on MechSplit (seed 42) ==="
python -u -m enzymeforge_v2.ablation.run_sweep --row ar_scalar_forgeas_noleak \
    --output-dir "$OUT" \
    --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train_mechsplit.txt \
    --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
    --epochs 50 --batch-size 16 --lr 1e-4 --num-workers 0 \
    --device "$DEV" --seed 42

echo "=== [$(date)] Stage 4/4: compare acc_L1 vs published run ==="
python - <<'PY'
import json, glob
m=glob.glob("reports/reviewer_experiments/leakage_ablation/ar_scalar_forgeas_noleak/metrics.json")
if not m:
    print("metrics.json not found"); raise SystemExit(1)
d=json.load(open(m[0]))["eval"]["mechsplit"]
orig=0.4838  # published seed-42 ar_scalar_forgeas acc_L1
new=d["acc_L1"]
print(f"PUBLISHED (seed42) acc_L1 = {orig:.4f}")
print(f"NO-LEAK            acc_L1 = {new:.4f}")
print(f"DELTA (no-leak - published) = {(new-orig)*100:+.2f} pp")
print(f"f1_L1 no-leak = {d['f1_L1']:.4f}")
json.dump({"published_acc_L1":orig,"noleak_acc_L1":new,"delta_pp":(new-orig)*100,
           "noleak_f1_L1":d["f1_L1"],"excluded_proteins":3392},
          open("reports/reviewer_experiments/leakage_ablation/summary.json","w"), indent=2)
print("wrote summary.json")
PY
echo "=== [$(date)] DONE ==="
