#!/usr/bin/env bash
# ForgeAS leakage / data-quantity ablation (reviewer), parameterized by env:
#   VARIANT   label for logs                       (default: noleak)
#   FASTA     leakage/control-filtered training FASTA basename
#   CKPT      ForgeAS checkpoint dir basename
#   FEAT      ForgeAS feature-cache dir basename
#   ROW       downstream ablation row name
#   OUTSUB    reports/reviewer_experiments/<OUTSUB>
# Retrains ForgeAS on the filtered set, re-extracts features, retrains the
# downstream model on MechSplit (seed 42), and reports acc_L1 vs published 0.4838.
# All stages are resumable (skip when their outputs already exist).
set -euo pipefail
cd "$(dirname "$0")/.."
DEV="${DEV:-cuda:0}"
VARIANT="${VARIANT:-noleak}"
FASTA="${FASTA:-train_filtered_noleak.fasta}"
CKPT="${CKPT:-forgeas_noleak}"
FEAT="${FEAT:-forgeas_features_noleak}"
ROW="${ROW:-ar_scalar_forgeas_noleak}"
OUTSUB="${OUTSUB:-leakage_ablation}"
OUT="reports/reviewer_experiments/${OUTSUB}"
mkdir -p "$OUT"

if [[ -f "enzymeforge/checkpoints/${CKPT}/forgeas_pretrained.pt" \
   && -f "enzymeforge/checkpoints/${CKPT}/calibrator.pkl" ]]; then
    echo "=== [$(date)] Stage 1/4 [$VARIANT]: SKIP (ForgeAS checkpoint exists) ==="
else
    echo "=== [$(date)] Stage 1/4 [$VARIANT]: ForgeAS pretrain on $DEV ==="
    python -u -m new_enzyme_function_prediction.features.forgeas.pretrain \
        --filtered-fasta "data/generated/forgeas_training/${FASTA}" \
        --esm-cache-dir data/generated/esm2_650m_pt \
        --output-dir "enzymeforge/checkpoints/${CKPT}" \
        --epochs 10 --virtual-batch-size 8 --lr 1e-4 --seed 42 --device "$DEV"
fi

mkdir -p "data/generated/${FEAT}"   # find fails under pipefail if dir is absent
NFEAT=$(find "data/generated/${FEAT}" -name '*.pt' | wc -l)
if [[ "$NFEAT" -ge 32232 ]]; then
    echo "=== [$(date)] Stage 2/4 [$VARIANT]: SKIP ($NFEAT features extracted) ==="
else
    echo "=== [$(date)] Stage 2/4 [$VARIANT]: extract features (32,232) ==="
    python -u -m new_enzyme_function_prediction.features.forgeas.extract \
        --checkpoint "enzymeforge/checkpoints/${CKPT}/forgeas_pretrained.pt" \
        --calibrator "enzymeforge/checkpoints/${CKPT}/calibrator.pkl" \
        --uniprot-ids-file data/generated/forgeas_training/mechsplit_extract_ids.txt \
        --esm-cache-dir data/generated/esm2_650m_pt \
        --output-dir "data/generated/${FEAT}" \
        --device "$DEV"
fi

echo "=== [$(date)] Stage 3/4 [$VARIANT]: downstream $ROW on MechSplit (seed 42) ==="
python -u -m enzymeforge_v2.ablation.run_sweep --row "$ROW" \
    --output-dir "$OUT" \
    --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train_mechsplit.txt \
    --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \
    --epochs 50 --batch-size 16 --lr 1e-4 --num-workers 0 \
    --device "$DEV" --seed 42

echo "=== [$(date)] Stage 4/4 [$VARIANT]: compare acc_L1 vs published run ==="
OUT="$OUT" ROW="$ROW" VARIANT="$VARIANT" python - <<'PY'
import json, os, glob
out, row, variant = os.environ["OUT"], os.environ["ROW"], os.environ["VARIANT"]
m = glob.glob(f"{out}/{row}/metrics.json")
if not m:
    print("metrics.json not found"); raise SystemExit(1)
d = json.load(open(m[0]))["eval"]["mechsplit"]
orig = 0.4838  # published seed-42 ar_scalar_forgeas acc_L1
new = d["acc_L1"]
print(f"PUBLISHED (seed42) acc_L1 = {orig:.4f}")
print(f"{variant.upper():<18} acc_L1 = {new:.4f}")
print(f"DELTA ({variant} - published) = {(new-orig)*100:+.2f} pp")
print(f"f1_L1 {variant} = {d['f1_L1']:.4f}")
json.dump({"variant": variant, "published_acc_L1": orig, f"{variant}_acc_L1": new,
           "delta_pp": (new-orig)*100, f"{variant}_f1_L1": d["f1_L1"],
           "excluded_proteins": 3392},
          open(f"{out}/summary.json", "w"), indent=2)
print("wrote summary.json")
PY
echo "=== [$(date)] DONE [$VARIANT] ==="
