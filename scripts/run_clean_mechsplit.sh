#!/usr/bin/env bash
# Run full CLEAN-on-MechSplit pipeline: embeddings → train → evaluate
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${1:-cuda:1}"
echo "[clean-mechsplit] $(date +%H:%M:%S) Starting full pipeline on $DEVICE"

# Step 1: Compute ESM-1b embeddings (skips already cached)
echo "[clean-mechsplit] $(date +%H:%M:%S) Step 1: Computing ESM-1b embeddings..."
python scripts/compute_clean_esm.py --device "$DEVICE" --splits train_mechsplit mechsplit --batch-size 16

# Step 2-4: Train CLEAN and evaluate
echo "[clean-mechsplit] $(date +%H:%M:%S) Step 2-4: Training CLEAN and evaluating..."
python scripts/train_clean_mechsplit.py --device "$DEVICE" --epochs 2000

echo "[clean-mechsplit] $(date +%H:%M:%S) Done! Results in reports/clean_baseline/"
