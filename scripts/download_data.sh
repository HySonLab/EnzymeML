#!/usr/bin/env bash
# scripts/download_data.sh — Download all data artifacts needed to reproduce
# the EnzymeForge paper results.
#
# This script downloads:
#   1. Processed data (clean_records.pkl, mechsplit.pkl, ec_mapping.pkl, etc.)
#   2. ForgeAS pretrained checkpoint and extracted features
#   3. Precomputed structure/embedding files
#   4. GraphEC pretrained models and features
#   5. EnzymeForge sweep checkpoints (for evaluation-only reproduction)
#
# Usage:
#   bash scripts/download_data.sh                  # download everything
#   bash scripts/download_data.sh --checkpoints    # include EF checkpoints (~2GB)
#   bash scripts/download_data.sh --minimal        # data only, no checkpoints
#
# Prerequisites:
#   - wget or curl
#   - ~15GB free disk space (full), ~5GB (minimal)
#
# Data release URL (update after uploading to Zenodo/HuggingFace):
#   TODO: Replace with actual release URL before submission

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# ─── Configuration ────────────────────────────────────────────────────────────
# TODO: Replace these URLs with actual data release URLs
DATA_RELEASE_URL="${ENZYMEFORGE_DATA_URL:-https://zenodo.org/records/XXXXXXX/files}"
HF_REPO="${ENZYMEFORGE_HF_REPO:-hanlehngoc080601/EnzymeForge}"

DOWNLOAD_CHECKPOINTS=0
MINIMAL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoints) DOWNLOAD_CHECKPOINTS=1; shift ;;
        --minimal)     MINIMAL=1; shift ;;
        -h|--help)
            echo "Usage: bash scripts/download_data.sh [--checkpoints] [--minimal]"
            echo "  --checkpoints  Include EF sweep checkpoints (~2GB)"
            echo "  --minimal      Data only, no ForgeAS features (~2GB)"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ─── Helper functions ─────────────────────────────────────────────────────────
download() {
    local url="$1" dest="$2"
    if [ -f "$dest" ]; then
        echo "  [SKIP] $dest already exists"
        return 0
    fi
    mkdir -p "$(dirname "$dest")"
    echo "  [DOWN] $url → $dest"
    if command -v wget &>/dev/null; then
        wget -q --show-progress -O "$dest" "$url"
    elif command -v curl &>/dev/null; then
        curl -L --progress-bar -o "$dest" "$url"
    else
        echo "ERROR: neither wget nor curl found" >&2
        exit 1
    fi
}

echo "============================================================"
echo "EnzymeForge Data Download"
echo "============================================================"
echo "Project root: $PROJECT_ROOT"
echo ""

# ─── Step 1: Processed data pickles ──────────────────────────────────────────
echo "--- Step 1: Processed data artifacts ---"
mkdir -p data/enzymeforge/processed

for pkl in clean_records.pkl mechsplit.pkl ec_mapping.pkl \
           all_structures.pkl all_cofactors.pkl ec_labels.pkl \
           enzymeforge_metadata.pkl; do
    download "$DATA_RELEASE_URL/processed/$pkl" \
             "data/enzymeforge/processed/$pkl"
done

# ─── Step 2: ForgeAS checkpoint and training manifest ────────────────────────
echo ""
echo "--- Step 2: ForgeAS pretrained model ---"
mkdir -p data/generated/forgeas_training

download "$DATA_RELEASE_URL/forgeas/best.pt" \
         "data/generated/forgeas_training/best.pt"
download "$DATA_RELEASE_URL/forgeas/manifest.json" \
         "data/generated/forgeas_training/manifest.json"
download "$DATA_RELEASE_URL/forgeas/calibrator.pkl" \
         "data/generated/forgeas_training/calibrator.pkl"

# ─── Step 3: ForgeAS extracted features (~11GB) ──────────────────────────────
if [ "$MINIMAL" -eq 0 ]; then
    echo ""
    echo "--- Step 3: ForgeAS features (~11GB) ---"
    echo "  This may take a while..."
    mkdir -p data/generated/forgeas_features

    download "$DATA_RELEASE_URL/forgeas_features.tar.gz" \
             "/tmp/forgeas_features.tar.gz"

    if [ -f "/tmp/forgeas_features.tar.gz" ]; then
        echo "  Extracting..."
        tar -xzf "/tmp/forgeas_features.tar.gz" -C data/generated/forgeas_features/
        rm /tmp/forgeas_features.tar.gz
        echo "  $(ls data/generated/forgeas_features/ | wc -l) feature files extracted"
    fi
else
    echo ""
    echo "--- Step 3: ForgeAS features SKIPPED (--minimal) ---"
    echo "  Run ForgeAS extraction to generate:"
    echo "  python -m new_enzyme_function_prediction.features.forgeas.extract \\"
    echo "    --checkpoint data/generated/forgeas_training/best.pt \\"
    echo "    --output-dir data/generated/forgeas_features/"
fi

# ─── Step 4: Precomputed embeddings ──────────────────────────────────────────
echo ""
echo "--- Step 4: ProtTrans embeddings ---"
mkdir -p data/enzymeforge/processed/embeddings_pt

download "$DATA_RELEASE_URL/embeddings_pt.tar.gz" \
         "/tmp/embeddings_pt.tar.gz"

if [ -f "/tmp/embeddings_pt.tar.gz" ]; then
    echo "  Extracting..."
    tar -xzf "/tmp/embeddings_pt.tar.gz" -C data/enzymeforge/processed/embeddings_pt/
    rm /tmp/embeddings_pt.tar.gz
fi

# ─── Step 5: MechSplit split files ───────────────────────────────────────────
echo ""
echo "--- Step 5: MechSplit split IDs ---"
mkdir -p enzymeforge_v2/ablation/ids

download "$DATA_RELEASE_URL/splits/mechsplit.txt" \
         "enzymeforge_v2/ablation/ids/mechsplit.txt"
download "$DATA_RELEASE_URL/splits/mechsplit_train.txt" \
         "enzymeforge_v2/ablation/ids/mechsplit_train.txt"
download "$DATA_RELEASE_URL/splits/mechsplit_val.txt" \
         "enzymeforge_v2/ablation/ids/mechsplit_val.txt"

# ─── Step 6: GraphEC models and features ─────────────────────────────────────
echo ""
echo "--- Step 6: GraphEC (external baseline) ---"

if [ ! -d "baselines/GraphEC" ]; then
    echo "  Cloning GraphEC..."
    git clone https://github.com/biomed-AI/GraphEC.git baselines/GraphEC 2>/dev/null || \
        echo "  WARNING: GraphEC clone failed. Download manually from the paper's repo."
fi

# Download our generated GraphEC features for the full 541 test set
mkdir -p baselines/GraphEC/Data/{ProtTrans,Structures,DSSP}
for sub in ProtTrans Structures DSSP; do
    download "$DATA_RELEASE_URL/graphec_features/${sub}.tar.gz" \
             "/tmp/graphec_${sub}.tar.gz"
    if [ -f "/tmp/graphec_${sub}.tar.gz" ]; then
        tar -xzf "/tmp/graphec_${sub}.tar.gz" -C "baselines/GraphEC/Data/${sub}/"
        rm "/tmp/graphec_${sub}.tar.gz"
    fi
done

# ─── Step 7: EnzymeForge checkpoints (optional) ─────────────────────────────
if [ "$DOWNLOAD_CHECKPOINTS" -eq 1 ]; then
    echo ""
    echo "--- Step 7: EnzymeForge sweep checkpoints (~2GB) ---"

    for split in standard mechsplit; do
        for row in baseline_no_forgeas gated_forgeas gated_ar_baseline \
                   gated_ar_forgeas ar_baseline ar_scalar_forgeas; do
            dest="reports/ablation_sweep_${split}/${row}/checkpoint.pt"
            download "$DATA_RELEASE_URL/checkpoints/${split}/${row}.pt" "$dest"
        done
    done
else
    echo ""
    echo "--- Step 7: Checkpoints SKIPPED (use --checkpoints to include) ---"
    echo "  Without checkpoints, you must retrain to reproduce results:"
    echo "  bash scripts/run_v2_sweep.sh start"
fi

# ─── Verification ────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "Verification"
echo "============================================================"

PASS=0
FAIL=0
for f in data/enzymeforge/processed/clean_records.pkl \
         data/enzymeforge/processed/mechsplit.pkl \
         data/enzymeforge/processed/ec_mapping.pkl; do
    if [ -f "$f" ]; then
        PASS=$((PASS + 1))
    else
        echo "  MISSING: $f"
        FAIL=$((FAIL + 1))
    fi
done

echo "  $PASS files verified, $FAIL missing"
echo ""
echo "Next steps:"
echo "  1. Install:  uv pip install -e '.[dev]'"
echo "  2. Verify:   pytest -q -m 'not gpu and not slow'"
echo "  3. Evaluate: bash scripts/reproduce_tables.sh"
echo "  4. Train:    bash scripts/run_v2_sweep.sh start"
echo ""
echo "Done."
