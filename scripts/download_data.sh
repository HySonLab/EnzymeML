#!/usr/bin/env bash
# scripts/download_data.sh — Download all data artifacts needed to reproduce
# the EnzymeForge paper results.
#
# This script downloads:
#   1. Processed data (clean_records.pkl, mechsplit.pkl, ec_mapping.pkl, etc.)
#   2. ForgeAS pretrained checkpoint and extracted features
#   3. The ESM-2 650M per-residue embedding cache (esm2_650m_pt)
#   4. GraphEC structures + normalisation bounds (ProtTrans/DSSP are derived locally)
#   5. EnzymeForge sweep checkpoints (for evaluation-only reproduction)
#
# Usage:
#   bash scripts/download_data.sh                  # download everything
#   bash scripts/download_data.sh --checkpoints    # include EF checkpoints (~2GB)
#   bash scripts/download_data.sh --minimal        # data only, no checkpoints
#
# Prerequisites:
#   - wget or curl
#   - Free disk space, measured from the artifacts themselves (uncompressed):
#       --minimal        ~143.6 GiB   (no ForgeAS features, no checkpoints)
#       default          ~157.5 GiB
#       --checkpoints    ~159.8 GiB
#     The old header claimed ~15 GiB / ~5 GiB; both were off by an order of
#     magnitude. See audit4_20260915/release_sizing.md for the per-item table.
#   - Roughly another 140 GiB of scratch for tarball staging, or set TMPDIR to a
#     volume that has it: the large archives are written whole before extraction.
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
# Hugging Face mirror. Optional, and not referenced anywhere else in this
# script today -- but it has NO default on purpose. The previous default was a
# personal namespace derived from a maintainer's email address, so any future
# code path that used it would have pushed to, or pulled from, an account that
# is not the project's. Set it explicitly to use a mirror:
#     export ENZYMEFORGE_HF_REPO=<org-or-user>/EnzymeForge
HF_REPO="${ENZYMEFORGE_HF_REPO:-}"

# Call this before any use of $HF_REPO. It fails loudly rather than letting the
# script fall back to a guessed namespace. It is deliberately not called at
# startup: nothing uses HF_REPO yet, and aborting every run over an unused
# optional variable would be worse than the bug it guards against.
require_hf_repo() {
    if [ -z "$HF_REPO" ]; then
        echo "ERROR: ENZYMEFORGE_HF_REPO is not set, and there is no default." >&2
        echo "  This script will not guess a Hugging Face namespace." >&2
        echo "  Set it explicitly, for example:" >&2
        echo "      export ENZYMEFORGE_HF_REPO=<org-or-user>/EnzymeForge" >&2
        exit 1
    fi
}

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

# The released weights are forgeas_pretrained.pt. There is no "best.pt": that
# name was never produced by the pretraining script.
mkdir -p enzymeforge/checkpoints/forgeas
download "$DATA_RELEASE_URL/forgeas/forgeas_pretrained.pt" \
         "enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt"
download "$DATA_RELEASE_URL/forgeas/manifest.json" \
         "data/generated/forgeas_training/manifest.json"

# NO CALIBRATOR IS DISTRIBUTED, deliberately. The shipped feature cache is
# uncalibrated -- data/generated/forgeas_features/extraction_manifest.json
# records "calibrator": null and "calibrator_fitted": false, so column 0 of each
# [L, 130] tensor is the raw MC-dropout mean catalytic probability. The only
# fitted calibrators belong to the forgeas_noleak / forgeas_randctrl leakage
# controls, which are not part of this release. Downloading a calibrator.pkl
# here would imply the published features were calibrated; they were not.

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
    echo "    --checkpoint enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt \\"
    echo "    --output-dir data/generated/forgeas_features/"
fi

# ─── Step 4: Precomputed embeddings ──────────────────────────────────────────
echo ""
echo "--- Step 4: ESM-2 650M embedding cache (~137 GiB) ---"
# This step used to fetch data/enzymeforge/processed/embeddings_pt, which is the
# LEGACY ESM-C cache: [len(seq)+2, 1152] tensors, read only by the v1 YAML
# configs under enzymeforge/configs/ and by enzymeforge/data/mechsplit_expand.py.
# Every published result reads data/generated/esm2_650m_pt instead --
# [len(seq), 1280] ESM-2 650M tensors -- per run_sweep.py:720 and train.py:1216,
# and every released checkpoint has input_dim = 1280. Following the old step gave
# you 124 GiB of embeddings no reported number uses, and every row then failed to
# load. The ESM-C cache is not part of this release; see reports/RELEASE_NOTES.md.
mkdir -p data/generated/esm2_650m_pt

download "$DATA_RELEASE_URL/esm2_650m_pt.tar.gz" \
         "${TMPDIR:-/tmp}/esm2_650m_pt.tar.gz"

if [ -f "${TMPDIR:-/tmp}/esm2_650m_pt.tar.gz" ]; then
    echo "  Extracting..."
    tar -xzf "${TMPDIR:-/tmp}/esm2_650m_pt.tar.gz" -C data/generated/esm2_650m_pt/
    rm "${TMPDIR:-/tmp}/esm2_650m_pt.tar.gz"
fi

# ─── Step 5: MechSplit split files — REMOVED, nothing to download ────────────
# All nine ID lists in enzymeforge_v2/ablation/ids/ are tracked in git, so a
# clone already has them and this step could only do harm. It also had the names
# wrong: it wrote mechsplit_train.txt, but the real file is train_mechsplit.txt,
# and mechsplit_val.txt has never existed -- the 90/10 validation split is made
# in memory at run time (enzymeforge_v2/ablation/run_sweep.py:418-432). Running
# it dropped two wrongly-named files next to the correct ones.

# ─── Step 6: GraphEC models and features ─────────────────────────────────────
echo ""
echo "--- Step 6: GraphEC (external baseline) ---"

if [ ! -d "baselines/GraphEC" ]; then
    echo "  Cloning GraphEC..."
    git clone https://github.com/biomed-AI/GraphEC.git baselines/GraphEC 2>/dev/null || \
        echo "  WARNING: GraphEC clone failed. Download manually from the paper's repo."
fi

# Only Structures ships. ProtTrans (50.9 GiB) and DSSP (0.5 GiB) are derived
# locally by baselines/generate_graphec_features.py, which is deterministic:
# ProtTrans is a frozen ProtT5 forward pass and DSSP uses pydssp (pure Python,
# no external binary). Structures is NOT cheap to derive -- only 1,045 of its
# 35,152 entries have a source PDB under data/generated/esmfold_pdbs, and the
# rest would need ESMFold inference -- so at 813 MiB it ships.
mkdir -p baselines/GraphEC/Data/{ProtTrans,Structures,DSSP}

download "$DATA_RELEASE_URL/graphec_features/Structures.tar.gz" \
         "${TMPDIR:-/tmp}/graphec_Structures.tar.gz"
if [ -f "${TMPDIR:-/tmp}/graphec_Structures.tar.gz" ]; then
    tar -xzf "${TMPDIR:-/tmp}/graphec_Structures.tar.gz" \
        -C "baselines/GraphEC/Data/Structures/"
    rm "${TMPDIR:-/tmp}/graphec_Structures.tar.gz"
fi

# The ProtTrans min/max bounds are computed over the WHOLE protein set, so a
# partial local regeneration would rescale the features silently. They are tiny
# (4 KB each) and ship alongside Structures.
for f in Max_ProtTrans.npy Min_ProtTrans.npy; do
    download "$DATA_RELEASE_URL/graphec_features/$f" \
             "baselines/GraphEC/Data/ProtTrans/$f"
done

echo ""
echo "  ProtTrans and DSSP features are NOT downloaded. Derive them with:"
echo "    python baselines/generate_graphec_features.py"
echo "  ProtTrans needs the ~11 GB Rostlab/prot_t5_xl_uniref50 model from"
echo "  HuggingFace. The in-repo prot_t5_xl_uniref50/ copy is a 27 MB stub and"
echo "  cannot be used. DSSP derives from Structures via pydssp and is cheap."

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
