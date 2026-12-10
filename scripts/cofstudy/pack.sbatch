#!/usr/bin/env bash
#SBATCH --job-name=ef_pack
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=reports/cofactor_study/logs/%x_%j.log
#
# CPU only. Packs the ESM-2 embeddings and the 2-column ForgeAS features of the
# MechSplit train + test proteins into data/packed/, then verifies every tensor
# bitwise against its source file. A store that fails verification is renamed
# *.FAILED so the run script will not pick it up.
# Partition: any CPU partition with a 12 h limit (adjust if 'short' is not one).
set -uo pipefail
PY=$HOME/.conda/envs/enzymeml_venv_3.10/bin/python
cd "$SLURM_SUBMIT_DIR"
mkdir -p data/packed reports/cofactor_study/logs
IDS="--ids enzymeforge_v2/ablation/ids/train_mechsplit.txt --ids enzymeforge_v2/ablation/ids/mechsplit.txt"
echo "[$(date '+%F %T')] node=$(hostname) sha=$(git rev-parse --short HEAD)"
pack_and_verify () {  # src prefix [extra]
  local src=$1 prefix=$2; shift 2
  "$PY" -u scripts/pack_feature_store.py pack --src-dir "$src" $IDS --out "$prefix" "$@" || return 1
  if "$PY" -u scripts/pack_feature_store.py verify --out "$prefix"; then
    echo "[$(date '+%F %T')] VERIFIED $prefix"
  else
    mv "$prefix.index.json" "$prefix.index.json.FAILED"; echo "VERIFY FAILED $prefix"; return 1
  fi
}
pack_and_verify data/generated/forgeas_features data/packed/forgeas_scalar2_mechsplit --max-cols 2
pack_and_verify data/generated/esm2_650m_pt     data/packed/esm2_650m_mechsplit
du -sh data/packed/*
