#!/usr/bin/env bash
# Submit one stage of the cofactor study. Skips runs that are finished or
# already queued/running (matched by job name). Run from the repo root.
#   bash scripts/cofstudy/submit.sh primary      # on + zero, seeds 42-51
#   bash scripts/cofstudy/submit.sh secondary    # shuffle + off, seeds 42-51
#   bash scripts/cofstudy/submit.sh noleak       # row 42, seeds 42-51 (after the rebuild passes)
#   SEEDS="42 43" bash scripts/cofstudy/submit.sh primary   # subset
set -euo pipefail
STAGE=${1:?stage: primary|secondary|noleak}
SEEDS=${SEEDS:-"42 43 44 45 46 47 48 49 50 51"}
case $STAGE in
  primary)   ARMS="on:ar_scalar_forgeas zero:ar_scalar_forgeas_cofzero" ;;
  secondary) ARMS="shuffle:ar_scalar_forgeas_cofshuffle off:ar_scalar_forgeas_nocofactor" ;;
  noleak)    ARMS="noleak:ar_scalar_forgeas_cofnoleak"
             [ -f data/enzymeforge/processed/all_cofactors_noleak_mechsplit.pkl ] || { echo "noleak pickle missing"; exit 1; } ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
QUEUED=$(squeue -u "$USER" -h -o %j)
for S in $SEEDS; do          # seeds outer, arms inner: pairs complete together
  for A in $ARMS; do
    TAG=${A%%:*}; ROW=${A#*:}; NAME=cof_${TAG}_s${S}
    if [ -f "reports/cofactor_study/runs/${ROW}_seed${S}/${ROW}/metrics.json" ]; then echo "done    $NAME"; continue; fi
    if grep -qx "$NAME" <<<"$QUEUED"; then echo "queued  $NAME"; continue; fi
    sbatch --job-name="$NAME" --export=ALL,ROW="$ROW",SEED="$S" scripts/cofstudy/run.sbatch
  done
done
