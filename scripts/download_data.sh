#!/usr/bin/env bash
# Fetch the EnzymeForge Tier-1 data deposition and unpack it in place.
#
# The deposition is four zstd archives (~17 GB) whose internal paths are relative
# to the repository root, so they extract from here with no -C gymnastics.
#
#   bash scripts/download_data.sh                 # everything (~17 GB)
#   bash scripts/download_data.sh --minimal       # no eval features (~4.4 GB)
#   bash scripts/download_data.sh --no-graphec    # skip the GraphEC baseline data
#   bash scripts/download_data.sh --keep-archives # don't delete the tarballs after
#
# Split id lists (enzymeforge_v2/ablation/ids/*.txt) and every reports/*.json are
# tracked in git — nothing here downloads them.
#
# Training from scratch additionally needs the train-split embedding caches
# (~138 GiB), which are NOT in this record. See $HF_REPO below.
set -euo pipefail

# ─── Configuration ────────────────────────────────────────────────────────────
# Zenodo record of the data deposit (https://doi.org/10.5281/zenodo.22809900).
# Override with ENZYMEFORGE_ZENODO_RECORD to use a newer version of the record.
ZENODO_RECORD="${ENZYMEFORGE_ZENODO_RECORD:-22809900}"
DATA_RELEASE_URL="${ENZYMEFORGE_DATA_URL:-https://zenodo.org/records/${ZENODO_RECORD}/files}"
DATA_DOI="${ENZYMEFORGE_DATA_DOI:-10.5281/zenodo.${ZENODO_RECORD}}"
HF_REPO="${ENZYMEFORGE_HF_REPO:-}"     # optional: Tier-2 training caches
STAGE="${TMPDIR:-/tmp}/enzymeforge_download"

MINIMAL=0; NO_GRAPHEC=0; KEEP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --minimal)       MINIMAL=1; shift ;;
    --no-graphec)    NO_GRAPHEC=1; shift ;;
    --keep-archives) KEEP=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# ─── Preflight ────────────────────────────────────────────────────────────────
command -v zstd >/dev/null || { echo "ERROR: zstd not found (conda install zstd)"; exit 1; }
if command -v curl >/dev/null; then FETCH="curl -fL --retry 3 -o"
elif command -v wget >/dev/null; then FETCH="wget -q --tries=3 -O"
else echo "ERROR: need curl or wget"; exit 1; fi

if [[ "$ZENODO_RECORD" == "XXXXXXX" ]]; then
  cat >&2 <<'EOT'
ERROR: the Zenodo record id is not set.
  Set it once the deposit is published:
    export ENZYMEFORGE_ZENODO_RECORD=<record id>
  or point at any mirror that serves the same filenames:
    export ENZYMEFORGE_DATA_URL=https://host/path
EOT
  exit 1
fi

# what to fetch, and one representative path proving it is already unpacked
ARCHIVES=( "enzymeforge_processed.tar.zst|data/enzymeforge/processed/all_cofactors.pkl"
           "enzymeforge_checkpoints.tar.zst|enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt" )
# Sentinels must be FILES unique to their archive, never directories: an earlier
# partial run (or a GraphEC clone) can leave the directories present but empty,
# which would silently skip a 12 GB fetch.
[ "$MINIMAL"    -eq 0 ] && ARCHIVES+=( "enzymeforge_eval_features.tar.zst|data/generated/esm2_650m_pt/A0A011QK89.pt" )
[ "$NO_GRAPHEC" -eq 0 ] && ARCHIVES+=( "enzymeforge_graphec_aux.tar.zst|baselines/GraphEC/Data/Structures/A0KVS0.tensor" )

mkdir -p "$STAGE"
need_gib=18; [ "$MINIMAL" -eq 1 ] && need_gib=5
avail_gib=$(df -BG "$STAGE" | awk 'NR==2{gsub("G","",$4); print $4}')
if [ "${avail_gib:-0}" -lt "$need_gib" ]; then
  echo "ERROR: $STAGE has ${avail_gib}G free, need ~${need_gib}G for staging." >&2
  echo "  Set TMPDIR to a larger volume and re-run." >&2
  exit 1
fi
echo "repo:    $REPO_ROOT"
echo "source:  $DATA_RELEASE_URL"
echo "staging: $STAGE (${avail_gib}G free)"

# ─── Checksums ────────────────────────────────────────────────────────────────
echo ""
echo "--- Fetching SHA256SUMS ---"
$FETCH "$STAGE/SHA256SUMS" "$DATA_RELEASE_URL/SHA256SUMS?download=1" \
  || { echo "ERROR: could not fetch SHA256SUMS -- is the record id correct?" >&2; exit 1; }
grep -c . "$STAGE/SHA256SUMS" >/dev/null || { echo "ERROR: SHA256SUMS is empty" >&2; exit 1; }

# ─── Fetch, verify, unpack ────────────────────────────────────────────────────
for entry in "${ARCHIVES[@]}"; do
  name="${entry%%|*}"; sentinel="${entry#*|}"
  echo ""
  echo "--- $name ---"
  if [ -f "$sentinel" ]; then
    echo "  [SKIP] already unpacked ($sentinel exists)"
    continue
  fi
  want=$(awk -v n="$name" '$2 == n || $2 == "*"n {print $1}' "$STAGE/SHA256SUMS")
  [ -n "$want" ] || { echo "ERROR: $name is not listed in SHA256SUMS" >&2; exit 1; }

  if [ ! -f "$STAGE/$name" ]; then
    echo "  [DOWN] $name"
    $FETCH "$STAGE/$name" "$DATA_RELEASE_URL/$name?download=1"
  else
    echo "  [HAVE] $name already staged"
  fi

  echo "  [HASH] verifying"
  got=$(sha256sum "$STAGE/$name" | cut -d' ' -f1)
  if [ "$got" != "$want" ]; then
    echo "ERROR: checksum mismatch for $name" >&2
    echo "  expected $want" >&2
    echo "  got      $got" >&2
    echo "  The download is truncated or corrupt. Delete $STAGE/$name and re-run." >&2
    exit 1
  fi

  # internal paths are repo-root-relative -- extract from the repo root as-is
  echo "  [UNTAR] into $REPO_ROOT"
  zstd -dc "$STAGE/$name" | tar -x -C "$REPO_ROOT"
  [ "$KEEP" -eq 1 ] || rm -f "$STAGE/$name"
done

# ─── GraphEC source (external baseline) ───────────────────────────────────────
if [ "$NO_GRAPHEC" -eq 0 ] && [ ! -d "baselines/GraphEC/.git" ]; then
  echo ""
  echo "--- GraphEC source ---"
  if [ -d baselines/GraphEC ]; then
    echo "  baselines/GraphEC exists but is not a git clone; leaving it alone."
  else
    git clone --depth 1 https://github.com/biomed-AI/GraphEC.git baselines/GraphEC \
      || echo "  WARNING: clone failed. Get it from https://github.com/biomed-AI/GraphEC"
  fi
fi

# ─── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo "=== Done. Data DOI: $DATA_DOI"
echo "Reproduce the published tables:"
echo "  python scripts/verify_paper_tables.py"
echo "  bash scripts/reproduce_tables.sh"
if [ "$MINIMAL" -eq 1 ]; then
  echo ""
  echo "NOTE: --minimal skipped the evaluation features, so checkpoint evaluation"
  echo "      will not run. Re-run without --minimal to fetch them."
fi
cat <<EOT

Training from scratch is NOT possible from this record alone: it needs per-residue
embeddings for the ~74,000 training proteins (~138 GiB), which are a deterministic
forward pass of the public ESM-2 650M checkpoint over sequences distributed with
this repository. Regenerate them, or fetch the mirrored caches:
  ${HF_REPO:+  huggingface-cli download --repo-type dataset $HF_REPO}${HF_REPO:-  (set ENZYMEFORGE_HF_REPO to the dataset repo)}

The ForgeAS feature cache IS archived here rather than regenerated, because its
20-pass Monte-Carlo-dropout extraction was not seeded and is not reproducible.
Column 0 of each [L, 130] tensor is a raw MC-dropout mean sigmoid score, not a
calibrated probability (calibrator_fitted: false in the extraction manifest).
EOT
