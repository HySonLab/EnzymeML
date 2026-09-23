#!/usr/bin/env bash
# pack_tier1.sh — build the Tier-1 Zenodo archives (~22.7 GiB / 24.4 GB).
# Validates every input path first and REFUSES to pack a partial set.
#
#   bash pack_tier1.sh --check          # validate paths + counts, pack nothing
#   bash pack_tier1.sh --pack           # build archives + SHA256SUMS
#
# Staging goes to $TMPDIR (never /tmp — these archives are tens of GB).
set -euo pipefail

REPO="${REPO:-$HOME/Documents/ai-researcher/EnzymeML}"
OUT="${OUT:-${TMPDIR:?TMPDIR must be set}/enzymeforge_deposition}"
ZSTD_LEVEL="${ZSTD_LEVEL:-3}"
# -T0 reads NODE cpu count and is blind to the job's cgroup, so it oversubscribes
# inside a small allocation. Prefer what Slurm actually granted.
ZSTD_THREADS="${ZSTD_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"

# --- inputs. Override any of these on the command line if validation reports MISSING.
PROCESSED="$REPO/data/enzymeforge/processed"
ESM_DIR="$REPO/data/generated/esm2_650m_pt"
FA_DIR="$REPO/data/generated/forgeas_features"
IDS="$REPO/enzymeforge_v2/ablation/ids"
# From data/generated/forgeas_features/extraction_manifest.json, which records
# "checkpoint": "enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt".
FORGEAS_CKPT="${FORGEAS_CKPT:-$REPO/enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt}"
# The two leakage-control checkpoints, so the paper's leakage ablation is
# reproducible too. ~20 MB each — negligible against a 21.6 GiB tier.
FORGEAS_CTRL=( "$REPO/enzymeforge/checkpoints/forgeas_noleak/forgeas_pretrained.pt"
               "$REPO/enzymeforge/checkpoints/forgeas_randctrl/forgeas_pretrained.pt" )
# Capital "Data" — confirmed by ls, not assumed.
GRAPHEC_STRUCT="${GRAPHEC_STRUCT:-$REPO/baselines/GraphEC/Data/Structures}"
GRAPHEC_DSSP="${GRAPHEC_DSSP:-$REPO/baselines/GraphEC/Data/DSSP}"

MODE="${1:---check}"
cd "$REPO"
mkdir -p "$OUT"
fail=0
note(){ printf '  %-9s %s\n' "$1" "$2"; }

echo "=== repo: $REPO"
echo "=== staging: $OUT   (free: $(df -h "$OUT" | awk 'NR==2{print $4}'))"
echo "=== zstd: level $ZSTD_LEVEL, $ZSTD_THREADS threads"

echo; echo "=== 1. test-protein id union"
[ -f "$IDS/standard.txt" ] && [ -f "$IDS/mechsplit.txt" ] || { note MISSING "$IDS/{standard,mechsplit}.txt"; exit 1; }
sort -u "$IDS/standard.txt" "$IDS/mechsplit.txt" | sed '/^$/d' > "$OUT/test_ids.txt"
n_std=$(sort -u "$IDS/standard.txt" | sed '/^$/d' | wc -l)
n_ms=$(sort -u "$IDS/mechsplit.txt" | sed '/^$/d' | wc -l)
n_un=$(wc -l < "$OUT/test_ids.txt")
printf '  standard=%s  mechsplit=%s  union=%s  (shared=%s)\n' "$n_std" "$n_ms" "$n_un" "$(( n_std + n_ms - n_un ))"
[ "$n_un" -eq 6799 ] || { note WARN "union is $n_un, expected 6799 — id lists changed, stop and investigate"; fail=1; }

echo; echo "=== 2. per-protein tensor file lists"
for pair in "ESM:$ESM_DIR" "FORGEAS:$FA_DIR"; do
  tag="${pair%%:*}"; dir="${pair#*:}"
  if [ ! -d "$dir" ]; then note MISSING "$dir"; fail=1; continue; fi
  list="$OUT/${tag}_files.txt"; : > "$list"; miss=0
  while read -r id; do
    f="$dir/$id.pt"
    if [ -f "$f" ]; then realpath --relative-to="$REPO" "$f" >> "$list"; else miss=$((miss+1)); fi
  done < "$OUT/test_ids.txt"
  bytes=$(du -cb $(tr '\n' ' ' < "$list") 2>/dev/null | tail -1 | cut -f1 || echo 0)
  printf '  %-8s present=%s missing=%s  %s GiB\n' "$tag" "$(wc -l < "$list")" "$miss" \
         "$(awk -v b="$bytes" 'BEGIN{printf "%.2f", b/1073741824}')"
  [ "$miss" -gt 0 ] && { note WARN "$tag: $miss of $n_un test proteins have no cached tensor"; fail=1; }
done

echo; echo "=== 3. fixed components"
# The packed set IS this list — never a second expression of the same intent.
: > "$OUT/processed_files.txt"
for f in "$PROCESSED"/*.pkl; do
  [ -f "$f" ] && realpath --relative-to="$REPO" "$f" >> "$OUT/processed_files.txt"
done
n_pkl=$(wc -l < "$OUT/processed_files.txt")
if [ "$n_pkl" -gt 0 ]; then
  pbytes=$(du -cb $(tr '\n' ' ' < "$OUT/processed_files.txt") 2>/dev/null | tail -1 | cut -f1)
  note OK "$n_pkl processed .pkl ($(awk -v b="$pbytes" 'BEGIN{printf "%.2f GiB", b/1073741824}')) — packed from this list"
else
  note MISSING "$PROCESSED/*.pkl"; fail=1
fi
nck=$(find reports/ablation_sweep_standard reports/ablation_sweep_mechsplit -name 'checkpoint.pt' 2>/dev/null | wc -l)
[ "$nck" -gt 0 ] && note OK "$nck sweep checkpoints" || { note MISSING "reports/ablation_sweep_*/*/checkpoint.pt"; fail=1; }
[ -f "$FORGEAS_CKPT" ] && note OK "ForgeAS checkpoint ($(du -sb "$FORGEAS_CKPT" | awk '{printf "%.0f MiB", $1/1048576}'))" \
  || { note MISSING "$FORGEAS_CKPT"; fail=1; }
for c in "${FORGEAS_CTRL[@]}"; do
  [ -f "$c" ] && note OK "control: ${c#$REPO/}" || note WARN "control missing (leakage ablation not reproducible): ${c#$REPO/}"
done
for f in Max_ProtTrans.npy Min_ProtTrans.npy; do
  p=$(find . -name "$f" -not -path './.git/*' 2>/dev/null | head -1)
  [ -n "$p" ] && note OK "$p" || { note MISSING "$f (normalization bounds — must ship)"; fail=1; }
done
for d in "$GRAPHEC_STRUCT" "$GRAPHEC_DSSP"; do
  if [ -d "$d" ]; then
    note OK "${d#$REPO/} ($(du -sb "$d" | awk '{printf "%.2f GiB apparent", $1/1073741824}'))"
  else note MISSING "$d  -> set GRAPHEC_STRUCT / GRAPHEC_DSSP"; fail=1; fi
done

if [ "$fail" -ne 0 ]; then
  echo; echo "VALIDATION FAILED — fix the items above before packing. Nothing was written."
  exit 1
fi
echo; echo "validation clean."
[ "$MODE" = "--check" ] && { echo "(--check: stopping before packing)"; exit 0; }

echo; echo "=== 4. packing"
tarz(){ # tarz <archive> <tar args...>
  local a="$OUT/$1"; shift
  echo "  -> $a"
  tar -c "$@" | zstd -q -T"$ZSTD_THREADS" -"$ZSTD_LEVEL" -o "$a" -f
}
tarz enzymeforge_processed.tar.zst   -C "$REPO" -T "$OUT/processed_files.txt"
tarz enzymeforge_checkpoints.tar.zst -C "$REPO" \
     $(find reports/ablation_sweep_standard reports/ablation_sweep_mechsplit -name 'checkpoint.pt' -printf '%p ') \
     "$(realpath --relative-to="$REPO" "$FORGEAS_CKPT")" \
     $(for c in "${FORGEAS_CTRL[@]}"; do [ -f "$c" ] && realpath --relative-to="$REPO" "$c"; done)
cat "$OUT/ESM_files.txt" "$OUT/FORGEAS_files.txt" > "$OUT/eval_files.txt"
for j in cache_provenance.json extraction_manifest.json stage2_ids.txt extractable_ids.txt; do
  [ -f "$FA_DIR/$j" ] && echo "data/generated/forgeas_features/$j" >> "$OUT/eval_files.txt"
done
find . -name 'M??_ProtTrans.npy' -not -path './.git/*' -printf '%P\n' >> "$OUT/eval_files.txt"
tarz enzymeforge_eval_features.tar.zst -C "$REPO" -T "$OUT/eval_files.txt"
if [ -d "$GRAPHEC_STRUCT" ]; then
  tarz enzymeforge_graphec_aux.tar.zst -C "$REPO" \
       "$(realpath --relative-to="$REPO" "$GRAPHEC_STRUCT")" \
       "$(realpath --relative-to="$REPO" "$GRAPHEC_DSSP")"
fi

CEILING_GIB="${CEILING_GIB:-30}"
over=0
for a in "$OUT"/*.tar.zst; do
  g=$(du -b "$a" | awk '{printf "%.2f", $1/1073741824}')
  if awk -v g="$g" -v c="$CEILING_GIB" 'BEGIN{exit !(g>c)}'; then
    echo "SANITY FAIL: $(basename "$a") is ${g} GiB (> ${CEILING_GIB} GiB) — do NOT upload"; over=1
  fi
done
[ "$over" -ne 0 ] && { echo "One or more archives exceed the sanity ceiling. Nothing was uploaded."; exit 1; }

echo; echo "=== 5. checksums"
cd "$OUT" && sha256sum *.tar.zst > SHA256SUMS && cat SHA256SUMS
echo; echo "=== archives"; ls -lh "$OUT"/*.tar.zst
echo "total: $(du -csh "$OUT"/*.tar.zst | tail -1 | cut -f1)   count: $(ls "$OUT"/*.tar.zst | wc -l) (Zenodo cap 100)"
echo; echo "=== 6. verify internal paths match what download_data.sh unpacks to"
for a in "$OUT"/*.tar.zst; do echo "-- $(basename "$a")"; zstd -dc "$a" | tar -t | head -3 | sed 's/^/     /'; done
