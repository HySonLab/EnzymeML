#!/usr/bin/env bash
# Regenerate every raster PNG that the DOCX builders embed, from the current
# vector figures, so both editable DOCX pipelines stay in sync with the PDFs:
#   - make_docx.py            (paper_for_googledocs.docx)
#   - update_revised_docx.py  (EnzymeForge_revised.docx + supplementary)
# Run from the paper/ directory. Requires pdftoppm, pdflatex, ImageMagick (convert).
set -euo pipefail
cd "$(dirname "$0")/.."

# Plot figures: rasterize the vector PDFs at 300 dpi.
for f in clean_collapse improvement_waterfall attn_P05105 attn_P50717 \
         mechsplit_l1_heatmap scatter_3_2_1_17; do
  pdftoppm -png -r 300 -singlefile "figures/${f}.pdf" "figures/${f}"
done

# TikZ architectures: compile each standalone wrapper, rasterize, auto-trim.
render_tikz () {  # $1 = wrapper basename (in scripts/), $2 = output png basename
  pdflatex -interaction=nonstopmode -halt-on-error "scripts/$1.tex" >/dev/null
  pdftoppm -png -r 300 -singlefile "$1.pdf" /tmp/_tikz_raw
  convert /tmp/_tikz_raw.png -trim +repage "figures/$2.png"
  rm -f "$1.aux" "$1.log" "$1.pdf" /tmp/_tikz_raw.png
}
render_tikz arch_standalone    architecture_panels_for_docx      # main Fig 1
render_tikz detarch_standalone detailed_architecture_for_docx    # supp Fig S1

echo "docx figures regenerated (6 plots + 2 architectures)."
