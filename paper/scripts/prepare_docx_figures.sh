#!/usr/bin/env bash
# Regenerate the raster PNGs that make_docx.py embeds, from the current vector
# figures, so the editable DOCX stays in sync with main.pdf. Run before
# scripts/make_docx.py. Requires pdftoppm, pdflatex, and ImageMagick (convert).
set -euo pipefail
cd "$(dirname "$0")/.."

# Plot figures: rasterize the vector PDFs at 300 dpi.
for f in clean_collapse improvement_waterfall; do
  pdftoppm -png -r 300 -singlefile "figures/${f}.pdf" "figures/${f}"
done

# Architecture: compile the TikZ figure standalone, rasterize, and auto-trim.
pdflatex -interaction=nonstopmode -halt-on-error scripts/arch_standalone.tex >/dev/null
pdftoppm -png -r 300 -singlefile arch_standalone.pdf /tmp/arch_raw
convert /tmp/arch_raw.png -trim +repage figures/architecture_panels_for_docx.png
rm -f arch_standalone.aux arch_standalone.log arch_standalone.pdf /tmp/arch_raw.png

echo "docx figures regenerated: clean_collapse.png, improvement_waterfall.png, architecture_panels_for_docx.png"
