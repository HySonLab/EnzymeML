#!/usr/bin/env bash
# Regenerate the raster PNGs that the DOCX builders embed, from the current
# vector figures, so both editable DOCX pipelines stay in sync with the PDFs:
#   - make_docx.py            (paper_for_googledocs.docx)
#   - update_revised_docx.py  (EnzymeForge_revised.docx + supplementary)
# Run from the paper/ directory. Requires pdftoppm, pdflatex, ImageMagick (convert).
#
# NOTE: Figure 1 (the multi-panel a/b/c architecture, architecture_panels_for_docx.png)
# is NOT regenerated here — the current fig_architecture_panels.py output clips
# interior text. The clean multi-panel image is kept as a preserved asset; the
# _revised.docx leaves its original Fig 1 in place, and make_docx.py embeds the
# preserved PNG. The main paper PDF uses the inline TikZ architecture instead.
set -euo pipefail
cd "$(dirname "$0")/.."

# Plot figures: rasterize the vector PDFs at 300 dpi (trim is safe for these —
# they are saved with a tight bbox and a white margin).
# attn_P05105 / attn_P50717 are NOT rasterized: the attention-pooling
# interpretability claim has been withdrawn and Figure S2 was removed from
# supplementary.tex. Do not reinstate them.
for f in clean_collapse improvement_waterfall \
         mechsplit_l1_heatmap scatter_3_2_1_17; do
  pdftoppm -png -r 300 -singlefile "figures/${f}.pdf" /tmp/_fig_raw
  convert /tmp/_fig_raw.png -trim +repage "figures/${f}.png"
done

# Detailed architecture (Fig S1): compile the TikZ wrapper, rasterize, auto-trim.
pdflatex -interaction=nonstopmode -halt-on-error scripts/detarch_standalone.tex >/dev/null
pdftoppm -png -r 300 -singlefile detarch_standalone.pdf /tmp/_det_raw
convert /tmp/_det_raw.png -trim +repage figures/detailed_architecture_for_docx.png
rm -f detarch_standalone.aux detarch_standalone.log detarch_standalone.pdf \
      /tmp/_fig_raw.png /tmp/_det_raw.png

echo "docx figures regenerated (6 plots + detailed-arch S1)."
