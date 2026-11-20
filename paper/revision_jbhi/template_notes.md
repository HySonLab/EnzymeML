# IEEEtran conversion notes (paper/main.tex)

Not built: no LaTeX engine was available. Everything below is from reading the sources.

## Changes in main.tex
- `\documentclass[journal]{IEEEtran}`; `\bibliographystyle{IEEEtran}`; `\usepackage{cite}` added (numeric, compressed ranges). Sections use only plain `\cite{}`, so natbib was dropped without breaking calls.
- Removed: geometry, mathptmx, natbib, titlesec (+ section formatting), authblk, fancyhdr (+ page style), setspace/onehalfspacing, balance, enumitem (`\setlist`; no section uses lists), the `\vspace{-1.2cm}` title hack, `\date`, and the keyword line.
- Abstract: now in `abstract` environment; `% ABSTRACT-BEGIN/END` markers sit inside it, the `\parbox`/`\small`/`\textbf{Abstract---}` wrapper was removed, the text between the markers is otherwise unchanged. Verifier abstract checks pass.
- Keywords: `IEEEkeywords` (comma separated, original five keywords).
- Authors: `IEEEauthorblockN` (three names) + `IEEEauthorblockA` with a `\TODO{author-affiliation mapping ...}` placeholder naming the two known affiliations, and the corresponding-author address. The mapping of authors to affiliations is not set.
- Kept: `\TODO` macro, Zenodo-DOI TODO, `xr`/`\externaldocument{supplementary}`, tikz + libraries, colour definitions, booktabs, multirow, array, subcaption, caption, float, placeins[section], amsmath/amssymb, xurl, hyperref, helvet, graphicx.
- "Acknowledgements" heading renamed "Acknowledgment" (IEEE spelling). The `\small` before the bibliography was dropped (IEEEtran sets bibliography size).
- caption loaded with `font=footnotesize,labelsep=period`; this overrides IEEEtran's own caption look (IEEE discourages the caption package) but subcaption needs it. Drop both if subfigures are unused (no `subfigure` environment found in sections).

## Wide / oversize floats (sections not edited)
- results.tex `tab:standard` (6 columns, `\footnotesize`, `\pm` cells; row such as `.466$\pm$.012 & ... ` x5): likely wider than one column (about 8.8 cm); use `table*` or shrink.
- results.tex `tab:mechsplit` (7 columns, rotated headers, `\pm` cells): likely needs `table*`.
- results.tex `tab:ablation` (5 columns, short): should fit one column.
- Figures use `width=0.62\textwidth`, `0.95\textwidth`, `0.75\textwidth` inside single-column `figure` (results.tex lines ~23, 88, 469). In two-column mode `\textwidth` is twice the column, so these will overflow: change to `\columnwidth` fractions, or use `figure*`. architecture tikz files (`architecture_tikz.tex`, `detailed_architecture_tikz.tex`) are not `\input`'d from main.tex; check how results.tex embeds them.
- `[htbp]` placement is fine; `figure*`/`table*` only float to top of page (use `[t]`).

## Possible conflicts
- `float` package: `[H]` is not used in sections (not found); harmless otherwise.
- `\rotatebox{70}` headers (graphicx) are fine but tall in a narrow table.
- `\paragraph` is used in results.tex; IEEEtran renders run-in paragraph headings, acceptable. `\section*` headings (Funding, Competing Interests, Author Contributions) render unnumbered; IEEE usually wants these folded into Acknowledgment.
- `\path{}` long file names (xurl) can still overfill narrow columns; expect overfull-box warnings.
- `hyperref` + `cite` ordering: loaded cite before hyperref (recommended); `xr` after hyperref as before; `xr-hyper` may be needed if cross-document links break.
- Data/Code Availability section remains a numbered section with a `\url`.

## Not verifiable without a build
1. Compilation, bibliography formatting (IEEEtran.bst must be installed; references.bib entries may need `@misc`/`url` fields to render well).
2. Page count against the 14-page budget.
3. Overflow of the three figures and tables listed above.
4. `xr` resolving supplementary labels (needs supplementary.aux).
5. caption/subcaption/IEEEtran interaction, and hyperref colour/link behaviour.
6. Title line break (`\\`) look and author block width.
