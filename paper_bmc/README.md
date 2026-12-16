# BMC Bioinformatics manuscript

This folder holds the manuscript as prepared for BMC Bioinformatics (Research
article). It supersedes `paper/`, which is the earlier IEEE J-BHI layout and was
never submitted.

- `main.tex`, `sections/`: manuscript (Springer Nature `sn-jnl` class).
- `supplementary.tex`: Additional file 1.
- `CONVERSION_NOTES.md`: every change made from `paper/`, version by version.

The `sn-jnl.cls` class and `sn-vancouver` bibliography style are not included:
take them from the official Springer Nature LaTeX template. `main.tex` sets the
class options `[pdflatex,referee,lineno,sn-vancouver,Numbered]`; the current
official template may name the reference style `sn-vancouver-num`.

Differences from `paper/` that matter for the numbers: CLEAN is reported as the
mean of four training runs per split (`reports/clean_baseline/retrains/`), so
CLEAN's table rows and every comparison against CLEAN differ from `paper/`.
`scripts/verify_paper_tables.py` checks this folder by default; `--paper paper`
checks the earlier layout.

The manuscript text and figures in this folder are © 2026 Han Le Hoang Ngoc,
Hieu Nguyen Van and Truong-Son Hy, all rights reserved. They are published here
so the reported numbers can be verified, and are not covered by the
repository's MIT License.
