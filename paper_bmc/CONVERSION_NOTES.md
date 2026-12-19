# EnzymeForge: conversion to the BMC Bioinformatics layout

Converted 2026-12-14 from the IEEE J-BHI (IEEEtran) draft. No result number,
table cell or citation was changed; a token-level comparison of every number in
the old and new sources shows differences only in layout values (figure widths,
column spacing, colour codes) and in the new "Additional file 1" labels.

## How to build

The Springer Nature class is not included. Download the official template
(`sn-jnl.cls` and `sn-vancouver*.bst`) from Springer Nature, or start from the
Springer Nature template on Overleaf, and put the files next to `main.tex`.

    pdflatex supplementary && bibtex supplementary && pdflatex supplementary && pdflatex supplementary
    pdflatex main && bibtex main && pdflatex main && pdflatex main

The test build here used an older copy of the class (2019 v0.1, from a GitHub
mirror), whose reference option is `sn-vancouver,Numbered`. The current
official class is expected to use `sn-vancouver-num` instead; the comment at the
top of `main.tex` says what to change if the class reports unused options.

## What changed

| Area | Change |
|---|---|
| Class | `IEEEtran` to `sn-jnl` with `pdflatex,referee,lineno` (single column, double spacing, line numbers) |
| Title page | Springer Nature author and affiliation macros; S. H. Truong marked as corresponding author |
| Abstract | Labelled Background / Results / Conclusions; sentences unchanged and in the same order |
| Background | "Introduction" renamed; "Related Work" is now its subsection |
| Conclusions | New section holding two passages moved unchanged from the end of the Discussion |
| Back matter | Supplementary information, List of abbreviations, Declarations (ethics, consent, availability, competing interests, funding, contributions, acknowledgements, AI use) |
| Figures | Single-column floats; the early citation of the CLEAN figure in the Background was removed so figures are numbered in order of first mention |
| Tables | Short title above, legend below as a table note; Table 2 column spacing narrowed to fit |
| Supplement | Cited as "Additional file 1: Section Sx"; the hard-coded "Table S3" is now a linked reference |
| References | Numbered Vancouver style through the class; `cite` and `caption` packages dropped |
| Wording | Two phrases only: "the current state of the art" removed; "partitioning enzymes by catalytic mechanism" changed to "assigning whole M-CSA entries to one partition" |

## Still open (marked in red in the PDF)

1. Zenodo DOI of the data deposit.
2. Licence and archived-release DOI for the code.
3. "All authors read and approved the final manuscript" (confirm, then add).
4. AI-use statement (authors to write).

## Not changed, needs an author decision

- Author to affiliation mapping, and given/family name tagging (`\fnm`, `\sur`).
- Corresponding author email set to thy@uab.edu (2026-12-14), matching the UAB affiliation.
- `technical_report.tex` is still cited as a file in the repository. It keeps the
  old title, a "withdrawn" section and statistics that its own first paragraph
  says the paper supersedes, so it was not turned into Additional file 2.
- Table 2 lacks rows for EF + G, EF + G + AR and EF + G + AR + FA, which the
  text and Table 3 quote.
- CLEAN AUC 0.504 is quoted in Results; Table 1 shows a dash for CLEAN's AUROC.
- Methods give 17 and 19 configurations; Discussion limitation (ii) gives 19.
- The UniProt size statistic appears twice in the Background.
- Two cited paths contain `reports/jbhi_revision/`.
- Figures: the vector PDFs were not in the archive, so the test build used the
  PNG exports. `\includegraphics` now names the files without an extension, so
  a PDF placed in `figures/` is picked up first.
- Rerun `scripts/verify_paper_tables.py`: the abstract markers are kept, but
  the labels now sit inside them and the section files have moved.
- `xr` makes natbib warn about "multiply defined citations"; numbering is
  unaffected.

## Discussion restructure (2026-12-14, second pass)

No result number was removed; the only numbers added repeat figures already in
the paper (in Conclusions, and "17" in the selection limitation to match Methods).

| Area | Change |
|---|---|
| Results 3.5 | New subsection "Pre-registered cofactor ablation": the text of former limitation (v), moved; only its opening words changed |
| Results 3.6 | New subsection "Template information in the cofactor input": the text of former limitation (vi), moved; opening words and one cross-reference changed |
| Discussion | Limitations is now a subsection of six short named items, each stated once with what was done about it; about 570 words, down from about 1,100 |
| Discussion | New subsection "Future directions" (about 160 words). Six of its eight items are new statements; all are phrased as possibilities, not commitments. Authors to approve |
| Conclusions | Rewritten (about 180 words): the benchmark, the two findings, and what they mean for practice. All numbers already appear elsewhere in the paper |
| Methods | Removed the five-line "Limitations" summary paragraph that duplicated the Discussion; subsection renamed "Reproducibility and configuration selection" |
| Background | The contribution list now says the split is "released as a fixed artifact with a validation script, not as a build that can be rerun (Methods)". The lost builder script is still disclosed in Methods, in the Discussion and in Availability of data and materials |
| Selection limitation | "chosen from 19 candidates" now reads "from the 17 (standard split) and 19 (MechSplit) configurations", as Methods states |
| Supplement | "main-text limitation (v)" now points to the Results subsection |

Still to revisit when the CLEAN retrains finish: the sentences saying CLEAN was
trained once (Background, Methods "Intervals", Discussion "Statistics").

Third pass (2026-12-14): the "Split construction" limitation no longer explains
why the split cannot be rebuilt; it states only that MechSplit is a fixed
artifact and points to Methods. The reason is still given in Methods and in
Availability of data and materials.

## Redundancy pass (2026-12-14, version 4)

Main text 8,195 -> 7,616 words (-579, 7.1%). Every number still appears at least
once, except two deliberately removed: "250+ million" (replaced by the cited
"about 246 million") and the released-checkpoint figure 0.955.

| Section | Change |
|---|---|
| Background | UniProt statistic stated once, with its citation; CLEAN described once; contribution 2 no longer carries result numbers; the interval caveats moved out (they are in Methods) |
| Background | Framing aligned with Methods: MechSplit keeps whole M-CSA entries on one side, "a proxy for mechanistic similarity and not a measure of it". Removed "to our knowledge it has not been systematically quantified" and "Rhea reactions give the reaction context" |
| Background | Removed: the 0.955 checkpoint sentence, and the remark about gains in cofactor-dependent classes (neither is reported in Results) |
| Methods | EC-number linkage and the 37-of-293 overlap each stated once; result statements removed from the model description and from the Figure 1 legend; "eight or three of 66" moved to Results |
| Results 3.2 | Retitled "Model configurations" and cut to the notation key |
| Results 3.3 | Interval method no longer re-explained; "not separable from CLEAN" stated once per split; "identical data" corrected to "the same partition" |
| Results 3.4 | Now holds the ForgeAS pair-separation result (AUROC 0.724, moved from Background) and the gated-fusion margins on both splits (moved from Discussion) |
| Figure 2 | Legend now describes what is plotted (three bar groups, levels 1-3). It previously described only CLEAN and quoted an AUC the figure does not show |
| Discussion | Paragraphs 1 and 2 cut to interpretation with pointers to Results; limitations no longer restate Methods |

New open items:
- Figure 2: the legend needs a statement of what the error bars show (red placeholder), and the in-figure label "mechanism-disjoint" should read "entry-disjoint" when the figure is regenerated.
- Repeated-statement counts after this pass: no-superiority 2 (Background, Discussion); CLEAN-single-run 6 (Methods 2, two table legends, Discussion 2); 0.950 3 (Results 2, Conclusions 1).

## Version 6 (2026-12-14): Overleaf author edits, American spelling, reference fixes

| Area | Change |
|---|---|
| Title page | Corresponding author is "Truong-Son Hy", Department of Computer Science, University of Alabama at Birmingham (from the authors' Overleaf copy) |
| Authors' contributions | Overleaf wording, with initials T.S.H. |
| Availability | Zenodo DOI 10.5281/zenodo.22809900 inserted as a full https://doi.org link |
| Abstract | Comma after "benchmarks"; the GitHub sentence from Overleaf now ends the Conclusions paragraph |
| Supplement | Author name updated |
| Spelling | American throughout the manuscript and supplement (29 words changed). The heading "Acknowledgements" is left as the journal's standard heading; reference titles are left as published |
| Figures | The two vector PDFs from Overleaf replace the PNG stand-ins |
| References | Focal loss pages corrected to 2999--3007 (Crossref). ProTrek now cites the journal version: Su et al., Nature Biotechnology 44(8):1310--1316, DOI 10.1038/s41587-025-02836-0 |

Four red placeholders remain: code licence and archived-release DOI; the "all
authors read and approved" sentence; the AI-use statement; what the error bars
in Figure 2 show.

Not changed: the repository's own references.bib still has the old focal-loss
pages and the ProTrek preprint.

## v7 (15 Dec 2026): CLEAN as four training runs

Source: `reports/clean_baseline/retrains/` (seeded retrains, seeds 1-3, both splits) plus the original run (CLEAN default seed 1234).

- CLEAN rows in Tables 1 and 2 are now mean±SD over four runs; headline numbers 0.950/0.411/53.9 pp became 0.951/0.372/57.9 pp.
- All EF-minus-CLEAN intervals replaced (Results, Additional file 1 S7 table) from `combined_interval_clean4_{mechsplit,standard}.csv`.
- Intervals excluding zero: seven of 66 (was three): five new against CLEAN on MechSplit (AR+FA(sc) at L1 and L2; AR, G+AR, G+AR+FA at L2); EF+G+AR at L3 no longer excludes zero. Standard split: none, as before.
- Abstract, Results, Discussion summary, Statistics limitation, Conclusions, Methods (Intervals, Configuration selection) and Introduction reworded accordingly; "no configuration is distinguishable from CLEAN" removed; superiority is still not claimed (uncorrected, test-set selection).
- Counts across 66 comparisons: 12 under sampling error alone (was 8), 7 combined (was 3), 5 two-stage (was 2).
- New TODOs (need reruns with CLEAN as four runs): kNN-vs-CLEAN interval; homology-matched re-weighting for CLEAN; Fig. 2 redraw.

## v9 (15 Dec 2026)
- kNN vs CLEAN (four runs): L1 -2.18 [-11.65, +7.30], L2 -5.76 [-9.90, -1.62], L3 -3.48 [-6.67, -0.28] (`reports/clean_baseline/retrains/knn_vs_clean4_mechsplit.csv`).
- Homology re-weighting for CLEAN (four-run mean): gap 57.9 -> 32.9 pp; AR baseline reproduces 50.5 -> 27.5.
- Fig. 2 caption states bars and error bars; figure file still to be replaced by the redraw from the updated `paper/scripts/fig_clean_collapse.py`.
- v10 (16 Dec 2026): Fig. 2 replaced by the redraw from `paper/scripts/fig_clean_collapse.py` (CLEAN as four-run means, SD error bars).
- v11 (16 Dec 2026): S5 training-set size corrected to 25,923 (the list CLEAN trained on; confirmed on Cheaha), was 28,335 (pre-filter count).
- v12 (16 Dec 2026): AI-use statement added (Claude Code 2.1.0 and Claude; models Claude Fable 5.2 and Claude Opus 5.5).
- v13 (16 Dec 2026): availability statement names the MIT License (LICENSE file added to the repository).

## v14 (16 Dec 2026): verifier now checks this manuscript
- `scripts/verify_paper_tables.py` reads `paper_bmc/` by default (`--paper paper` for the earlier layout): 728 values checked, none mismatched.
- Two corrections it found: Table 1 CLEAN f1_L1 SD is .012 (was .013); CLEAN is 0.8 pp below the L2 trivial floor (was "about 0.9").
- Supplement S7 cites both four-run interval tables by full path.
- `technical_report.tex` carries a dated note that its CLEAN figures describe the first run only.
- v15 (16 Dec 2026): Table 1 footnote explains why CLEAN has no AUROC (its MaxSep output is a ranked shortlist, not a per-class score vector).
- v16 (16 Dec 2026): Squidly cited as 2026, the year of the eLife version of record (Crossref: published 2026-09-04; the 2025 date was the reviewed preprint).
- v17 (17 Dec 2026): supplement format. All four supplement tables now carry a short title above and the legend below (`\tabnote`), matching the main text's three tables; previously title and legend sat together in the caption. A line after `\maketitle` names the article the file accompanies, since BMC deposits additional files in Figshare as standalone objects. The technical report is cited with the repository URL rather than a bare path. The unused `\TODO` macro is gone. The arXiv generator (`make_arxiv.py`) rewrites the BMC "Additional file 1 (supplementary.pdf, PDF)" entry as an ancillary-file sentence, and now sets `sn-vancouver,Numbered` instead of `sn-vancouver-num`, which the template's own `sn-jnl.cls` does not define and which left every citation undefined. `scripts/verify_paper_tables.py` rebuilds the S7 table's caption, so its BMC branch was updated to the title/`\tabnote` form; 728 values still check with no mismatch, and `--paper paper` is unchanged.
- v18 (17 Dec 2026): supplement is single column. Auditing the built PDF showed the reference list sitting between S8 and S9, so Sections S9--S11 printed after it; `thebibliography` now stands immediately before `\end{document}`. The two-column 10pt layout was also overflowing Table S4 by 103 pt and breaking file paths mid-word, so the class is now `11pt,a4paper` with 2.5 cm margins, `xurl` is replaced by `url` (breaks only at `/`, `_`, `.`), and the two `table*` environments became `table`. All four tables use `[H]` from the `float` package: at `[t]` or `[!ht]` they still drifted past the references, because the sections that discuss them are short. Result: 6 pages, no overfull boxes, tables in document order, references last. `verify_paper_tables.py` follows the new table delimiters; 728 values check with no mismatch.
- v19-v20 (17 Dec 2026): both manuscript placeholders resolved. Availability of data and materials names the `v1.0-bmc` tag (an archived copy cannot carry its own DOI); Authors' contributions states that all authors read and approved the final manuscript.
- v21 (19 Dec 2026): first cold review. The abstract's conclusion no longer names pathogen and gut-microbiome enzymes, which the paper does not evaluate, and carries the caveat that part of the CLEAN margin reflects retrieval confined to training classes. Section S11 states that its margins use CLEAN's default-seed run (0.411), not the four-run mean. Figure 2's caption gives CLEAN's standard-split level-2 and level-3 accuracies, which Table 1 does not carry. Methods gives the non-AR epoch budget as 30 to 60. The Discussion states that no comparison survives a Holm correction across the 66, and the trivial-floor caveat is applied to the AR-head contrast as well as to CLEAN.
- v22 (19 Dec 2026): second cold review. ForgeAS's pretraining pool was filtered against the test sets by sequence identity only; Methods, Limitations and a new Section S12 (Tables S5, S6) report the overlap with EC classes unseen in MechSplit training and its effect on the margins (`reports/forgeas_pretraining_ec_overlap.json`, `reports/forgeas_overlap/`, `scripts/forgeas_overlap_sensitivity.py`). Results reports ten further runs of the headline configuration (the cofactor study's `on` arm). Factual corrections: "the AR baseline" is named as EF + AR with its standard-split accuracy; the 29,919 denominator is stated; 256 unseen EC classes is counted against the 28,335 training entries (258 against the 25,923 trained on); Section S4 says its counts are training runs over both splits; the cofactor bound is given for both intervals; Section S7 says which five comparisons the two-stage bootstrap keeps; the Background example of mechanism leakage said "same partition" where it meant different partitions; Figure 1 is narrower so its caption clears the page number. `verify_paper_tables.py` gains `check_forgeas_overlap` (781 values, no mismatch).
- v23 (19 Dec 2026; Acknowledgements name the Cheaha supercomputer of UAB IT Research Computing in place of "HySonLab cluster"): four changes from the second cold review. (1) One standard for "resolved"/"separable": the combined interval and the two-stage bootstrap must both exclude zero (Methods, "Intervals"). Five of 66 comparisons meet it; EF + G + AR + FA against CLEAN at acc_L2 and the sequence-only gap to EF + AR + FA(sc) at acc_L1 no longer count, so "four configurations at the second level" is three, and Tables S4 and S6 mark with a dagger the cells whose first interval alone excludes zero. Section S12 and Limitations state that without the 344 proteins in classes seen only by ForgeAS the headline first-level margin is not resolved. (2) Section 3.4 no longer calls the AR-head effect "established", "unambiguous" or "reproducible": it is resolved at the second level on the concat base, and pooled SD is described as a scale, not a test. (3) Tables 1 and 2 carry all seven configurations. The added rows change two statements the shorter tables had hidden: the highest third-level values on MechSplit belong to EF + G + AR (acc_L3 0.153, f1_L3 0.053), not EF + AR, and two configurations are above the acc_L3 trivial floor, by 0.6 and 0.2 pp; on the standard split the highest f1_L1 is EF + AR + FA(sc)'s 0.976. The standard-split intervals cover five configurations and the text now says so. (4) Softer wording: "retrieval fails entirely", "any method", "indistinguishable from random", "tight nulls", "consistent trends", "Transplant provenance therefore does not account", "the design choice our analysis supports", "what EC predictors achieve", and "bounds" for the selection check. `verify_paper_tables.py`: both tables check all seven rows and which cell is bold; `check_resolved_standard` checks the counts, the named configurations, the two-stage bounds and the daggers; on Windows it reads files as UTF-8 and hashes text files independently of CRLF checkout (948 values, no mismatch).
- v23 release (19 Dec 2026): the Availability statement and README name the tag `v1.0.1-bmc`, the release made from the final manuscript commit; `v1.0-bmc` (commit ef35317) predates Section S12 and the v19 to v23 text.
- v23 final wording (19 Dec 2026): the cofactor ablation is called pre-specified, not pre-registered, since its protocol is a file written before the runs and kept in the repository, not an entry in an external registry; Results says so. The tag named in the Availability statement and README is `v1.0.2-bmc`.
