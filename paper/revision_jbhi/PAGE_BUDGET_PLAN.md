# J-BHI page-budget plan (draft)

Status: draft for the author's approval. Word counts are measured from the
current `.tex` sources (comments stripped). Page estimates are rough planning
figures and must be re-measured after the first IEEEtran build.

## Current size (measured)

| Part | Words | Tables | Figures |
|---|---|---|---|
| Introduction | 513 | 0 | 0 |
| Related work | 714 | 0 | 0 |
| Methods | 3,095 | 0 | 0 |
| Results | 3,808 | 3 | 3 |
| Discussion | 1,531 | 0 | 0 |
| **Main text** | **9,661** | **3** | **3** |
| Supplement | 8,123 | 12 | 2 |

The main text is 25 single-column pages with 36 cited references. J-BHI allows
14 pages in total (planned to include the supplement), in two columns.

## Target allocation (planning estimate, to be measured)

Assumption: about 900 words per two-column page of running text, floats extra.

| Part | Target words | Pages (est.) | Note |
|---|---|---|---|
| Title, abstract, author block | 250 (abstract) | 0.6 | Abstract done (242 words) |
| Introduction | 600 | 0.7 | Add biomedical use case (about 120 words) |
| Related work | 450 | 0.5 | Fold into Introduction if short of space |
| Methods | 1,700 | 2.0 | See cuts below |
| Results | 2,000 | 2.3 | Keep 4 tables, 2 figures |
| Discussion and limitations | 900 | 1.0 | Limitations stated plainly |
| Floats (4 tables, 2 figures) | | 3.2 | |
| References (about 36 to 45) | | 1.2 | IEEE numeric style |
| Reserve for build slack | | 1.5 | |
| **Total** | **about 6,000** | **about 13** | Leaves about 1 page for supplement |

If the first build overshoots, the cut order is: Related work into
Introduction, Methods ForgeAS detail, Results per-EC breakdown.

## What stays in the main text

1. Problem and the entry-disjoint benchmark (MechSplit), with the homology
   statistics and the lost-builder disclosure (one short paragraph).
2. Evaluation protocol: hierarchical accuracy, primary-EC scoring, cluster
   bootstrap, and its two stated limitations.
3. Results, in this order: CLEAN collapse (figure), standard split table,
   MechSplit table with the sequence-only and kNN/BLAST rows, the component
   effects table (cluster intervals), the controls paragraph.
4. Discussion: what is and is not resolved; ForgeAS reported as unresolved.
5. Data and code availability with the Zenodo DOI (still a placeholder).

## What moves to the supplement (about 1 page of the 14)

- Model architecture details and BridgeNet gating equations.
- ForgeAS predictor architecture and pretraining.
- Full cluster-bootstrap tables (already in the supplement).
- Cofactor descriptor construction; hyperparameters.
- GraphEC section S13. It was kept in full in commit f3e177b (only the main-text
  comparisons were removed), so it still has to be cut to a short exclusion note
  and its verifier guards retired; this is not done yet.

## What moves to a repository technical report (not submitted)

- Audit trail, withdrawn-control notes and per-round provenance text.
- Wall-clock and cluster-run bookkeeping; node and seed incident notes.
- Per-protein attention case studies and the rarity analysis, unless a
  reviewer asks for them.

## Figures

Keep: CLEAN collapse (clean_collapse.pdf) and one architecture panel
(simplified). Candidates to drop or move to the supplement: the improvement
waterfall, the L1 heatmap, attention maps (attn_*.pdf). The two TikZ
architecture sections are the most space-expensive floats and should be
replaced by the single multipanel PDF.

## Template work (mechanical)

- `\documentclass[journal]{IEEEtran}`, `IEEEtran.bst`, numeric citations.
- Replace `authblk` with IEEEtran author block; ORCIDs where supplied.
- Convert wide tables to `table*` or shrink; check the rotated-header table.
- Single-paragraph abstract is already in place; add IEEE keywords.
- Remove the Bioinformatics-specific text (structured abstract, contact line).

## Dependencies on the author

1. Biomedical use case (pathogen or microbiome annotation, drug-metabolising
   enzymes, or both). Citations will be looked up and verified, not recalled.
2. Author-to-affiliation mapping, corresponding author and email, ORCIDs.
3. Zenodo DOI for the Availability section.

## Risks

- The 14-page limit may not hold with 4 tables and 2 figures; measure first.
- The supplement-in-14-pages reading of the limit is my assumption; check the
  current J-BHI author instructions before cutting.
- Moving text out of the main paper must not drop caveats that the verifier
  canaries protect (run-to-run variance, no superiority claim).

## Order of work

1. Template conversion with current text (measure pages).
2. Cut Methods and Related work to budget; re-measure.
3. Add the use case and author block once supplied.
4. Re-run the verifier and the scratch build after each step; commit by
   explicit file name.
