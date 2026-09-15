# Plan — round 5: land the round-4 fixes, then re-audit

**Target** the *working-tree* paper (`paper/main.tex`, `paper/sections/*.tex`,
`paper/supplementary.tex`) on branch `paper/correct-metric-conventions`, HEAD `27a0a06`
+ 4 uncommitted section edits.
**Date** 2026-08-17.
**Deliverables**
- the 12 round-4 fixes landed and committed
- `scripts/verify_paper_tables.py` extended to guard what round 3 added
- recompiled `paper/main.pdf` + `paper/supplementary.pdf`
- `paper/PAPER_CLAIM_AUDIT.md` (round-5 cross-model audit) + `paper/CITATION_AUDIT.md`

## Why round 5 is remediation-first

Round 4 (`outputs/enzymeforge-manuscript-round4-audit.md`, 2026-08-16) audited exactly
this working tree and produced a ranked 12-item fix list. **Nothing has been landed.**
Spot-checked 2026-08-17 and still open: M3 (`supplementary.tex:229` GELU vs `nn.ReLU`
throughout `enzymeforge_v2/`), M4 (`supplementary.tex:993` `[-50,50]` vs
`losses.py:78 clamp(-30.0, 30.0)`), M7 (75:1 at `methods.tex:128,289`,
`supplementary.tex:957`), M9 (hardcoded xrefs at `results.tex:52,257`).

So a fresh audit now would mostly re-derive round 4. Fix first, audit after.

**No retraining is required for any item.** Every open finding is a text edit or a
recomputation from artifacts already in `reports/`.

### New finding (not in round 4): the attention figures are drawn from mispredictions

Investigated 2026-08-17. **Canonical artifact is `reports/attention_analysis_mechsplit/`**,
proven three ways: `paper/scripts/fig_attention.py:18` hardcodes
`SRC_DIR = ROOT / "reports" / "attention_analysis_mechsplit"`; the shipped PDF's y-axis
tops at 0.12 (mechsplit max 0.1113 x 1.15 = 0.128; the standard artifact would give
0.065); and the PDF's x-label prints "predicted EC 3.2.1.132" (mechsplit), not 3.2.1.17
(standard). Round 4's 44/139 is therefore the right number.

**But both proteins are EC 3.2.1.17** (`supplementary.tex:890`, Table S10 `:840`) and the
MechSplit model predicted **3.2.1.132** for both — right to L3 (3.2.1), wrong at L4, the
level exact-match accuracy scores. That wrong EC is printed on the x-axis of both shipped
figures while the main caption reads "two lysozymes (EC~3.2.1.17)". §S15 concludes this
provides "an interpretable basis for EnzymeForge's predictions"; the two predictions it
rests on are wrong. The standard-split model predicted 3.2.1.17 correctly for both.

M6 also extends to P50717, which round 4 did not check. Canonical artifact,
mean-normalized:

| protein | catalytic residue | rank | vs mean | verdict |
|---|---|---|---|---|
| P05105 | 50 | 44/139 | 0.76x | below average — not a peak |
| P05105 | 68 | 2/139 | 7.36x | genuine peak |
| P50717 | 52 | 30/142 | 1.24x | marginal — not a peak |
| P50717 | 70 | 2/142 | 5.86x | genuine peak |

Switching to the standard artifact does not rescue the claim — it is worse on attention
(pos 50 rank 76/139 at 0.12x; pos 52 rank 77/142 at 0.13x) while being right on EC. The
trade is correct predictions with a weaker peak story versus wrong predictions with
sharper peaks; neither supports the current caption.

**Root cause:** the artifact JSONs record no checkpoint/row/split, and
`analysis_attention.py` never writes what `--checkpoint`/`--sweep-dir --row` it ran with.
Provenance rests on the `_mechsplit` directory-name convention alone, which is how two
divergent copies coexisted unnoticed.

**Recommendation:** re-extract on the standard-split `gated_forgeas` checkpoint, rebuild
both figures, and rewrite §S15 around positions 68/70 only. Position 50 is below mean in
either artifact, so nothing true is lost; the peak ratio weakens to 5.15x, which is the
honest number. Minor: the caption says "(arrows)" but the script draws `axvline` +
`scatter` with a "catalytic residue" legend.

## Phase 0 — unblock (needs the user)

1. `printenv OPENAI_API_KEY | codex login --with-api-key`. Every Phase-5 skill requires
   `mcp__codex__codex` and fails closed rather than self-reviewing; without this, Phase 5
   reverts to lead-owned auditing as in rounds 1-4.
2. **C1 — deferred by the user (2026-08-17): the repo will be made public later.** The
   availability statement at `main.tex:135`, `main.tex:156` and the seven "available in
   the code repository" pointers therefore stay as written; no text change. Open since
   round 2. Must be closed before submission — until the repo is public, every
   reproducibility pointer in the paper is unreachable to a reader, and round 5's audit
   will re-raise it as critical.
3. Install `latexmk` into `~/.local/bin` — `/paper-compile` gates on
   `which pdflatex && which latexmk && which bibtex` and latexmk is absent on this
   cluster (the `texlive/3.141592` module is an empty stub).

*Skills: none. Manual.*

## Phase 1 — recompute the six numbers (~half day)

Do this before touching prose; the text depends on the outputs. Each step writes to
`reports/` so round 5 can source it.

1. **M1/M2 epoch budget** — read every run's `config.json`. Measured today:
   standard `{(50,8): 6, (30,5): 11}`, mechsplit `{(50,8): 6, (60,5): 1, (30,5): 12}`.
   Correct `supplementary.tex:284-295` and drop the §S8 claim that `+G vs base` is
   matched at 30/5.
2. **M5 GraphEC support stratification** — recompute at lambda = 1 with diffusion on;
   `supplementary.tex:670`'s 0.897 becomes 0.944. Emit to `reports/`.
3. **M6 attention** — now larger than a caption fix. Re-extract P05105/P50717 on the
   standard-split `gated_forgeas` checkpoint (correct EC predictions), rebuild both
   figures via `fig_attention.py` with `SRC_DIR` repointed, and rewrite §S15
   (`supplementary.tex:890-905`) plus both subcaptions (`:911`, `:919`) around positions
   68/70 only. Also add `checkpoint`, `row` and `split` fields to the artifact JSON in
   `scripts/analysis_attention.py` so provenance stops depending on the directory name.
4. **M7 magnitude ratio** — measure from the shipped features; ~30:1, not 75:1. Name the
   two quantities being compared.
5. **M8 pooled-SD interval** — `discussion.tex:21` "between 1.1 and 2.3 pooled standard
   deviations" does not reproduce. Recompute or drop.
6. **M10 matched ablation pair** — replace `supplementary.tex:973`'s 0.484-vs-0.394 with
   a budget-matched pair (+1.7 pp or +4.3 pp).

*Skills: none.* `/analyze-results` builds sweep comparison tables and adds narrative;
`/experiment-audit` hunts fabrication (already ruled out in round 2 — checkpoint re-eval
reproduces bit-exactly); `/result-to-claim` judges what claims results support and wants
W&B / `EXPERIMENT_LOG.md`. All three are the wrong instrument for six targeted
recomputations. Plain Python against `reports/`.

## Phase 2 — land the text edits (~half day)

Mechanical once Phase 1's numbers exist. Targets:

| item | file:line | change |
|---|---|---|
| M3 | `supplementary.tex:229` | GELU -> ReLU throughout |
| M4 | `supplementary.tex:993` | `[-50,50]` -> `[-30,30]` |
| M9 | `results.tex:52,257` | hardcoded `Section~S6`/`S11` -> `\ref` (S9/S13) |
| M6 | `supplementary.tex:894`, captions `:911,:920` | rewrite around position 68 only |
| i1 | `methods.tex:313-314` | narrow SD scope to the reported cells |
| i2 | `supplementary.tex:898-899,:919` | 69.1%/139 -> 68.6%/137 (match Table S10) |
| i3 | `supplementary.tex:983` vs `results.tex:300`, `discussion.tex:12` | label +7.3 pp single-seed vs +5.8 pp 3-seed |
| i4 | `methods.tex:319-320` | state the 17-vs-19 sweep-count inconsistency |
| i5 | `results.tex:206` | qualify "most favourable" (AUROC is higher at lambda = 0.5) |
| i6 | `supplementary.tex:427-429` | 1.5-2.0x holds only after rounding (baseline is 2.03) |
| i7 | `methods.tex:192` | three trained heads + MC-dropout at inference, not four heads |

*Skills: none.* `/paper-write` drafts from a `PAPER_PLAN` and `/paper-writing` is the
full W3 pipeline from `NARRATIVE_REPORT.md`; either would rewrite text that took twelve
commits to get right. Targeted `Edit` only.

## Phase 3 — close the guard gap (~1 day, highest long-term value)

`verify_paper_tables.py` passes 288 values (re-ran clean 2026-08-17) but reads neither
`discussion.tex` nor the ~60 cells round 3 added — where 6 of round 4's 10 mismatches
sit. Extend to:

- `discussion.tex` (the file is never opened -> M8)
- §S8 epoch configs, against each run's `config.json` (-> M1, M2 mechanically)
- §S10 provenance table, against `reports/test_subset_sensitivity/summary.json`
- §S3 cofactor coverage, §S9 homology table
- §S4 parameter counts, by instantiating the model
- methods structure-provenance numbers (98.2 / 73,646 / 1,382 / 154 / 28.5%)
- **figure-vs-text consistency:** assert each attention figure's `predicted_ec` matches
  the EC the paper claims for that protein (would have caught the §S15 misprediction)

Then wire it into the pre-commit hook beside the existing `seed_everything` check
(commit `9676149`).

*Skills: none.* Note `/meta-optimize` is unrelated despite the name — it optimizes
ARIS's own SKILL.md files, not this verifier.

## Phase 4 — commit and recompile

1. Commit the 4 edited section files **and** the two untracked paths that are the sole
   evidence for §S10: `scripts/analysis_test_subset_sensitivity.py` and
   `reports/test_subset_sensitivity/`. Without them §S10 is unsourced.
2. Recompile both PDFs — currently dated 2026-08-06, predating every round-3 fix let
   alone round 4.

*Skills: **`/paper-compile paper/`*** (compiles, iterates on LaTeX errors, page-limit
check) — after Phase 0.3 installs latexmk. `/overleaf-sync` only if coauthors edit in
Overleaf.

## Phase 5 — round-5 audit

1. **`/paper-claim-audit paper/`** — primary. It is zero-context *by contract*: its Core
   Principle refuses "any prior audit results" and thread-independence forbids prior
   audit outputs as input. Round 5 therefore **cannot** be told about rounds 1-4 and
   will re-derive some of their findings. That is the anti-confirmation-bias mechanism,
   not waste — budget for overlap, and do not read a re-finding as a regression.
   Its real job here is the ~20 numbers Phases 1-2 changed, which no round has audited.
2. **`/citation-audit paper/`** — fills a genuine gap: rounds 1-4 audited numbers
   exhaustively and never opened `references.bib`. Its own doc puts the gating point
   after `paper-claim-audit` and before the final compile. Catches wrong-context
   citations, venue/year drift, phantom DOIs — worth it for a paper leaning on CLEAN,
   GraphEC, M-CSA and AlphaFill. Needs network (`WebSearch`/`WebFetch`).

Optional: `/render-html` for a coauthor-readable view of the audit MD.
`/kill-argument` will most likely emit `NOT_APPLICABLE / not_theory_or_scope_paper` —
it self-declines on empirical papers without theorems. `/integrity-forensics` clones a
SHA-pinned Anti-Autoresearch copy on first run; low marginal value after four internal
rounds — reserve for immediately pre-submission.

## Sequencing note

Phases 1-2 come before Phase 3 even though Phase 3 has more durable value: extending the
verifier against text you are about to change means writing the checks twice. But do not
let Phase 3 slip — rounds 1-4 each found defects in the *previous* round's fixes, and a
mechanical guard is the only thing that breaks that cycle.

## Exit criteria

- [ ] C1 resolved — repo made public (deferred by the user 2026-08-17; blocks submission, not the other phases)
- [ ] §S15 rebuilt from a correctly-predicted checkpoint; figure EC matches the caption
- [ ] M1-M10 and i1-i7 landed
- [ ] `verify_paper_tables.py` covers §S3, §S4, §S8, §S9, §S10 and `discussion.tex`; in pre-commit
- [ ] §S10 evidence committed
- [ ] both PDFs rebuilt from the fixed sources
- [ ] round-5 claim audit + citation audit clean, or every finding triaged

## Method note

Skill availability: ARIS installed 2026-08-17 from
`Auto-claude-code-research-in-sleep` @ `0c65f8b` (82 skills, symlinked via
`.aris/installed-skills.txt`). Of the 82, four apply to this plan
(`/paper-compile`, `/paper-claim-audit`, `/citation-audit`, `/render-html`) — ARIS
targets a generate-then-review pipeline, whereas this manuscript is in late-stage
evidence correction. Phases 1-3 are lead-owned, no `Agent` delegation, consistent with
rounds 1-4. Audit skills write reviewer traces to `.aris/traces/`, which is gitignored;
un-ignore explicitly if traces should ship as audit evidence.
