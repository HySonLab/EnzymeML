# Paper–code audit: EnzymeForge manuscript

**Target** `paper/main.tex`, `paper/sections/*.tex`, `paper/supplementary.tex`
**Codebase** this repository, branch `paper/correct-metric-conventions`, HEAD `27a0a06`
**Date** 2026-08-07
**Method** lead-owned, no subagents (see *Coverage and limits*)

## Summary

The manuscript is in far better shape than the audit trail suggested. All five
blocking defects from the 2026-07-29 audit are fixed in code and text, the
metric conventions are machine-enforced, and the methods section discloses its
own weaknesses — including one (unseeded training) that most authors would have
quietly omitted.

Two real mismatches remain, both in the same subsection, both understating
weaknesses rather than overstating results. Neither is fatal; both should be
corrected before submission because each sits in a passage a reviewer will read
adversarially.

The dominant *risk* is not a claim defect at all: 20 commits of correction work
exist only on one disk.

## Critical

None.

## Major

### M1 — The selection-bias paragraph understates the standard-split candidate pool

`paper/sections/methods.tex:311` states the sweep "evaluated 17 configurations
on the standard split and 19 on MechSplit". Both artifact directories contain
**19 rows with non-empty `metrics.json`, and the row-name sets are identical**:

```
standard: 19    mechsplit: 19
ar_baseline, ar_forgeas, ar_scalar_forgeas, baseline_no_forgeas, diffusion_forgeas,
edl_baseline, edl_forgeas, forgeas_full_frozen, forgeas_scalar_only, gated_ar_baseline,
gated_ar_forgeas, gated_baseline, gated_forgeas, mechcon_forgeas, mechcon_low_weight,
sigmoid_ar_forgeas, sigmoid_baseline, sigmoid_forgeas, stage2_forgeas
```

Supplementary Table `tab:supp_sweep_standard` also carries 19 data rows.

`17` looks like a stale count from an in-progress sweep. Two consequences:

1. **It is self-inconsistent.** Two sentences later the same paragraph argues
   from "Selecting a winner from 19 candidates on the same test set".
2. **It understates the disclosed bias.** This paragraph exists specifically to
   admit that reported variants were chosen on the test set. Reporting a
   17-candidate pool where 19 were searched makes the admission weaker than the
   truth. A reviewer who counts the supplementary table rows will find 19 and
   read the discrepancy as sloppiness in exactly the paragraph asking for trust.

**Fix.** `17` → `19`. Status: `verified` mismatch.

### M2 — The `patience 8` early-stopping variant does not exist in the code

`methods.tex:270-272` claims "early stopping (patience 5, or 8 for the 50-epoch
runs)". `patience` is defined once, `enzymeforge_v2/train.py:119`, as `int = 5`,
and is read unmodified at the stopping check (`train.py:462`). No shell runner,
no YAML config, and no CLI flag anywhere sets it to 8:

```
enzymeforge_v2/train.py:119:    patience: int = 5
```

The companion claim in the same sentence **is** supported — the 50-epoch runs
are real, via `--epochs 50` in `scripts/run_standard_multiseed.sh`,
`run_ar_scalar_fresh.sh`, `run_gated_baseline_std_seeds.sh`,
`run_leakage_multiseed.sh` and others. Only the patience half is unsupported.

Every reported run therefore used patience 5. Since the 50-epoch configurations
are the ones in the main tables, this misstates the stopping rule for the
headline results.

**Fix.** Drop "or 8 for the 50-epoch runs", or re-check the run logs if an
override was applied outside version control. Status: `verified` mismatch.

## Minor

### m1 — "Four prediction heads are trained jointly"

`methods.tex:186`. The code's own docstring
(`new_enzyme_function_prediction/features/forgeas/model.py:15-19`) agrees on the
count but not the description: *"Head D: MC Dropout — no separate module."*
Head D has no parameters and is not trained; it is inference-time sampling over
Head A. The paper's own equation block bears this out — it lists three losses
(BCE, triplet, MLM) and then describes the fourth head separately. Suggest
"three trained heads, plus MC-dropout uncertainty at inference".

## Verified as correct

Everything below was checked against code and matches.

| Claim | Evidence |
|---|---|
| Gated fusion is a per-residue **softmax** over 4 branches, not per-modality sigmoids | `bridgenet_quad.py:142-143` |
| `d = 256`, 4-head attention | `model.py:99-100` |
| Split ForgeAS projection (separate scalar/embedding maps) | `model.py:139-148, 304-309` |
| Modality dropout p = 0.15 on the ForgeAS branch | `train.py:147` |
| Focal γ=2, α=0.25; label smoothing 0.1 | `train.py:124-126` |
| AdamW wd 1e-4; cosine with 500-step linear warmup | `train.py:113,118,256-266` |
| Batch 16 × grad-accum 4 | `train.py:115-116` |
| 50-epoch runs for AR / gated configs | `scripts/run_standard_multiseed.sh:72,102` and 6 further runners |
| ForgeAS: 3-layer GATConv, 28-d edges (16 RBF + 4 quaternion + 8 seq-sep) | `forgeas/model.py:7-8,86,197` |
| ForgeAS 128-d L2-normalised embedding; isotonic calibration; 20 MC passes | `forgeas/model.py:14`, `calibration.py:38,126`, `extract.py:90` |

### The five 2026-07-29 defects — all closed

| # | Defect | Status |
|---|---|---|
| 1 | Convergent-evolution "identity" was not an alignment; 5 cherry-picked homolog pairs | **Fixed.** Replaced by Smith–Waterman local/BLOSUM62 (gap −11/−1) over 5,796 same-EC pairs vs 49,902 background, plus an identity-matched control and per-band stratification (`reports/convergent_controlled/summary.json`). AUROC 0.724 / 0.741 matched / 0.639 below 5% identity. The original pairs were re-aligned and retained as `withdrawn_pairs_realigned.json`. Text is correspondingly hedged — the discussion now says the signal is "far too weakly" a functional fingerprint. |
| 2 | `run_sweep.py` never seeds torch | **Fixed**, and disclosed rather than buried: `seed_everything` at `ablation/run_sweep.py:353` with an explicit generator for the shuffling sampler, a pre-commit guard (`scripts/pre-commit-check.sh:35`), *and* a methods paragraph (`methods.tex:327-336`) stating that the reported numbers predate the fix and that the quoted std is an upper bound. |
| 3 | §S11 cites the wrong artifact | **Resolved.** `sec:supp_convergent` exists (`supplementary.tex:715`) and `results.tex:364` resolves to it. |
| 4 | AUROC estimator mismatch | **Fixed**, under machine guard (see below). |
| 5 | CLEAN macro-F1 convention | **Fixed**, under machine guard. |

### Reproduction checks

```
$ python scripts/verify_paper_tables.py
checked 288 values against reports/ground_truth/
all EnzymeForge table cells match the ground truth      → exit 0

$ python -m pytest tests/ -q
39 passed in 39.37s
```

`verify_paper_tables.py` is the strongest reproducibility asset here. It
re-derives Tables 1–3 and S4/S5 from `reports/ground_truth/`, and extends past
tables to the CLEAN and GraphEC baseline rows, the abstract's numbers, and every
p-value quoted in prose — plus a guard on the DOCX generators so a rebuild
cannot resurrect superseded values. Its docstring documents the failure it was
built to prevent. Neither M1 nor M2 is in its scope: it checks numeric cells,
not prose describing protocol.

## Reproduction risks

- **R1 — 20 commits unpushed.** `origin/paper/correct-metric-conventions` is 20
  commits behind local `HEAD`. Every correction above exists on one machine.
  This project has already lost a round of this work: PR #8
  (`auroc-tie-correction`) was closed unmerged and had to be recovered. Highest
  priority action in this report, and it is not a writing task.
- **R2 — DOCX divergence.** `paper/apply_revisions.py` mutates `_revised.docx`
  in place and is not re-runnable; tables are hardcoded. LaTeX and DOCX can
  drift. Mitigated but not eliminated by the verifier's generator checks.
- **R3 — Third-party reproduction unproven.** `scripts/reproduce_tables.sh`
  requires checkpoints and a ≥16 GB GPU. Not executed in this audit.
- **R4 — Repository URL unverified.** `paper/main.tex:135,156` cites
  `https://github.com/HySonLab/EnzymeML`. Not fetched; whether it is public and
  contains this branch is `unverified`.

## Coverage and limits

Checked 14 of the 22 planned claims. **No subagents were used** — this session's
harness forbids `Agent` unless the user requests it, so every result above comes
from a command run directly in the lead session. Nothing here was delegated, and
nothing is reported as delegated.

Planned but **not reached — status `unverified`, not "fine"**:

- Dataset counts: 34,644 enzymes / 6,309 test / 293 test ECs / 256 unseen / 37
  recurring / 5.9%; and 75,028 standard proteins / 99.6% AlphaFold coverage /
  337 excluded.
- MechSplit M-CSA partition: 1,002 entries, 802 train / 200 test.
- ForgeAS leakage ablation figures (0.471±0.020 vs 0.461±0.015, +1.0±3.2 pp,
  3,392 proteins / 9.2%). Project memory records a 3-seed confirmation, but that
  is memory, not a check performed here.
- Cofactor descriptor 21-d composition. `data_loader.py` reads `cofactor_dim`
  dynamically from the data rather than asserting 21, so the manuscript's
  "1 distance + 20 one-hot" was not confirmed from code.
- AR head 64-d parent embedding, EC-tree child masking, dual-flow structure.
- Dual cross-attention in ForgeAS; the 5,106-class count.

## Recommendation

Two one-line text fixes (M1, M2) and one wording change (m1). No experiment
needs rerunning and no number in any table is affected.

Push the branch first. Then close M1/M2/m1, then run the remaining eight
`unverified` claims — the dataset counts are the highest-value of those, since
they appear in the abstract and are the easiest for a reviewer to spot-check
against the shipped artifacts.

## Sources

Local, at commit `27a0a06` on `paper/correct-metric-conventions`:

- `paper/sections/methods.tex`, `results.tex`, `discussion.tex`, `introduction.tex`
- `paper/main.tex`, `paper/supplementary.tex`
- `enzymeforge_v2/bridgenet_quad.py`, `model.py`, `train.py`, `data_loader.py`
- `enzymeforge_v2/ablation/run_sweep.py`
- `new_enzyme_function_prediction/features/forgeas/{model,calibration,extract}.py`
- `scripts/verify_paper_tables.py`, `scripts/pre-commit-check.sh`, `scripts/run_standard_multiseed.sh`
- `reports/ablation_sweep_{standard,mechsplit}/*/metrics.json`, `reports/convergent_controlled/summary.json`

Cited in the manuscript, **not fetched during this audit** (`unverified`):

- `https://github.com/HySonLab/EnzymeML`
