# Paper–code audit history

Five rounds of paper-vs-code claim audits, plus their plans. Until now these
lived only in the untracked `outputs/` directory on one filesystem — the round-5
fix list that the current manuscript depends on existed in no branch. They are
copied here verbatim so the manuscript's correction history is reviewable
alongside the code it audits.

Every round targets branch `paper/correct-metric-conventions`.

| Report | Date | HEAD audited | What it covered |
|---|---|---|---|
| [`enzymeforge-manuscript-audit.md`](enzymeforge-manuscript-audit.md) | 2026-08-07 | `27a0a06` | Round 1 — first paper-vs-code claim audit of `main.tex`, `sections/*.tex`, `supplementary.tex` |
| [`enzymeforge-manuscript-audit.provenance.md`](enzymeforge-manuscript-audit.provenance.md) | 2026-08-07 | `27a0a06` | Provenance record for round 1: how it was produced and what it read |
| [`enzymeforge-manuscript-round2-audit.md`](enzymeforge-manuscript-round2-audit.md) | 2026-08-15 | `27a0a06` | Round 2 — re-audit after round 1's fixes; source of the Price-149 / ESMFold-coverage findings |
| [`enzymeforge-manuscript-round3-audit.md`](enzymeforge-manuscript-round3-audit.md) | 2026-08-15 | `27a0a06` | Round 3 — tables and equations verified; the 2026-07-29 defect list confirmed fixed; 4 items left open |
| [`enzymeforge-manuscript-round4-audit.md`](enzymeforge-manuscript-round4-audit.md) | 2026-08-16 | working tree | Round 4 — largest pass; produced the twelve-item fix list that round 5 landed |
| [`enzymeforge-manuscript-round5-audit.md`](enzymeforge-manuscript-round5-audit.md) | 2026-08-17 | `aa848ba` | Round 5 — verified round 4's fixes, struck the calibration claim from the sections, disclosed the MechSplit homology filter |

Plans are under [`plans/`](plans/), one per round.

## Redactions

One, recorded here so the copies can be diffed against the originals:
`enzymeforge-manuscript-round3-audit.md` quoted the maintainer's absolute
working directory, which embeds a personal email address. That one string is
replaced with `<repo root>`. Nothing else was altered in any file.

## Not included here

Two later audit passes (2026-09-14) live in the untracked `audit_20260914/` and
`audit2_20260914/` directories. They are not copied in because they audit the
branch rather than the manuscript, and `audit2_20260914/findings2.md` is the
fix list this directory's newest commits are implementing.

Round 5's calibration fix reached the section files but not the abstract, the
supplement's magnitude paragraph, or the architecture TikZ source; that gap is
what defect D1 of the 2026-09-14 round closes.
