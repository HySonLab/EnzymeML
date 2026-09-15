# Provenance — enzymeforge-manuscript-audit

**Date** 2026-08-07
**Artifact** `outputs/enzymeforge-manuscript-audit.md`
**Plan** `outputs/.plans/enzymeforge-manuscript.md`
**Repo state** branch `paper/correct-metric-conventions`, HEAD `27a0a06`,
20 commits ahead of `origin/…` (unpushed), working tree clean apart from one
untracked `paper_for_googledocs.docx`.

## How evidence was obtained

Lead session only. **No subagents were spawned**; this session's harness forbids
`Agent` unless the user requests it. No web access was used — the audit target
is this repository, so all sources are local paths at the commit above.

Two commands were executed to completion and their output is quoted verbatim in
the audit:

| Command | Result |
|---|---|
| `conda run -n enzymeml_venv_3.10 python scripts/verify_paper_tables.py` | exit 0; "checked 288 values against reports/ground_truth/" |
| `conda run -n enzymeml_venv_3.10 python -m pytest tests/ -q` | 39 passed in 39.37s |

All other findings come from reading source files and from one enumeration
script over `reports/ablation_sweep_*/*/metrics.json` (row counts and names,
quoted in full in finding M1).

## Verification status by claim group

| Group | Planned | Verified | Mismatch found | Unverified |
|---|---|---|---|---|
| A — five 2026-07-29 defects | 5 | 5 | 0 | 0 |
| B — architecture constants | 6 | 6 | 0 | 0 |
| C — training hyperparameters | 3 | 2 | 1 (M2, patience 8) | 0 |
| D — dataset / reported counts | 4 | 1 | 1 (M1, 17 vs 19) | 3 |
| E — reproduction risk | 4 | 2 | 0 | 2 |
| **Total** | **22** | **14** | **2 + 1 minor** | **5** |

Eight planned claims were not reached; they are enumerated individually under
*Coverage and limits* in the audit and carry status `unverified`. They are not
implied to be correct.

## Sources accepted / rejected

- **Accepted:** source files and JSON artifacts at commit `27a0a06`; the two
  command outputs above.
- **Rejected as evidence:** project memory. Memory records a 3-seed ForgeAS
  leakage confirmation and previously asserted that the five defects had been
  reverted — the latter was wrong. Memory was used only to generate hypotheses
  to check, never as a basis for a `verified` label.
- **Not consulted:** `https://github.com/HySonLab/EnzymeML` (cited in
  `main.tex:135,156`). Its reachability and contents are `unverified`.

## Known gaps in this audit

- No GPU reproduction. `scripts/reproduce_tables.sh` was not run, so the audit
  confirms the manuscript matches the committed ground-truth artifacts, **not**
  that those artifacts regenerate from checkpoints.
- `verify_paper_tables.py` checks numeric cells only. Both mismatches found here
  are prose describing protocol, which nothing in the repo currently guards.
