# Plan — paper/code audit round 4: EnzymeForge manuscript

**Target** the *working-tree* paper (`paper/main.tex`, `paper/sections/*.tex`,
`paper/supplementary.tex`) — note `discussion.tex`, `methods.tex`, `results.tex`,
`supplementary.tex` carry uncommitted round-3 fix edits on top of HEAD `27a0a06`.
**Codebase** this repo, branch `paper/correct-metric-conventions`.
**Date** 2026-08-16.
**Deliverable** `outputs/enzymeforge-manuscript-round4-audit.md` — a claim-by-claim
listing (verified / mismatch / imprecise / unverifiable) with file:line + evidence path.

## Why round 4
Rounds 1–3 exist (`outputs/enzymeforge-manuscript*-audit.md`). Round 3 applied fixes
(M1/M2/M4 + M3 disclosure + new §S10) that are **still uncommitted**, so the text now
in the tree has never been audited as a whole. Round 3's own open items were:
- C1 — availability URL is a private repo (404)
- M3 re-run — `+AR vs base` ablation pair not budget-matched (caption caveat only)

## Steps
1. Read every paper section + supplementary in the working tree; extract claims.
2. Classify claims: (a) table/number, (b) method/equation, (c) data-handling,
   (d) availability/reproducibility.
3. Verify numbers against shipped artifacts under `reports/`, `results/`, and by
   re-running `scripts/verify_paper_tables.py` + related validators.
4. Verify method/equation claims by reading the actual model, training, and metric
   code (`enzymeforge_v2/`, `enzymeforge/`, `scripts/`, `ablation/`).
5. Verify data claims (split sizes, coverage %, provenance) against the artifacts.
6. Re-test the two round-3 open items; check the round-3 edits themselves are
   supported by the artifacts they cite (§S10, provenance numbers).
7. Flag missing code, ambiguous defaults, reproduction risks.
8. Write the single artifact; end with `Sources`.

## Method note
Lead-owned, no `Agent` delegation (session policy: only on explicit user request),
consistent with rounds 1–3. Numbers are read from shipped artifacts, recomputed from
saved predictions, or measured by instantiating the code.
