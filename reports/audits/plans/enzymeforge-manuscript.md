# Audit plan — enzymeforge-manuscript

**Target.** The EnzymeForge manuscript (`paper/main.tex`, `paper/sections/*.tex`,
`paper/supplementary.tex`) against this repository at branch
`paper/correct-metric-conventions` (HEAD `27a0a06`, 20 commits ahead of `main`,
unpushed).

**Why this audit.** A 6-agent audit on 2026-07-29 found five blocking defects.
A note in project memory recorded that the fixes were applied and then reverted.
This branch appears to contain them after all. The audit must establish which
of the two records is true, and then go past the known five to the claims that
have never been checked against code at all.

**Repo is the primary source, not the web.** This is a self-audit: the "public
codebase" the workflow expects is our own working tree. No public repo URL is
being audited, so the `Sources` section records local paths and commits.

## Claims to check

### A. The five defects from the 2026-07-29 audit
1. Convergent-evolution identity metric — was not an alignment; all 5 pairs homologs.
2. `run_sweep.py` never seeds torch.
3. §S11 cites the wrong artifact.
4. AUROC estimator mismatch (tie handling).
5. CLEAN macro-F1 convention (+15.6 pp; reverses the reported win).

### B. Architecture constants in `methods.tex` vs code
6. Gated fusion is a per-residue **softmax** over 4 branches, not per-modality sigmoids; `d=256`; FFN+LN after.
7. Attention pooling (Set-Transformer PMA) is the *only* sequence-reduction op; 4-head transformer encoder before it.
8. ForgeAS: 3-layer GATConv, 28-d edge features (16 RBF + 4 quaternion + 8 seq-sep), dual cross-attention, MC-dropout p=0.1 / 20 passes, isotonic calibration, 130-d = 1 + 1 + 128.
9. Cofactor descriptor: 21-d = 1 normalised distance + 20 one-hot types.
10. Split ForgeAS projection (separate scalar/embedding maps, summed pre-LN).
11. Modality dropout p=0.15 on the ForgeAS branch.

### C. Training hyperparameters
12. Focal loss γ=2, α=0.25; label smoothing 0.1 on the flat head only.
13. AdamW β=(0.9,0.999), wd 1e-4, cosine, peak 1e-4, 500-step warmup, ≤30 epochs (50 for AR/gated), patience 5 (8 for 50-epoch).
14. Batch 16 × grad-accum 4; float32 throughout (no AMP).

### D. Dataset and reported counts
15. MechSplit: 1,002 M-CSA entries (802/200), 34,644 enzymes, 6,309 test, 293 test ECs, 256 unseen, 37 recur, 5.9%.
16. Standard: 75,028 proteins, 99.6% AlphaFold coverage, 337 training proteins excluded.
17. ForgeAS leakage ablation: 0.471±0.020 vs 0.461±0.015, +1.0±3.2 pp, 3,392 proteins (9.2%).
18. Sweep breadth: 17 standard / 19 MechSplit configurations.

### E. Reproduction risk (not claim-checking)
19. `verify_paper_tables.py` coverage and exit status.
20. Test suite status.
21. Artifact availability for a third party: checkpoints, data, repo URL.
22. The DOCX pipeline as a divergence surface.

## Method

Lead-owned. No subagents: the harness rule for this session forbids `Agent`
unless the user asks for it, so every check below is run directly and the
absence of delegation is recorded rather than implied.

Each claim gets one of `verified` / `unverified` / `inferred` / `blocked`.
`verified` requires a command whose output is quoted in the evidence notes.
Claims I do not reach are marked `unverified` and listed, not silently dropped.

## Artifacts
- Plan: `outputs/.plans/enzymeforge-manuscript.md` (this file)
- Audit: `outputs/enzymeforge-manuscript-audit.md`
- Provenance: `outputs/enzymeforge-manuscript-audit.provenance.md`
