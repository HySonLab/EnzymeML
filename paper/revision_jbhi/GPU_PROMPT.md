# GPU job prompt (2x A100) for EnzymeForge J-BHI revision

Run in the EnzymeForge repo on the server (it has reports/ground_truth/*/*_pred.npz and data/enzymeforge/processed/ec_mapping.pkl). Do not fabricate or copy numbers; every value must come from a run. Save outputs under reports/jbhi_revision/ with a manifest of commit, seed, command, wall time and hardware.

Priority order:
1. Run `python scripts/cluster_bootstrap.py` for every margin reported in the paper (EF vs CLEAN, AR/gating/FA deltas) on MechSplit and standard; append to reports/cluster_bootstrap.csv. Report n_clusters.
2. ESM-2 650M frozen + AR head, sequence only, MechSplit, 5 seeds, same budget and tuning as the EF baseline.
3. ESM-2 embedding k-NN with hierarchical label voting at L1-L3 (train classes only), plus MMseqs2 top-hit transfer at each EC level.
4. One more hierarchical/OOD baseline with public weights (ProteInfer or MAPred) on MechSplit.
5. Entry-disjoint validation split from the training entries (fixed seed); rerun the headline configs (EF+AR, EF+AR+FA(sc), EF+G+AR+FA) with selection/early stopping on it; evaluate test once. 5 seeds each; 3 CLEAN retrains.
6. Shuffled-descriptor cofactor control (permute descriptors across proteins) and a test-time-blank control.
7. Determinism check: two same-seed runs, one forced to resume from checkpoint; report metric differences. Log per-run time and GPU model.
8. ForgeAS on one public catalytic-residue benchmark (Squidly/EasIFA/SCREEN) against those methods; seed MC-dropout.
Stop and report if any item cannot be run as stated.
