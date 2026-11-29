# J-BHI revision: response matrix (author side)

Status key: ACCEPT = change made/planned; PARTIAL; VERIFIED = reviewer's code claim checked in repo. "Needs GPU/server" = per-sample prediction npz and ec_mapping.pkl are not in the laptop checkout (reports/ground_truth holds aggregate JSON only).

| ID | Comment | Verdict | Evidence / action | Blocked on |
|---|---|---|---|---|
| Sec2 format | 14 pp, 250-word abstract, IEEE template, ORCID, Bioinformatics text | ACCEPT | Reformat to IEEEtran; main.tex has 1 TODO DOI placeholder (Data and Code Availability), blocked on the Zenodo publish; move audit trail to repo report | none |
| Sec2 scope | No biomedical motivation | ACCEPT | Add use case (pathogen/microbiome and drug-metabolising enzymes); needs citations | none |
| M1a | EC-disjoint, not mechanism split | ACCEPT | Rename to M-CSA-entry/EC-disjoint; retitle abstract/intro | none |
| M1b | Builder lost | VERIFIED | make_ids.py only derives ID lists from mechsplit.pkl (docstring); mechsplit_expand.py only expands. No script creates the 802/200 partition. Write build_mechsplit.py and diff against ids/*.txt (6,309 test IDs) | M-CSA source + server |
| M1c | EC novelty vs homology confounded | ACCEPT | Homology-matched control split, CARE overlap stats | GPU/server (MMseqs2) |
| M2 | Missing ESM-2+AR, kNN, homology baselines | ACCEPT | GPU prompt items a-d. GraphEC: drop from claims unless fixed (your call) | GPU |
| M3a | Protein-level McNemar ignores clustering | ACCEPT | scripts/cluster_bootstrap.py written (compiles; not yet run on real data) | server npz |
| M3b | 3 seeds, 1 CLEAN run | ACCEPT | 5 seeds, 3 CLEAN retrains | GPU |
| M3c | Selection on test | ACCEPT | Entry-disjoint validation carved from train; test once | GPU |
| M3d | Primary metric inconsistent | ACCEPT | Make acc_L1 and f1_L1 both primary-reported with CIs, state one convention | none |
| M4 | Claims exceed ablations | ACCEPT | Reframe: benchmark + analysis; hierarchical head is the robust finding | none |
| M5 | ForgeAS AUC 0.732 weak; unseeded MC dropout | PARTIAL | Public benchmark eval needs GPU. Seeding: not yet located the extraction entry point in the repo; cache provenance script exists (scripts/write_forgeas_cache_provenance.py) | GPU/server |
| M6 | AlphaFill template leakage | ACCEPT | Map transplant source PDB -> EC; blank-descriptor control; report power for matched-removal control | server |
| M7 | RNG explanation wrong | VERIFIED (partly) | save_checkpoint (train.py ~567-580) stores model, optimizer, step, epoch, best state only; no torch/CUDA/numpy/DataLoader generator state, so a resume replays shuffling/dropout. Sweep driver does call seed_everything and uses a seeded shuffle generator, so "does not seed global generators" is outdated for the current driver but may hold for runs made before that fix. Determinism of worker count NOT yet tested | GPU |
| m1-m2 | Abstract mismatch; UniProt stat citation; PLP example | ACCEPT | Rewrite; cite or drop |
| m3 | AUC 0.504 | VERIFIED | clean_mechsplit_trained_results.json holds clean_auc 0.50425 while Table 1 shows "-". Remove or define it | none |
| m4-m5 | Table 2 row; 2x2 factorial figure | ACCEPT | Add EF+G+AR+FA row; replace waterfall | none |
| m6 | Standard split too small | ACCEPT | State as limitation; larger in-distribution set optional | none |
| m7 | Gate interpretation | ACCEPT | Show gate distributions or delete | server |
| m8 | Supplement bookkeeping; rho=+0.46 | ACCEPT | Move to repo changelog; test class rarity | server |
| m9 | Multi-EC scoring | ACCEPT | Define any-match vs primary | none |
| m10 | Uncertainty notation | ACCEPT | One convention | none |
| m11 | Related work | ACCEPT | Literature search needed (CARE, ReactZyme, OOD EC) | none |
| m12 | Affiliation | ACCEPT | Needs your institution/country | you |
