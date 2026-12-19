# EnzymeForge and MechSplit

**Enzyme function prediction under entry-disjoint evaluation.**

This repository holds the code, the MechSplit benchmark split, and the result files for the
manuscript *EnzymeForge: Enzyme Function Prediction Under Entry-Disjoint Evaluation*
(prepared for BMC Bioinformatics; sources in [`paper_bmc/`](paper_bmc/)).

- **MechSplit** assigns whole M-CSA entries to training or test: 34,644 enzymes, of which
  6,309 are test proteins. Only 10.0% of the test proteins keep a full-length training
  homolog, against 83.2% on the standard split.
- **EnzymeForge** is a multimodal EC-number classifier (ESM-2 embeddings, structure,
  cofactor context and a predicted active-site feature) with an optional autoregressive
  hierarchical output head. It is studied here as a set of ablations, not presented as a
  new state of the art.

## What the paper reports

Accuracy at EC level 1 (first digit), mean ± SD over training runs. CLEAN was trained four
times per split (its default seed 1234 and seeds 1, 2, 3); EnzymeForge three times (seeds
42, 43, 44).

| Split | CLEAN (retrained) | Best EnzymeForge configuration |
|---|---|---|
| Standard, 541 test proteins | .951 ± .008 | .972 ± .007 (EF + G + AR + FA) |
| MechSplit, 6,309 test proteins | .372 ± .041 | .481 ± .021 (EF + AR + FA(sc)) |

- On MechSplit the best configuration exceeds CLEAN's four-run mean at level 1 by 10.84
  percentage points (95% interval 2.15 to 19.53), and four configurations with the
  autoregressive head exceed it at level 2. These intervals are **not corrected** for the 66
  comparisons made, and the configurations were **selected on the test set**. The paper does
  not claim superiority over CLEAN.
- On the standard split no configuration is separable from CLEAN.
- Among the components, only the autoregressive head gives a resolved gain (+6.65 points at
  level 2). No resolved benefit was found for the structure or cofactor inputs.
- Exact-match EC accuracy on MechSplit is near zero for every method by construction, so
  only the hierarchical levels are informative there.

Full tables are in the manuscript. The result files behind them are listed in
[`reports/ARTIFACTS.md`](reports/ARTIFACTS.md); the CLEAN four-run files are in
[`reports/clean_baseline/`](reports/clean_baseline/).

## Requirements

- Linux, Python 3.10 or later.
- For evaluation from checkpoints: one GPU with at least 16 GB of memory, about 18 GB of free
  disk for staging the downloads, and the `zstd` command.
- For the unit tests and for inspecting result files: no GPU and no download.

## Install

```bash
git clone https://github.com/HySonLab/EnzymeML.git
cd EnzymeML
git checkout v1.0.2-bmc              # the state the manuscript describes
pip install -e ".[dev,forgeas]"    # or: uv pip install -e ".[dev,forgeas]"
```

Continuous integration installs the same extras on Python 3.10 with `torch==2.2.0`
(`.github/workflows/ci.yml`).

The tag `v1.0.2-bmc` marks the state of the repository the manuscript describes. The default
branch carries the same content plus anything added since.

## Reproducing the results

There are three levels, from cheapest to most expensive.

### Level 1: no download, no GPU (minutes)

```bash
# Check every number the manuscript states against the committed result files
python scripts/verify_paper_tables.py

# Unit tests (CPU)
pytest -q -m "not gpu and not slow"

# CLEAN: per-run metrics for all four runs on each split
python - <<'PY'
import json, glob, statistics as st
for split in ("standard", "mechsplit"):
    files = [f"reports/clean_baseline/clean_{split}_trained_results.json"] + sorted(
        glob.glob(f"reports/clean_baseline/retrains/clean_{split}_seed*_results.json"))
    runs = [json.load(open(f)) for f in files]
    for k in ("acc_L1", "acc_L2", "acc_L3"):
        v = [r[k] for r in runs]
        print(f"{split:9s} {k}: mean {st.mean(v):.3f}  SD {st.stdev(v):.3f}  runs {[round(x, 3) for x in v]}")
PY
```

The second command prints the CLEAN rows of Tables 1 and 2 (for example `mechsplit acc_L1:
mean 0.372 SD 0.041`). The intervals against CLEAN are in
`reports/clean_baseline/retrains/combined_interval_clean4_{mechsplit,standard}.csv`, and the
other intervals in `reports/jbhi_revision/combined_interval_results.csv`.

### Level 2: evaluation from the released checkpoints (about 30 minutes on one A100)

```bash
# 1. Download the data deposit and verify its SHA-256 checksums
bash scripts/download_data.sh --no-graphec        # about 16 GB
#    Without --no-graphec it also fetches 747 MB for the GraphEC baseline, which is
#    not in the manuscript's tables (Additional file 1, Section S8).
#    --minimal   fetch only the processed dataset and checkpoints (about 4.4 GB);
#                checkpoint evaluation will not run without the evaluation features

# 2. Check the MechSplit artifact against the properties the paper states
python scripts/validate_mechsplit_artifact.py

# 3. Re-evaluate the checkpoints and print the tables
bash scripts/reproduce_tables.sh --table 1     # Table 1, standard split
bash scripts/reproduce_tables.sh --table 2     # Table 2, MechSplit
bash scripts/reproduce_tables.sh --table 3     # Table 3, component isolation

# 4. Optional: regenerate the per-protein prediction files used by the interval scripts
python scripts/recompute_ground_truth.py --split both
```

The deposit is at <https://doi.org/10.5281/zenodo.22809900>. It holds the processed dataset
files, every trained checkpoint, and the ESM-2 and ForgeAS features for the 6,799 held-out
test proteins.

Two things to know when comparing the output with the manuscript:

- `reproduce_tables.sh` prints the CLEAN row from the **first** CLEAN run only (.950 on the
  standard split, .411 on MechSplit). The manuscript reports the mean of four runs; use the
  Level 1 command for those.
- The Table 1 run also evaluates GraphEC. It is not in the manuscript's tables (Additional
  file 1, Section S8 explains why), and with `--no-graphec` its data is absent, so that step
  prints a skip line and the rest of Table 1 continues. The code and its earlier results stay
  in the repository as the record of an excluded comparison.
- The three-seed means and standard deviations are in `reports/ground_truth/SUMMARY.md`.
- `reproduce_tables.sh --table 4` belongs to an earlier draft (a convergent-evolution table
  that is not in the manuscript) and its inputs are not in the repository.

### Level 3: retraining (hours to days)

```bash
# EnzymeForge ablation sweep (about 8 hours per split on one A100)
bash scripts/run_v2_sweep.sh start
bash scripts/run_v2_sweep.sh status
```

Retraining EnzymeForge from scratch needs per-residue ESM-2 embeddings for the roughly 74,000
training proteins (about 138 GiB). They are **not** in the Zenodo deposit; they are a
deterministic forward pass of the public ESM-2 650M model over sequences in the processed
dataset. The ForgeAS feature cache for training proteins is also not deposited, and its
Monte-Carlo-dropout extraction was not seeded, so a regenerated cache will not be
bit-identical to the one used in the paper.

```bash
# CLEAN retrains (one run: under 2 hours on MechSplit, about 5.5 hours on the standard split,
# measured on a Tesla P100). CLEAN must be cloned next to this repository, as ../CLEAN.
python scripts/train_clean_mechsplit.py --device cuda:0 --epochs 2000 --seed 1
python scripts/train_clean_standard.py  --device cuda:0 --epochs 2000 --seed 1

# Intervals against CLEAN with CLEAN as four runs
python scripts/clean_retrain_intervals.py --split both --extra-seeds seq_only_ar=42,43,44,45
python scripts/clean4_followups.py knn
python scripts/clean4_followups.py homology
```

Notes on the CLEAN steps:

- With `--seed`, results go to `reports/clean_baseline/retrains/` under seed-named files and
  nothing existing is overwritten. Without `--seed`, the scripts run CLEAN's default seed
  (1234), which is the first run.
- `scripts/sbatch_clean_retrain.sbatch` is the SLURM wrapper that was used; its `PROJ` and
  `PY` paths are specific to the authors' cluster and must be edited.
- The interval scripts need the per-protein prediction files from step 4 of Level 2, plus
  `reports/ground_truth/<split>/clean_pred.npz` for the first CLEAN run. Build that file with
  `python scripts/extract_clean_predictions.py --split both`; it reads the first run's
  inference output from `reports/clean_baseline/first_run/` (or from a CLEAN checkout at
  `../CLEAN/app/results/` if present) and checks it against that run's results file before
  writing. The outputs of the three seeded retrains are in `reports/clean_baseline/retrains/`.

## Checking the manuscript's numbers against the result files

```bash
python scripts/verify_paper_tables.py            # the submitted manuscript, paper_bmc/
python scripts/verify_paper_tables.py --verbose  # list every check
```

This needs no download and no GPU. It re-derives the numbers the manuscript states (table
cells, intervals, counts and quoted figures) from the committed result files and exits with
an error if any differ. For CLEAN it uses all four training runs: the first run in
`reports/clean_baseline/` and the seeded retrains in `reports/clean_baseline/retrains/`.

The output ends with three short lists so that nothing is dropped silently: checks skipped
because their evidence is not in a plain checkout (for example files that come with the data
deposit), numbers the manuscript states in a different part than an earlier layout did, and
claims of the earlier layout that this manuscript does not make.

`--paper paper` checks the earlier manuscript layout in [`paper/`](paper/), which reports
CLEAN as a single run and is superseded; `paper_bmc/CONVERSION_NOTES.md` lists every
difference between the two.

## Architecture

Four **per-residue** streams, each projected to 256-d and LayerNorm'd, then gate-fused.
Pooling happens once, after fusion — not per branch.

```
  Sequence              Structure            Cofactor           Active site
  ESM-2 650M (frozen)   AlphaFold DB         AlphaFill          ForgeAS (cached)
  [B, L, 1280]          [B, L, 5, 3]         [B, L, 21]         [B, L, 130]
       |                     |                    |                   |
  Linear(1280,256)      reshape -> [B,L,15]   Linear(21,256)     cols 0:2  -> Linear(2,256)
       |                 Linear(15,256)           |              cols 2:130-> Linear(128,256)
       |                 GearNet (1 step)         |                   (summed)
  LayerNorm             LayerNorm             LayerNorm          LayerNorm
       |                     |                    |                   |
       +---------------------+----------+---------+-------------------+
                                        |
                    BridgeNetQuadGated  —  gated fusion
             concat -> Linear(1024,256) -> ReLU -> Linear(256,4)
             -> softmax over the 4 branches -> gate-weighted sum
             -> Linear + ReLU + Dropout -> LayerNorm      [B, L, 256]
                                        |
                       CrossAttentionBlock (4 heads, 256-d)
                                        |
                          AttentionPooling  ->  [B, 256]
                                        |
                         +--------------+--------------+
                   Flat classifier                 AR EC head
                   256 -> 5,106 EC                 L1 -> L2 -> L3 -> L4
                         |                              |
                   Focal loss                     Hierarchical loss
```

**Both PLM uses are the same frozen ESM-2 650M at 1,280-d** — the sequence stream reads cached
`esm2_650m_pt` embeddings, and ForgeAS's own encoder is ESM-2 650M as well
(`new_enzyme_function_prediction/features/forgeas/model.py:77`). No ProtTrans model is used
anywhere in the reported results. `enzymeforge_v2/model.py` accepts other `input_dim` values,
but every published checkpoint has `input_dim = 1280`.

**Gated fusion is not cross-attention.** `BridgeNetQuadGated`
(`enzymeforge_v2/bridgenet_quad.py:92`) concatenates the branches, passes them through
`Linear -> ReLU -> Linear`, softmaxes over the branch axis and takes a weighted sum. It has no
query/key/value projections. The single `CrossAttentionBlock` acts *after* fusion, over the
already-fused sequence; ForgeAS separately uses dual cross-attention inside its own encoder.

**Component abbreviations** (used in tables):
- **EF** — EnzymeForge baseline (3 streams: sequence + structure + cofactor)
- **+ G** — Gated fusion (4-way softmax gate over branches)
- **+ FA** — ForgeAS active-site features (4th modality); FA(sc) = scalar-only variant
- **+ AR** — Autoregressive EC head (L1→L2→L3→L4 sequential prediction)

> The shipped ForgeAS feature cache is **uncalibrated**: column 0 is the raw MC-dropout mean
> catalytic probability (`data/generated/forgeas_features/extraction_manifest.json` records
> `calibrator_fitted: false`). Only the leakage-control caches are calibrated. See
> `data/generated/forgeas_features/cache_provenance.json`.

## Project Structure

```
enzymeforge/                          # v1 core
├── models/                           # EnzymeForgePredictor, GearNet, BridgeNet
├── train/                            # Training loop, data_loader, losses
├── evaluate/                         # evaluate.py
├── configs/                          # YAML configs
└── utils/                            # Adjacency matrices, alignment

enzymeforge_v2/                       # v2 integration layer
├── model.py                          # EnzymeForgeV2Predictor (4-modality)
├── train.py                          # V2Trainer with val/early-stop
├── data_loader.py                    # V2Dataset (extends v1 + ForgeAS)
├── bridgenet_quad.py                 # 4-way gated fusion
├── ec_tree.py                        # EC tree for AR head
└── ablation/                         # Sweep infrastructure

new_enzyme_function_prediction/       # ForgeAS active-site predictor
└── features/forgeas/
    ├── model.py                      # Frozen ESM-2 650M + GAT + dual cross-attention
    ├── pretrain.py                   # Pretraining loop
    ├── extract.py                    # Feature extraction ([L, 130] cache)
    └── calibration.py                # Isotonic calibration (NOT applied to the shipped cache)

baselines/                            # External baseline evaluations
├── run_graphec_eval.py               # GraphEC evaluation
├── run_clean_mechsplit.py            # CLEAN retrained on MechSplit
├── generate_graphec_features.py      # ESMFold + DSSP feature generation
├── fair_comparison.py                # All methods on same proteins
└── GraphEC/                          # Vendored GraphEC (download separately)

scripts/
├── download_data.sh                  # Download all data artifacts
├── reproduce_tables.sh               # Re-evaluate checkpoints and print Tables 1-3
├── run_v2_sweep.sh                   # Launch/manage ablation sweep
├── recompute_ground_truth.py         # Re-derive reports/ground_truth/ from checkpoints
├── verify_paper_tables.py            # Check the manuscript's numbers against the result files
├── validate_mechsplit_artifact.py    # Check mechsplit.pkl against the paper's claims
├── train_clean_{mechsplit,standard}.py   # Retrain CLEAN on a split (optional --seed)
├── clean_retrain_intervals.py        # Intervals against CLEAN as four runs
├── clean4_followups.py               # kNN and homology-matched follow-ups for CLEAN
└── combined_interval.py              # Class-resampling plus run-to-run interval

reports/
├── ground_truth/                     # Per-seed evaluation artifacts + SUMMARY.md
├── clean_baseline/                   # CLEAN results: first run, and retrains/ (seeds 1-3)
├── jbhi_revision/                    # Interval tables, kNN and BLAST baselines, controls
├── audits/                           # Paper–code audit history (5 rounds) + README
└── ARTIFACTS.md                      # Which artifact backs which table

paper_bmc/                            # Submitted manuscript (BMC Bioinformatics)
├── main.tex, sections/               # Manuscript
├── supplementary.tex                 # Additional file 1
└── CONVERSION_NOTES.md               # Every change from paper/

paper/                                # Earlier manuscript layout (superseded)
├── figures/                          # Figures
└── scripts/                          # Figure generation scripts
```

## Correction history

This manuscript has been through five rounds of paper-vs-code auditing, plus two later passes.
Every round's report — including the claims that were **withdrawn** rather than fixed — is in
[`reports/audits/`](reports/audits/).

## External Dependencies

| Dependency | Purpose | How to obtain |
|---|---|---|
| [CLEAN](https://github.com/tttianhao/CLEAN) | Baseline comparison | Clone next to this repository, as `../CLEAN` |
| [GraphEC](https://github.com/biomed-AI/GraphEC) | Not part of the paper's comparisons (see Additional file 1, S8) | `git clone` into `baselines/GraphEC/` (mirror: [YidongSong/GraphEC](https://github.com/YidongSong/GraphEC)) |
| [M-CSA](https://www.ebi.ac.uk/thornton-srv/m-csa/) | MechSplit mechanism annotations | Downloaded by data pipeline |
| [AlphaFill](https://alphafill.eu/) | Cofactor features | Downloaded by data pipeline |
| [AlphaFold DB](https://alphafold.ebi.ac.uk/) | Protein structures | Downloaded by data pipeline |

## Training and evaluation commands

```bash
# Full ablation sweep (standard split on cuda:0, MechSplit on cuda:1)
bash scripts/run_v2_sweep.sh start
bash scripts/run_v2_sweep.sh status    # check progress
bash scripts/run_v2_sweep.sh results   # print metrics table

# Re-run inference for every released checkpoint and rewrite reports/ground_truth/
python scripts/recompute_ground_truth.py --split both

# Tests and lint
pytest -q -m "not gpu and not slow"
ruff check .
```

The YAML files under `enzymeforge/configs/` belong to the v1 pipeline and expect a different
embedding cache (ESM-C, 1152-d) that is not released; they are not needed for any result in
the manuscript (see `reports/RELEASE_NOTES.md`).

## Citation

The manuscript is under submission. Until it is published, please cite the repository and
the data deposit as well as the preprint:

```bibtex
@misc{le2026enzymeforge,
  title  = {EnzymeForge: Enzyme Function Prediction Under Entry-Disjoint Evaluation},
  author = {{Han Le Hoang Ngoc} and {Hieu Nguyen Van} and {Truong-Son Hy}},
  year   = {2026},
  note   = {Manuscript submitted for publication. Code: https://github.com/HySonLab/EnzymeML.
            Data: https://doi.org/10.5281/zenodo.22809900}
}
```

```bibtex
@misc{ngoc2026enzymeforgeenzymefunctionprediction,
      title={EnzymeForge: Enzyme Function Prediction Under Entry-Disjoint Evaluation}, 
      author={Han Le Hoang Ngoc and Hieu Nguyen Van and Truong-Son Hy},
      year={2026},
      eprint={2612.28687},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.28687}, 
}
```

## License

The MIT License (see [`LICENSE`](LICENSE)) covers the source code, scripts and
result files.

It does not cover the manuscript text and figures under [`paper/`](paper/) and
[`paper_bmc/`](paper_bmc/), which are © 2026 Han Le Hoang Ngoc, Hieu Nguyen Van
and Truong-Son Hy, all rights reserved. They are included so that
`scripts/verify_paper_tables.py` can check the reported numbers against the
result files, not for redistribution.

The data deposit on Zenodo is CC BY 4.0.
