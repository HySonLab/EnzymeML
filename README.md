# EnzymeForge

**Mechanism-grounded evaluation and active-site-aware multimodal fusion for enzyme function prediction.**

EnzymeForge predicts Enzyme Commission (EC) numbers from protein sequences, 3D structures,
cofactor descriptors, and predicted active sites, fusing four per-residue streams with a
learned **gated fusion** layer.

## Key Contributions

1. **MechSplit benchmark** — out-of-distribution evaluation built from 1,002 M-CSA mechanism
   entries expanded to 34,644 enzymes, partitioned by M-CSA entry so that 256 of the 293 test
   EC classes are entirely unseen in training and only 37 recur (5.9% of test proteins). It
   exposes a large drop in CLEAN's L1 accuracy relative to the standard split.
2. **Cofactor-aware encoding** — AlphaFill-derived per-residue cofactor descriptors as an
   explicit modality. *Contribution unresolved:* the controlled MechSplit pair
   (`ar_scalar_forgeas_nocofactor` vs `ar_scalar_forgeas`, seeds 42–44,
   `enzymeforge_v2/ablation/rows.py`) has been run and moves acc_L1 by +3.37 pp, 1.10
   pooled SD — inside the noise band, and the 480 test proteins with no cofactor
   descriptor gain at least as much (+5.62 pp) as the 5,829 that have one (+3.19 pp), so
   the signal does not localise where cofactor information could act. Reduced in
   `reports/cofactor_delta.csv` and `reports/cofactor_stratified.csv`. The standard-split
   pair (`gated_ar_forgeas_nocofactor`) ships disabled and has not been run.
3. **ForgeAS active-site predictor** — a fourth modality combining a frozen ESM-2 650M, a
   geometric GNN and EC-contrastive pretraining to produce per-residue catalytic features.
4. **BridgeNetQuad gated fusion** — a 4-way softmax gate that learns per-sample, per-residue
   modality importance.

## Results

Three seeds (**42, 43, 44**), mean ± std, re-derived from the saved checkpoints by
`scripts/recompute_ground_truth.py` into `reports/ground_truth/`. **Macro F1 is scikit-learn's
default macro average — over the union of classes present in `y_true` or `y_pred`** — for every
method in both tables, so the columns are directly comparable. (A targets-only average, over
`y_true` alone, scores every method several points higher and is reported separately as
"lenient" in `reports/ground_truth/SUMMARY.md`; it is not used here.) Baselines are single
runs, so they carry no ± term.

### Standard split — 541 test proteins, 5,106 EC classes

| Model | Acc | Macro F1 | AUROC | acc<sub>L1</sub> | f1<sub>L1</sub> |
|---|---|---|---|---|---|
| CLEAN (retrained) | .490 | **.332** | — | .950 | .950 |
| GraphEC (5-fold, full pipeline incl. label diffusion) | .366 | .264 | **.950** | .804 | .839 |
| **EF + G + AR + FA** (ours) | **.511** ± .015 | .329 ± .009 | .933 ± .006 | **.972** ± .007 | **.974** ± .011 |

EnzymeForge leads on **accuracy** (.511 vs .490) and on **hierarchical L1** (acc<sub>L1</sub>
.972 vs .950, f1<sub>L1</sub> .974 vs .950). **We claim no macro-F1 advantage over CLEAN on
this split**: .329 ± .009 against .332 is a tie at best, and the accuracy and acc<sub>L1</sub>
gaps do not reach significance on the 541 shared proteins (smallest Holm-corrected *p* = 0.11).
The standard split is where we claim parity, not a win.

### MechSplit — 6,309 test proteins, mechanism-disjoint

| Model | acc<sub>L1</sub> | acc<sub>L2</sub> | acc<sub>L3</sub> | f1<sub>L1</sub> | f1<sub>L2</sub> | f1<sub>L3</sub> |
|---|---|---|---|---|---|---|
| CLEAN (retrained) | .411 | .202 | .108 | .350 | .085 | .038 |
| **EF + AR + FA(sc)** (ours) | **.481** ± .021 | **.274** ± .015 | **.135** ± .021 | **.428** ± .034 | **.109** ± .014 | **.042** ± .006 |

This is the comparative claim the paper rests on: under mechanism-disjoint evaluation
EnzymeForge is **+7.0 pp** acc<sub>L1</sub> and **+7.8 pp** f1<sub>L1</sub> over CLEAN.
Exact-match accuracy is near zero for every method here by construction — 256 of 293 test EC
classes never appear in training — so only the hierarchical levels are informative.

Full per-row tables for every ablation, both splits and all three seeds:
`reports/ground_truth/SUMMARY.md`. Every number in the paper is re-derived from these
artifacts by `scripts/verify_paper_tables.py`, which fails the commit if a table cell drifts.

## Quick Start

```bash
# Install
git clone https://github.com/HySonLab/EnzymeML.git
cd EnzymeML
uv pip install -e ".[dev]"

# Download data and checkpoints
bash scripts/download_data.sh --checkpoints

# Reproduce all paper tables (~30 min on A100)
bash scripts/reproduce_tables.sh

# Or retrain from scratch (~14 hours on A100)
bash scripts/run_v2_sweep.sh start
```

> **Note.** The data release URL in `scripts/download_data.sh` is still a placeholder
> (`zenodo.org/records/XXXXXXX`) — no deposition has been created yet. See
> `audit3_release_checklist.md` for exactly what has to be uploaded.

## Reproducing Paper Results

### Option A: From checkpoints (evaluation only, ~30 min)

```bash
# 1. Download processed data + pretrained checkpoints (~7GB)
bash scripts/download_data.sh --checkpoints

# 2. Reproduce Tables 1-4
bash scripts/reproduce_tables.sh

# 3. Reproduce a specific table
bash scripts/reproduce_tables.sh --table 1
bash scripts/reproduce_tables.sh --table 2
```

### Option B: From scratch (full training, ~14 hours)

```bash
# 1. Download raw/processed data (~5GB, no checkpoints)
bash scripts/download_data.sh

# 2. Pretrain ForgeAS active-site predictor (~3 hours)
python -m new_enzyme_function_prediction.features.forgeas.pretrain \
  --epochs 30 --device cuda:0

# 3. Extract ForgeAS features (~1 hour)
python -m new_enzyme_function_prediction.features.forgeas.extract \
  --checkpoint data/generated/forgeas_training/best.pt \
  --output-dir data/generated/forgeas_features/

# 4. Run the full ablation sweep (~8 hours per split)
bash scripts/run_v2_sweep.sh start

# 5. Verify results match paper
bash scripts/reproduce_tables.sh
```

### Option C: Evaluate baselines only

```bash
# GraphEC (requires baselines/GraphEC/ — see below)
python baselines/run_graphec_eval.py --split standard --gpu 0

# CLEAN (requires separate CLEAN installation)
python baselines/run_clean_mechsplit.py

# Fair comparison (all methods on same proteins)
python baselines/fair_comparison.py --split standard --gpu 0
```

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
├── reproduce_tables.sh               # Reproduce paper Tables 1-4
├── run_v2_sweep.sh                   # Launch/manage ablation sweep
├── recompute_ground_truth.py         # Re-derive reports/ground_truth/ from checkpoints
├── verify_paper_tables.py            # Re-derive every paper number; pre-commit gate
├── validate_mechsplit_artifact.py    # Check mechsplit.pkl against the paper's claims
└── run_all.sh                        # Full pipeline

reports/
├── ground_truth/                     # Per-seed evaluation artifacts + SUMMARY.md
├── audits/                           # Paper–code audit history (5 rounds) + README
└── ARTIFACTS.md                      # Which artifact backs which table

paper/                                # Manuscript (Bioinformatics format)
├── main.tex                          # Main manuscript
├── supplementary.tex                 # Supplementary
├── references.bib                    # 37 references
├── figures/                          # Publication figures
└── scripts/                          # Figure generation scripts
```

## Correction history

This manuscript has been through five rounds of paper-vs-code auditing, plus two later passes.
Every round's report — including the claims that were **withdrawn** rather than fixed — is in
[`reports/audits/`](reports/audits/).

## External Dependencies

| Dependency | Purpose | How to obtain |
|---|---|---|
| [CLEAN](https://github.com/tttianhao/CLEAN) | Baseline comparison | Clone separately |
| [GraphEC](https://github.com/biomed-AI/GraphEC) | Baseline comparison | `git clone` into `baselines/GraphEC/` (mirror: [YidongSong/GraphEC](https://github.com/YidongSong/GraphEC)) |
| [M-CSA](https://www.ebi.ac.uk/thornton-srv/m-csa/) | MechSplit mechanism annotations | Downloaded by data pipeline |
| [AlphaFill](https://alphafill.eu/) | Cofactor features | Downloaded by data pipeline |
| [AlphaFold DB](https://alphafold.ebi.ac.uk/) | Protein structures | Downloaded by data pipeline |

## Training

```bash
# Single variant
python -m enzymeforge_v2.train \
  --config enzymeforge/configs/active_site_mask.yaml \
  --use-active-site --device cuda:0

# Full ablation sweep (standard → cuda:0, mechsplit → cuda:1)
bash scripts/run_v2_sweep.sh start
bash scripts/run_v2_sweep.sh status    # check progress
bash scripts/run_v2_sweep.sh results   # print metrics table
```

## Evaluation

```bash
# Evaluate a checkpoint
python enzymeforge/evaluate/evaluate.py \
  --checkpoint reports/ablation_sweep_standard/gated_forgeas/checkpoint.pt \
  --split standard

# Re-derive every paper number from reports/ground_truth/
python scripts/verify_paper_tables.py

# Run tests
pytest -q -m "not gpu and not slow"

# Lint
ruff check .
```

## Citation

If you use EnzymeForge or MechSplit in your work, please cite:

```bibtex
@article{le2026enzymeforge,
  title={EnzymeForge: Mechanism-grounded evaluation and active-site-aware
         multimodal fusion for enzyme function prediction},
  author={Le, Han Hoang Ngoc and Nguyen, Hieu Van and Hy Truong, Son},
  journal={Bioinformatics},
  year={2026}
}
```

## License

[To be added]
