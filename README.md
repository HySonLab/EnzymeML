# EnzymeForge

**Mechanism-grounded evaluation and active-site-aware multimodal fusion for enzyme function prediction.**

EnzymeForge predicts Enzyme Commission (EC) numbers from protein sequences, 3D structures, cofactor features, and active-site predictions using a 4-modality architecture with gated cross-attention fusion.

## Key Contributions

1. **MechSplit Benchmark** — mechanism-clustered evaluation built from 1,003 M-CSA entries expanded to 34,644 enzymes, partitioned by catalytic mechanism so 256 of 293 test EC classes are entirely unseen in training (the remaining 37 recur only under distinct mechanism clusters), exposing a 54 pp drop in CLEAN's L1 accuracy
2. **Cofactor-Aware Encoding** — AlphaFill-derived cofactor descriptors as an explicit modality, yielding the largest gains on cofactor-dependent enzyme classes
3. **ForgeAS Active-Site Predictor** — a fourth-modality predictor combining frozen ESM-2, a geometric GNN, and EC-contrastive pretraining to produce per-residue catalytic features
4. **BridgeNetQuad Fusion** — 4-way gated cross-attention that learns per-sample modality importance

## Results

| Benchmark | Model | Key Metric | Value |
|---|---|---|---|
| Standard (541 test, 5106 EC) | EF + G + FA | Accuracy | **0.527** |
| Standard | EF + G + AR | Macro F1 | **0.500** |
| MechSplit (6309 test, 0% overlap) | EF + AR + FA(sc) | acc_L1 | **0.484** |
| MechSplit | EF + AR + FA(sc) | f1_L1 | **0.455** |

Baselines on same test sets: CLEAN acc=0.490/acc_L1=0.411, GraphEC acc=0.320.

## Quick Start

```bash
# Install
git clone https://github.com/hanlehngoc080601/EnzymeForge.git
cd EnzymeForge
uv pip install -e ".[dev]"

# Download data and checkpoints
bash scripts/download_data.sh --checkpoints

# Reproduce all paper tables (~30 min on A100)
bash scripts/reproduce_tables.sh

# Or retrain from scratch (~14 hours on A100)
bash scripts/run_v2_sweep.sh start
```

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

```
  ProtTrans          AlphaFold DB        AlphaFill          ESM-2 (frozen)
  [B, L, 1024]       [B, L, 5, 3]       [B, 21]            [B, L, 1280]
       |                  |                  |                    |
  Linear + LN       GearNet (1 layer)   MLP + LN           GNN + X-Attn
  [B, L, 256]        [B, L, 256]        [B, 256]           [B, L, 130]
       |                  |                  |                    |
  LayerNorm + Pool   LayerNorm + Pool   LayerNorm + Pool   LayerNorm + Pool
       |                  |                  |                    |
       +----------+-------+---------+--------+--- ForgeAS (4th modality)
                  |
         BridgeNetQuad (4-way gated cross-attention)
                  |
         CrossAttentionBlock (4 heads, 256d)
                  |
         AttentionPooling → [B, 256]
                  |
         ┌───────┴───────┐
    Flat Classifier    AR EC Head
    256 → 5,106 EC     L1→L2→L3→L4
         |                  |
    Focal Loss      Hierarchical Loss
```

**Component abbreviations** (used in tables):
- **EF** — EnzymeForge baseline (3-stream: sequence + structure + cofactor)
- **+ G** — Gated fusion (learned per-modality gates α_i ∈ [0,1])
- **+ FA** — ForgeAS active-site features (4th modality); FA(sc) = scalar-only variant
- **+ AR** — Autoregressive EC head (L1→L2→L3→L4 sequential prediction)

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
├── bridgenet_quad.py                 # 4-way BridgeNet with gating
├── ec_tree.py                        # EC tree for AR head
└── ablation/                         # Sweep infrastructure

new_enzyme_function_prediction/       # ForgeAS active-site predictor
└── features/forgeas/
    ├── model.py                      # Frozen ESM-2 + GNN + cross-attention
    ├── pretrain.py                   # Pretraining loop
    ├── extract.py                    # Feature extraction
    └── calibration.py                # Isotonic calibration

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
└── run_all.sh                        # Full pipeline

paper/                                # Manuscript (Bioinformatics format)
├── main.tex                          # Main manuscript (7 pages)
├── supplementary.tex                 # Supplementary (8 pages)
├── references.bib                    # 28 references
├── figures/                          # Publication figures
└── scripts/                          # Figure generation scripts
```

## External Dependencies

| Dependency | Purpose | How to obtain |
|---|---|---|
| [CLEAN](https://github.com/tttianhao/CLEAN) | Baseline comparison | Clone separately |
| [GraphEC](https://github.com/lyjps/GraphEC) | Baseline comparison | `git clone` into `baselines/GraphEC/` |
| [M-CSA v5.0](https://www.ebi.ac.uk/thornton-srv/m-csa/) | MechSplit mechanism annotations | Downloaded by data pipeline |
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
