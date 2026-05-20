# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EnzymeForge is a cofactor-aware enzyme function prediction system that predicts EC (Enzyme Commission) numbers from protein sequences, 3D structures, and cofactor features.

**Key contributions:**
1. **MechSplit benchmark** — mechanism-clustered evaluation exposing 15-30% F1 drops in SOTA models
2. **Cofactor-aware encoding** from AlphaFill that halves the performance drop
3. **ForgeAS** (v2) — a unified active-site predictor (frozen ESM-2 650M + geometric GNN + EC triplet loss) fused as a 4th modality via BridgeNetQuad

**Current status (2026-05-17):** ForgeAS M1-M8 pipeline is complete. The v2 ablation sweep has 33 rows (0-32) across two splits. MechSplit sweep done (15+ rows); standard sweep done. External baselines (CLEAN, GraphEC) evaluated. Fair comparison (v2 vs GraphEC on identical 34K/276 proteins) complete — models roughly comparable. Branch: `forgeas/baselines-fair-comparison`.

**v2 baselines (sweep row 0 — `baseline_no_forgeas`):**
- Standard split (541 test samples, 5106 EC classes): macro F1 = 0.4404, acc = 0.4621, f1_L1 = 0.9309
- MechSplit (6309 test samples, 37 EC overlap out of 293 test ECs — split is by mechanism cluster, not EC): f1_L1 = 0.3585, f1_L2 = 0.1024, acc_L1 = 0.3842

**Fair comparison (276 shared test proteins, 34K train):**
- v2 `gated_ar_forgeas`: macro F1 = 0.524, acc = 0.471, AUROC = 0.936
- v2 `gated_forgeas`: macro F1 = 0.493, acc = 0.489, AUROC = 0.953
- GraphEC (pretrained): macro F1 = 0.355, acc = 0.326, AUROC = 0.946
- v2's advantage over GraphEC is from architecture, not data size

**External baselines:**
- CLEAN (standard, retrained): acc = 0.490, macro F1 = 0.332, f1_L1 = 0.950
- CLEAN (MechSplit, retrained): acc = 0.003, f1_L1 = 0.350
- GraphEC (MechSplit, retrained 5-fold): acc = 0.0, f1_L1 = 0.209

Note: prior v1 baselines (standard 0.78, mechsplit 0.52) were aspirational paper-plan targets, never measured on the full 5106-class problem. All v1 checkpoints trained on num_ec_classes=10 only.

## Common Commands

```bash
# Install (editable, with dev tools)
uv pip install -e ".[dev]"

# v1 Train
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split standard --variant enzymeforge --device cuda:0

# v2 Train (with ForgeAS active-site features)
python -m enzymeforge_v2.train \
  --config enzymeforge/configs/active_site_mask.yaml \
  --use-active-site --device cuda:0

# ForgeAS pretrain (M5)
python -m new_enzyme_function_prediction.features.forgeas.pretrain \
  --epochs 30 --device cuda:0

# ForgeAS extract (M6) — produce [L, 130] features per protein
python -m new_enzyme_function_prediction.features.forgeas.extract \
  --checkpoint data/generated/forgeas_training/best.pt \
  --output-dir data/generated/forgeas_features/

# Evaluate a checkpoint
python enzymeforge/evaluate/evaluate.py \
  --checkpoint checkpoints/enzymeforge/best.pt --split standard

# v2 Ablation sweep
bash scripts/run_v2_sweep.sh start    # launch (standard→cuda:0, mechsplit→cuda:1)
bash scripts/run_v2_sweep.sh status   # check progress
bash scripts/run_v2_sweep.sh results  # print metrics table
bash scripts/run_v2_sweep.sh stop     # kill running sweeps
bash scripts/run_v2_sweep.sh clean    # stop + delete all results/logs/checkpoints

# Lint / Tests (CI-equivalent)
ruff check .
pytest -q -m "not gpu and not slow"

# Run a single test file or test
pytest tests/test_model_forward.py -v
pytest tests/test_model_forward.py::test_forward_pass -v

# External baselines
python baselines/run_graphec_eval.py --split standard
python baselines/run_clean_mechsplit.py

# GraphEC retraining (MechSplit)
# Step 1: Generate features (ESMFold structures + DSSP, ProtTrans already done)
python baselines/generate_graphec_features.py --split mechsplit --mode train --gpu 1
# Step 2: Train 5-fold GraphEC on MechSplit
python baselines/train_graphec.py --split mechsplit --gpu 1

# Post-sweep analysis (run after sweep finishes)
python scripts/analysis_per_ec_breakdown.py \
  --sweep-dir reports/ablation_sweep_standard \
  --rows baseline_no_forgeas forgeas_full_frozen --split standard

python scripts/analysis_attention.py \
  --sweep-dir reports/ablation_sweep_standard \
  --row gated_forgeas --uniprot-ids P00698 P69905 P07477

python scripts/analysis_convergent_evolution.py \
  --output-dir reports/convergent_evolution/

# Full pipeline
bash scripts/run_all.sh
```

## Architecture

### v1: 3-modality
```
ESM-C/ProtTrans       3D Structure       AlphaFill Cofactors
[B, L, 1024/1152]     [B, L, 5, 3]       [B, L, 21]
      |                    |                    |
 embedding_proj      structure_proj       cofactor_proj
 [B, L, 256]         [B, L, 256]         [B, L, 256]
      |                    |                    |
      |               GearNet (message passing) |
      |               [B, L, 256]               |
      +----------+---------+-------------------+
                 |
        BridgeNet (3-way fusion)
        concat -> MLP -> [B, L, 256]
                 |
        CrossAttentionBlock -> EC Classifier -> Focal Loss
```

### v2: 4-modality (adds ForgeAS)
```
(v1 branches as above)          ForgeAS active-site features
                                [B, L, 130]
                                      |
                                forgeas_proj
                                [B, L, 256]
      +----------+---------+----------+
                 |
        BridgeNetQuad (4-way fusion)
        concat -> MLP -> [B, L, 256]
                 |
        CrossAttentionBlock -> EC Classifier -> Focal Loss
```

**Key modules:** GearNet (message passing on CA-CA graphs), BridgeNet/BridgeNetQuad (concat or gated fusion, `return_gates` for interpretability), CrossAttentionBlock (transformer encoder), AttentionPooling (`return_attention` for residue importance), ForgeAS (frozen ESM-2 + geometric GNN + triplet loss + MC-dropout + isotonic calibration), Focal Loss.

## Code Layout

```
enzymeforge/                          # v1 core
├── models/                           # EnzymeForgePredictor, GearNet, BridgeNet, components
├── train/                            # Training loop, data_loader_ec, losses (focal/supcon/mechcon/edl)
├── evaluate/                         # evaluate.py, statistics.py
├── configs/                          # 16 YAML configs (base + ablation variants)
├── data/                             # Data download/extraction helpers
└── utils/                            # Adjacency matrices, alignment

enzymeforge_v2/                       # v2 integration layer
├── model.py                          # EnzymeForgeV2Predictor (4-modality, return_attention support)
├── train.py                          # V2TrainingConfig, V2Trainer, seed_everything, CLI with val/early-stop
├── data_loader.py                    # V2Record, V2Dataset (extends v1 + ForgeAS features, sparsity logging)
├── bridgenet_quad.py                 # N-branch BridgeNet for 4+ modalities (return_gates support)
├── ec_tree.py                        # EC tree for AR head + hierarchical metrics
├── ablation/                         # Sweep infrastructure (run_sweep, rows, aggregate, ids/)
└── tests/                            # 9 test modules (checkpoint, integration, split integrity, etc.)

new_enzyme_function_prediction/       # ForgeAS active-site predictor
└── features/forgeas/
    ├── model.py                      # Frozen ESM + GNN + cross-attention + 4 heads
    ├── pretrain.py                   # M5: virtual-batch training loop
    ├── extract.py                    # M6: feature extraction + isotonic calibration
    ├── graph.py                      # Protein graph (RBF distances, local frames)
    ├── data.py                       # M-CSA/UniProt labels, leakage-filtered splits
    ├── losses.py                     # Triplet margin, MC-dropout, MLM regularizer
    ├── calibration.py                # Isotonic calibration for per-residue confidence
    └── tests/                        # 8 test modules (258 tests)

scripts/                              # run_all.sh, run_v2_sweep.sh, tier runners, analysis scripts
├── analysis_per_ec_breakdown.py      # Per-EC F1 heatmap by L1/L2 class × ablation row
├── analysis_attention.py             # Attention/gating weight extraction + visualization
├── analysis_convergent_evolution.py  # Find same-EC-different-fold convergent evolution cases
├── analysis_forgeas_residue_auc.py   # Per-residue AUC for ForgeAS active-site predictions
baselines/                            # External baseline evaluations
├── run_graphec_eval.py               # GraphEC evaluation on our test set
├── run_clean_mechsplit.py            # CLEAN baseline retrained on MechSplit
├── generate_graphec_features.py      # DSSP + ESMFold feature generation for GraphEC
├── train_graphec.py                  # GraphEC retraining on custom splits (5-fold)
├── fair_comparison.py                # Fair comparison: v2 vs GraphEC on same proteins
├── cofactor_lookup_baseline.py       # Cofactor lookup baseline
└── GraphEC/                          # Vendored GraphEC code (gitignored, too large)
tests/                                # 7 v1 test modules (conftest, dataset, features, losses, etc.)
notebooks/                            # 10 analysis notebooks (01-10, read-only reference)
autoresearch/                         # Autonomous optimization harness
new_enzyme_function_prediction/docs/  # Literature review, ForgeAS design, implementation directions
```

## v1 Training Variants

From `VARIANT_PRESETS` in `enzymeforge/models/enzymeforge.py`:
- `baseline` — no cofactor, concat fusion, 1-step GearNet (ESM-GearNet equivalent)
- `enzymeforge` — baseline + cofactor, cosine classifier
- `enzymeforge_v3_crossattn` — gated fusion + cross-attention
- `enzymeforge_v4` — sparse cofactor encoder + hierarchical EC head
- `seq_only` — sequence embeddings → classifier (ablation)
- `mechsplit_robust` — seq+cofactor 2-way gated fusion, no structure
- Append `_ar` to enable the autoregressive EC head

## Data Pipeline

**v1 processing** is notebook-driven (`enzymeforge_data_processing.ipynb`) with crash-resilient cells — each cell checks for an existing output pickle before reprocessing.

### Data paths

| Path | Purpose | Writable? |
|---|---|---|
| `data/raw/` | Downloaded raw inputs (CLEAN CSVs, AlphaFold PDBs, M-CSA, UniProt). Read-only. | No |
| `data/enzymeforge/processed/` | Legacy artifacts from data-prep notebook. Do not move. | Via notebook only |
| `data/generated/` | Reproducible intermediates: ForgeAS features/caches, ablation configs, test batches. Safe to delete. | Yes |

### Key artifacts

**v1** (in `data/enzymeforge/processed/`): `clean_records.pkl`, `ec_mapping.pkl`, `all_structures.pkl`, `all_cofactors.pkl`, `embeddings_pt/` (lazy per-file `.pt`), `ec_labels.pkl`, `enzymeforge_metadata.pkl`.

**ForgeAS** (in `data/generated/`): `forgeas_training/` (filtered FASTA + manifest + splits), `esm2_650m_pt/` (ESM-2 cache), `forgeas_features/` (6800+ `[L, 130]` `.pt` files, ~11GB), `esmfold_pdbs/` (predicted structures).

## Configuration

Main config: `enzymeforge/configs/enzymeforge_config.yaml`. Key settings:
- `sequence_encoder.type`: prot_trans (1024d) or esm-c (1152d)
- `model.embed_dim`: 256, `model.num_heads`: 4
- `model.use_cofactor`, `model.bridge_type` (concat/gated), `model.gearnet_steps`
- `train.batch_size`: 4, `train.lr`: 1e-4, `train.patience`: 12, `train.gradient_accumulation_steps`: 16
- `train.loss_type`: focal (also sigmoid_bce, supcon, mechcon, edl). Sigmoid BCE avoids 5106-way softmax dilution; EDL uses Dirichlet-based uncertainty.
- Scheduler: cosine with 3-epoch warmup, min_lr=1e-6

## Evaluation

Metrics: accuracy, macro F1, F1-max, top-k accuracy (k=1,3,5), AUROC.

Two benchmarks:
- **Standard Split** — CLEAN train vs NEW-392+Price-149 test
- **MechSplit** — mechanism-clustered 734 M-CSA enzymes expanded to 34,644 CLEAN entries. Train/test split by mechanism cluster, not EC — 37 ECs overlap across splits (5.9% of test proteins). Exact-match accuracy is near-zero because most test ECs are unseen; use hierarchical metrics or AR head.

## CI

GitHub Actions (`.github/workflows/ci.yml`): Python 3.10, `uv`, CPU-only torch. Runs `ruff check .` + `pytest -q -m "not gpu and not slow"`. Triggers on PRs and pushes to main.

---

## Agents & Skills

### Agents (`.claude/agents/`)

10 agents organized in a paper-to-production pipeline:

| Agent | Model | Writes? | Phase | Role |
|---|---|---|---|---|
| `bio-research` | sonnet | No | 1: Discover | Literature search from academic sources |
| `bio-analyst` | sonnet | No | 2: Analyze | Map papers → codebase, prioritize P0/P1/P2/P3 |
| `dataset-processor` | opus | **Yes** | 3: Data | Download, parse, transform, split, validate datasets |
| `research-implementer` | opus | **Yes** | 4: Implement | Translate paper methods into code |
| `research-code-reviewer` | opus | No | 5: Verify | Verify implementations vs. papers |
| `data-integrity-reviewer` | sonnet | No | 5: Verify | Data pipeline QC (leakage, shapes, masks) |
| `training-debugger` | sonnet | No | 6: Train | Triage NaN loss, OOM, hangs, slow epochs |
| `results-comparator` | sonnet | No | 7: Compare | Compare metrics against paper numbers |
| `experiment-analyst` | sonnet | No | 8: Iterate | Analyze sweep results, diagnose patterns, propose next experiments |
| `paper-writer` | opus | **Yes** | 9: Publish | Write publication-ready manuscripts with figures, stats, venue formatting |

**Handoff protocol:** bio-research → bio-analyst → (dataset-processor + research-implementer in parallel) → (research-code-reviewer + data-integrity-reviewer + /lint-fix in parallel) → /train-variant → /eval-checkpoint → (results-comparator + experiment-analyst in parallel) → experiment-analyst proposals → /new-experiment → loop back. After sweeps complete: `/write-paper` → paper-writer agent (orchestrates bio-research for Related Work + experiment-analyst for results).

### Skills (`.claude/commands/`)

| Skill | Role |
|---|---|
| `/research-evaluate` | Research, investigate, and evaluate a topic/paper/method for applicability to EnzymeForge |
| `/new-experiment` | Scaffold config + results dir + analysis script |
| `/new-analysis` | Create `scripts/analysis_<name>.py` with standard header |
| `/train-variant` | Train a specific variant on split + device |
| `/eval-checkpoint` | Evaluate checkpoint, render metrics table |
| `/run-tests` | Run pytest fast suite, report structured results |
| `/validate-data` | Run 5-point validation checklist on data artifacts (shapes, NaN, leakage) |
| `/diagnose-oom` | Triage OOM errors |
| `/lint-fix` | Ruff check/format on touched files only |
| `/run-pipeline` | Run full pipeline via `scripts/run_all.sh` |
| `/write-paper` | Write/revise a scientific paper for journal/conference submission |

---

## Tooling Preferences

- **Environment**: prefer `uv` (`uv venv`, `uv pip install -e ".[dev]"`). Fall back to `conda` only for GPU/CUDA toolchain. For GPU training, use `enzymeml_venv_3.10` conda env; tmux needs `conda run` (not `activate`).
- **Installable package**: run `uv pip install -e .` before editing code. Root `pyproject.toml` declares both `enzymeforge` and `enzymeforge_v2`.
- **numpy <2.0**: pinned for torch/rdkit/biopython compatibility. Do not upgrade.
- **Lint / format**: `ruff check .` and `ruff format <files>`. **Never run `ruff format .` or `ruff check --fix .` repo-wide** — only touch files you are actively editing.
- **Tests**: `pytest -q -m "not gpu and not slow"`. Test paths: `tests/`, `enzymeforge_v2/tests/`, `new_enzyme_function_prediction/features/forgeas/tests/`.
- **Pre-commit**: optional (`pre-commit install`).

## Workflow Etiquette

- **Plan-mode-first** for any change >50 LOC, any edit to `enzymeforge/models/` or `enzymeforge/train/`, or any data pipeline change.
- **`/clear` between unrelated tasks.**
- **Cheap sanity plots before trusting a new data read** — histogram/shape/dtype check first.
- **One experiment → one config YAML → one results dir → one analysis script.** Use `/new-experiment` to scaffold.
- **Never run linter `--fix` across the whole repo.**

### v2 Sweep Conventions

- **Always use `scripts/run_v2_sweep.sh`** to manage sweeps. Never call `python -m enzymeforge_v2.ablation.run_sweep` directly.
- **Fixed output layout**: `reports/ablation_sweep_{standard,mechsplit}/`, logs to `reports/sweep_{standard,mechsplit}.log`.
- **Before launching**: `bash scripts/run_v2_sweep.sh status`.
- **Before deleting**: `bash scripts/run_v2_sweep.sh clean` (stops first, then deletes).
- **GPU assignment**: standard → `cuda:0`, mechsplit → `cuda:1`. Override: `V2_GPU_STANDARD=1 V2_GPU_MECHSPLIT=0`.

## Pitfall Rules

Hard-won rules from past bugs. Violations have cost hours–days of GPU time or silent accuracy drops.

### Multimodal Fusion
- **Always LayerNorm per-branch before any fusion** (concat or gated). Heterogeneous modalities (probabilities vs embeddings) can have 75:1 magnitude ratios that poison learning.
- **Log feature coverage at dataset init.** If <90% of training samples have a modality, use per-sample modality dropout (p=0.10–0.20) — do NOT rely on zero-fill alone.
- **Split scalar and embedding subspaces** when a feature tensor mixes probabilities [0,1] and L2-normalized embeddings [±0.1]. Use separate projections, summed after.

### Numerical Stability
- **No AMP with Focal Loss** on long-tail (>1000 classes). Use float32 throughout.
- **Clamp logits to [-50, 50] before softmax.** Unbounded logits cause silent NaN.
- **Mask NaN coordinates before graph construction.** Use sentinel values (1e9 for distance, identity quaternion for rotation) and track a `valid_mask`.

### Training Loop
- **`seed_everything(seed)`** at startup: `random`, `numpy`, `torch`, `cuda`, `cudnn.deterministic`.
- **Every training CLI must have train/val split + early stopping.** No fixed-epoch training without validation.
- **Reset LR schedule when loading a checkpoint for a new experiment.** Validate `global_step < total_steps`.
- **Fit isotonic calibrator on val split** after pretraining; save `calibrator.pkl` alongside model.

### Data Pipeline
- **One canonical EC mapping source** (`ec_mapping.pkl`). Never derive EC→idx independently in different modules.
- **MMseqs2 leakage filter at 30% identity** before training. Commit manifest to git.
- **Labels (M-CSA, UniProt ACT_SITE) are for training supervision only** — never as inference input features.

### Evaluation
- **Use hierarchical metrics (acc_L1–L4, f1_L1–L3) on MechSplit.** Exact-match metrics are near-zero (only 37/293 test ECs overlap with train).
- **Specify the exact eval protocol** when reporting MechSplit numbers: AR head? expanded train set? which hierarchical level?

### Checkpoint Compatibility
- **Checkpoints are NOT portable across architecture changes.** Adding LayerNorms or split projections to `model.py` invalidates all prior checkpoints. Only re-evaluate checkpoints from the current sweep.
- **Label diffusion is standard-split only.** MechSplit has minimal EC overlap (37/293 test ECs), so homolog-propagated labels are mostly wrong.

## Notebook Policy

Claude defaults to editing `.py` files, not `.ipynb`. New analyses go in `scripts/analysis_<name>.py`.

**Exception**: `enzymeforge_data_processing.ipynb` is the canonical crash-resilient data-prep pipeline. Its resume-from-checkpoint pattern (each cell checks for existing output pickle) must be preserved.

## Experiment Conventions

New v2 experiments follow the 33-row ablation matrix in `enzymeforge_v2/ablation/rows.py`:

1. **Config**: `enzymeforge/configs/<exp_name>.yaml` — clone base, document diff in top comment
2. **Results dir**: `reports/<exp_name>/`
3. **Analysis script**: `scripts/analysis_<exp_name>.py`
4. **Ablation matrix row**: update in `new_enzyme_function_prediction/CLAUDE.md`

Use `/new-experiment` to scaffold all four at once.
