# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EnzymeForge is a cofactor-aware enzyme function prediction system that predicts EC (Enzyme Commission) numbers from protein sequences, 3D structures, and cofactor features. Key contributions: (1) MechSplit benchmark — mechanism-clustered evaluation exposing 15-30% F1 drops in SOTA models, (2) cofactor-aware encoding from AlphaFill that halves the performance drop.

**v2** adds a 4th modality — active-site predictions from **ForgeAS** (frozen ESM-2 650M + geometric GNN + EC triplet loss) — fused via BridgeNetQuad into the existing pipeline.

## Common Commands

```bash
# Install (editable, with dev tools)
uv pip install -e ".[dev]"

# v1 Train (standard split)
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split standard --variant enzymeforge --device cuda:0

# v1 Train (MechSplit benchmark)
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split mechsplit --variant enzymeforge --device cuda:0

# v2 Train (with ForgeAS active-site features)
python -m enzymeforge_v2.train \
  --config enzymeforge/configs/active_site_mask.yaml \
  --use-active-site --device cuda:0

# ForgeAS pretrain (M5) — active-site predictor
python -m new_enzyme_function_prediction.features.forgeas.pretrain \
  --epochs 30 --device cuda:0

# ForgeAS extract (M6) — produce [L, 130] features per protein
python -m new_enzyme_function_prediction.features.forgeas.extract \
  --checkpoint data/generated/forgeas_training/best.pt \
  --output-dir data/generated/forgeas_features/

# Evaluate a checkpoint
python enzymeforge/evaluate/evaluate.py \
  --checkpoint checkpoints/enzymeforge/best.pt --split standard

# v2 Ablation sweep (all rows)
python -m enzymeforge_v2.ablation.run_sweep --device cuda:0

# Lint (CI-equivalent)
ruff check .

# Tests (CI-equivalent, fast suite)
pytest -q -m "not gpu and not slow"

# Full pipeline
bash scripts/run_all.sh
```

**v1 Training variants** (from `VARIANT_PRESETS` in `enzymeforge/models/enzymeforge.py`):
- `baseline` — no cofactor, concat fusion, 1-step GearNet (ESM-GearNet equivalent)
- `enzymeforge` — baseline + cofactor, cosine classifier
- `enzymeforge_v3_crossattn` — gated fusion + cross-attention between protein tokens and cofactors
- `enzymeforge_v4` — sparse cofactor encoder + hierarchical EC head + cross-attention
- `seq_only` — sequence embeddings → classifier (no structure, no cofactor); ablation
- `mechsplit_robust` — seq+cofactor 2-way gated fusion, no structure; tuned for MechSplit
- Append `_ar` (e.g. `enzymeforge_ar`) to enable the autoregressive EC head.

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
        CrossAttentionBlock
              [B, L, 256]
                 |
           EC Classifier -> Focal Loss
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

**Key modules:** GearNet (multi-step message passing on CA-CA adjacency graphs), BridgeNet/BridgeNetQuad (concat or gated fusion of 3-4 modalities), CrossAttentionBlock (transformer encoder), ForgeAS (frozen ESM-2 + geometric GNN + triplet loss + MC-dropout uncertainty), Focal Loss (class imbalance handling).

## Code Layout

### v1 core
- `enzymeforge/models/` — `EnzymeForgePredictor` (`enzymeforge.py`), reusable components (`components.py`: GearNet, BridgeNet, CrossAttentionBlock, CosineClassifier, HierarchicalECHead, AutoregressiveECHead, etc.)
- `enzymeforge/train/` — Training (`train_enzymeforge.py`), data loader (`data_loader_ec.py`), losses (`losses.py`: focal, sigmoid_bce, supcon, mechcon, hierarchy-smooth, EDL), accelerated training (`accelerated.py`)
- `enzymeforge/evaluate/` — Evaluation script (`evaluate.py`), metrics (`statistics.py`)
- `enzymeforge/data/` — Data download/extraction helpers
- `enzymeforge/utils/` — Feature extraction (adjacency matrices, alignment)
- `enzymeforge/configs/` — 16 YAML configs (base + ablation variants)

### v2 integration layer
- `enzymeforge_v2/model.py` — `EnzymeForgeV2Predictor` (4-modality: seq+struct+cofactor+ForgeAS)
- `enzymeforge_v2/train.py` — `V2TrainingConfig`, `EnzymeForgeV2Trainer`, CLI
- `enzymeforge_v2/data_loader.py` — `V2Record`, `EnzymeForgeV2Dataset` (extends v1 loader with ForgeAS features)
- `enzymeforge_v2/bridgenet_quad.py` — N-branch BridgeNet for 4+ modalities
- `enzymeforge_v2/ablation/` — Sweep infrastructure (`run_sweep.py`, `rows.py`, `aggregate.py`)

### ForgeAS active-site predictor
- `new_enzyme_function_prediction/features/forgeas/` — M1-M8 pipeline
  - `model.py` — ForgeAS architecture (frozen ESM + GNN + EC triplet head + cross-attention)
  - `pretrain.py` — M5 pretraining with virtual-batch backprop, ESM cache loading
  - `extract.py` — M6 feature extraction, isotonic calibration, sparse output
  - `graph.py` — Protein graph construction from 3D coordinates (RBF distances, local frames)
  - `data.py` — M-CSA/UniProt catalytic label building, leakage-filtered splits
  - `losses.py` — Triplet margin contrastive loss, MC-dropout uncertainty, MLM regularizer
  - `calibration.py` — Isotonic calibration for per-residue confidence

### Other
- `autoresearch/` — Autonomous optimization (modifies only `train.py`, evaluates via fixed `prepare.py`, logs to `results.tsv`)
- `scripts/` — `run_all.sh`, tiered experiment runners (`run_tier{1-4}.sh`), analysis scripts
- `tests/` — Fast CPU test suite (also `enzymeforge_v2/tests/`, `new_enzyme_function_prediction/features/forgeas/tests/`)
- `notebooks/` — 10 analysis notebooks (01-10, read-only reference)

## Data Pipeline

Data processing is notebook-driven (`enzymeforge_data_processing.ipynb`) with crash-resilient cells — each cell checks for an existing output pickle before reprocessing, so you can restart the kernel and resume from any cell.

**Processed artifacts** (in `data/enzymeforge/processed/`): `clean_records.pkl`, `ec_mapping.pkl`, `all_structures.pkl`, `all_cofactors.pkl`, `all_embeddings.pkl` or lazy per-file `.pt` tensors in `embeddings_pt/`, `ec_labels.pkl`, `enzymeforge_metadata.pkl`.

**ForgeAS artifacts** (in `data/generated/`): `forgeas_training/` (filtered FASTA, splits), `esm2_650m_pt/` (ESM-2 embedding cache), `forgeas_features/` (extracted [L, 130] per-residue features), `esmfold_pdbs/` (predicted structures).

## Data Loader Notes

`EnzymeForgeDataset` (v1) aligns per-residue embeddings, 3D structures (backbone atoms), cofactor features, and EC labels. `EnzymeForgeV2Dataset` extends this with ForgeAS features as a 4th modality. Both collate functions pad variable-length sequences to batch max. Lazy embedding loading from `embeddings_pt/` avoids loading ~2.4GB into RAM at once.

## Configuration

Main config at `enzymeforge/configs/enzymeforge_config.yaml`. Key settings:
- `sequence_encoder.type`: prot_trans (1024d) or esm-c (1152d)
- `model.embed_dim`: 256, `model.num_heads`: 4
- `model.use_cofactor`, `model.bridge_type` (concat/gated), `model.gearnet_steps`
- `train.batch_size`: 4, `train.lr`: 1e-4, `train.patience`: 12, `train.gradient_accumulation_steps`: 16
- `train.loss_type`: focal (also sigmoid_bce, supcon, mechcon, edl)
- Scheduler: cosine with 3-epoch warmup, min_lr=1e-6

16 config variants exist for different ablations (baseline, mechcon, cofocal, edl, hiersmooth, active_site_mask, supcon, sigmoid_bce, mini, etc.).

## Evaluation Metrics

Standard: accuracy, macro F1, F1-max, top-k accuracy (k=1,3,5), AUROC. Two benchmarks: **Standard Split** (CLEAN train vs NEW-392+Price-149 test) and **MechSplit** (mechanism-clustered 734 M-CSA enzymes).

## CI

GitHub Actions (`.github/workflows/ci.yml`): Python 3.10, `uv` for deps, CPU-only torch, runs `ruff check .` + `pytest -q -m "not gpu and not slow"`. Triggers on PRs and pushes to main.

---

## Tooling preferences

- **Environment**: prefer `uv` for environment management (`uv venv`, `uv pip install -e ".[dev]"`). Fall back to `conda env create -f environment.yml` only when a native GPU/CUDA toolchain is required.
- **Installable package**: before editing any code, run `uv pip install -e .` from the repo root so `import enzymeforge` and `import enzymeforge_v2` resolve without PYTHONPATH tricks. The root `pyproject.toml` declares both packages; the legacy `enzymeforge/requirements.txt` is retained only for reproducibility.
- **numpy <2.0**: pinned for torch/rdkit/biopython compatibility. Do not upgrade.
- **Lint / format**: `ruff check .` and `ruff format <files>`. **Do not run `ruff format .` or `ruff check --fix .` repo-wide** — only format files you are actively touching, to avoid disrupting in-flight training branches and git blame. CI runs `ruff check` (no `--fix`).
- **Tests**: `pytest -q -m "not gpu and not slow"` for the fast suite. Test paths: `tests/`, `enzymeforge_v2/tests/`, `new_enzyme_function_prediction/features/forgeas/tests/`. Slow/GPU tests are gated by pytest markers and skipped in CI.
- **First-time setup (optional)**: `pre-commit install` enables local hooks (`ruff check`, whitespace, merge-conflict, EOF). Developers who skip this are unaffected — pre-commit is opt-in.

## Notebook policy

**Claude defaults to editing `.py` files, not `.ipynb`.** Notebooks are fine for exploratory plots and one-off checks but are painful to diff, review, and test, so stable logic lives in Python modules.

- **Promote stable notebook cells** into `enzymeforge/` (or `new_enzyme_function_prediction/`) modules before iterating on them with Claude. Once a cell is working, extract the function, add it to the appropriate module, and import it back into the notebook.
- **New analyses** go in `scripts/analysis_<name>.py` (see `/new-analysis`), not in new notebooks. An analysis script takes argparse flags, reads from `data/`, and writes figures/tables to `reports/<timestamp>/`.
- **Exception**: `enzymeforge_data_processing.ipynb` is the canonical crash-resilient data-prep pipeline and may be edited cell-by-cell when explicitly asked. Its crash-resilient pattern (each cell checks for an existing output pickle before recomputing) must be preserved.
- **Why not marimo?** Evaluated and rejected — the existing Jupyter data-prep pipeline is load-bearing, and a migration would invalidate the resume-from-checkpoint behavior. The trade-off (painful notebooks, stable pipeline) is accepted.

## Data path convention

Three directories coexist under `data/`:

| Path | Purpose | Writable? |
|---|---|---|
| `data/raw/` | Downloaded raw inputs (CLEAN CSVs, AlphaFold PDBs, M-CSA dumps, UniProt exports). Treat as read-only. | No |
| `data/enzymeforge/processed/` | Legacy processed artifacts from `enzymeforge_data_processing.ipynb` (`clean_records.pkl`, `all_embeddings.pkl`, `embeddings_pt/`, etc.). Existing code reads from here; do not move these files. | Yes (via the data-prep notebook) |
| `data/generated/` | AI/Claude-produced intermediate artifacts: generated ablation configs, synthetic test batches, ForgeAS features/caches, scratch tensors. Freely reproducible — safe to delete. | Yes |

`.gitignore` already excludes `data/`, so nothing here ships to git. New code should read from `data/raw/` for inputs, write experiment intermediates to `data/generated/`, and leave `data/enzymeforge/processed/` alone unless explicitly re-running the prep notebook.

## Workflow etiquette

- **Plan-mode-first** for any change >50 LOC, any edit to `enzymeforge/models/` or `enzymeforge/train/`, or any change that touches data pipeline files. Present the plan, wait for approval, then execute.
- **`/clear` between unrelated tasks** — do not carry context from a data-loader bug into a model refactor. Fresh context, fresh problem.
- **Cheap sanity plots before trusting a new data read** — when loading a new dataset or processed artifact for the first time, generate a 2-3 line histogram/shape/dtype check first. Per Patrick Mineault's "Claude Code for Scientists", this catches 90 % of silent data bugs.
- **One experiment → one config YAML → one results dir → one analysis script.** Do not share config files across experiments; clone and diff instead.
- **Never run `ruff format` or a linter `--fix` across the whole repo.** Only touch files you are actively editing.

## Experiment conventions

New v2 experiments follow the 12-cell ablation matrix in `new_enzyme_function_prediction/CLAUDE.md`. Each experiment gets:

1. **Config**: `enzymeforge/configs/<exp_name>.yaml` — clone `enzymeforge_config.yaml`, document the diff in a top-of-file comment.
2. **Results dir**: `reports/<exp_name>/` — logs, checkpoints pointer, and the final metrics JSON.
3. **Analysis script**: `scripts/analysis_<exp_name>.py` — reads results, produces figures/tables. No notebook.
4. **Ablation matrix row**: update the matrix in `new_enzyme_function_prediction/CLAUDE.md` when the experiment lands.

Use `/new-experiment` to scaffold all four at once.
