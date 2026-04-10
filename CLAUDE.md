# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EnzymeForge is a cofactor-aware enzyme function prediction system that predicts EC (Enzyme Commission) numbers from protein sequences, 3D structures, and cofactor features. Key contributions: (1) MechSplit benchmark — mechanism-clustered evaluation exposing 15-30% F1 drops in SOTA models, (2) cofactor-aware encoding from AlphaFill that halves the performance drop.

## Common Commands

```bash
# Install dependencies
pip install -r enzymeforge/requirements.txt

# Train (standard split)
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split standard --variant enzymeforge --device cuda:0

# Train (MechSplit benchmark)
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split mechsplit --variant enzymeforge --device cuda:0

# Evaluate a checkpoint
python enzymeforge/evaluate/evaluate.py \
  --checkpoint checkpoints/enzymeforge/best.pt --split standard

# Data processing (notebook-driven, run cells sequentially)
jupyter notebook enzymeforge_data_processing.ipynb
```

**Training variants** (from `VARIANT_PRESETS` in `enzymeforge/models/enzymeforge.py`):
- `baseline` — no cofactor, concat fusion, 1-step GearNet (ESM-GearNet equivalent)
- `enzymeforge` — baseline + cofactor, cosine classifier
- `enzymeforge_v3_crossattn` — gated fusion + cross-attention between protein tokens and cofactors
- `enzymeforge_v4` — sparse cofactor encoder + hierarchical EC head + cross-attention
- `seq_only` — sequence embeddings → classifier (no structure, no cofactor); ablation
- `mechsplit_robust` — seq+cofactor 2-way gated fusion, no structure; tuned for MechSplit
- Append `_ar` (e.g. `enzymeforge_ar`) to enable the autoregressive EC head.

## Architecture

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

**Key modules:** GearNet (multi-step message passing on CA-CA adjacency graphs), BridgeNet (concat or gated fusion of 3 modalities), CrossAttentionBlock (transformer encoder), Focal Loss (class imbalance handling).

## Code Layout

- `enzymeforge/models/` — Model architecture (`enzymeforge.py`, `components.py`)
- `enzymeforge/train/` — Training script (`train_enzymeforge.py`), data loader (`data_loader_ec.py`), losses (`losses.py`)
- `enzymeforge/evaluate/` — Evaluation metrics and scripts
- `enzymeforge/data/` — Data download/extraction (structures, cofactors, embeddings, MechSplit)
- `enzymeforge/utils/` — Feature extraction (adjacency matrices, alignment)
- `enzymeforge/configs/` — YAML config (`enzymeforge_config.yaml`)
- `autoresearch/` — Autonomous optimization framework (modifies only `train.py`, evaluates via fixed `prepare.py`)
- `notebooks/` — Analysis notebooks
- `data/enzymeforge/processed/` — Processed pickle artifacts and lazy-loaded embeddings (`embeddings_pt/`)
- `dataset/ec_numbers/` — Input CLEAN benchmark CSVs (tab-separated)

## Data Pipeline

Data processing is notebook-driven (`enzymeforge_data_processing.ipynb`) with crash-resilient cells — each cell checks for an existing output pickle before reprocessing, so you can restart the kernel and resume from any cell.

**Processed artifacts** (in `data/enzymeforge/processed/`): `clean_records.pkl`, `ec_mapping.pkl`, `all_structures.pkl`, `all_cofactors.pkl`, `all_embeddings.pkl` or lazy per-file `.pt` tensors in `embeddings_pt/`, `ec_labels.pkl`, `enzymeforge_metadata.pkl`.

## Data Loader Notes

`EnzymeForgeDataset` aligns per-residue embeddings, 3D structures (backbone atoms), cofactor features, and EC labels. The collate function pads variable-length sequences to batch max. Lazy embedding loading from `embeddings_pt/` avoids loading ~2.4GB into RAM at once.

## Configuration

Main config at `enzymeforge/configs/enzymeforge_config.yaml`. Key settings: `sequence_encoder.type` (prot_trans or esm-c), `model.embed_dim` (256), `model.use_cofactor`, `model.bridge_type` (concat/gated), `model.gearnet_steps`, `train.batch_size` (4), `train.lr` (1e-4), `train.patience` (5 for early stopping).

## Autoresearch Framework

`autoresearch/` runs autonomous experiments under a fixed time budget (default 15 min). It modifies only `autoresearch/train.py` (model architecture, optimizer, hyperparams) and evaluates using the ground-truth `evaluate_macro_f1` from `autoresearch/prepare.py`. Results are logged to `results.tsv`.

## Evaluation Metrics

Standard: accuracy, macro F1, F1-max, top-k accuracy (k=1,3,5). Two benchmarks: **Standard Split** (CLEAN train vs NEW-392+Price-149 test) and **MechSplit** (mechanism-clustered 734 M-CSA enzymes).

## EnzymeForge v2

See `new_enzyme_function_prediction/CLAUDE.md` for v2 implementation context (active site focus, 3Di structural alphabet, homolog mining). v2 inherits the tooling preferences, notebook policy, data path convention, and workflow etiquette defined below.

---

## Tooling preferences

- **Environment**: prefer `uv` for environment management (`uv venv`, `uv pip install -e ".[dev]"`). Fall back to `conda env create -f environment.yml` only when a native GPU/CUDA toolchain is required.
- **Installable package**: before editing any code, run `uv pip install -e .` from the repo root so `import enzymeforge` resolves without PYTHONPATH tricks. A root `pyproject.toml` declares the package; the legacy `enzymeforge/requirements.txt` is retained only for reproducibility.
- **Lint / format**: `ruff check .` and `ruff format <files>`. **Do not run `ruff format .` or `ruff check --fix .` repo-wide** — only format files you are actively touching, to avoid disrupting in-flight training branches and git blame. CI runs `ruff check` (no `--fix`).
- **Tests**: `pytest -q -m "not gpu and not slow"` for the fast suite. Slow/GPU tests are gated by pytest markers and skipped in CI.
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
| `data/generated/` | AI/Claude-produced intermediate artifacts: generated ablation configs, synthetic test batches, scratch tensors. Freely reproducible — safe to delete. | Yes |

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
