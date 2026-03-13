# EnzymeForge

Cofactor-aware enzyme function prediction with mechanism-grounded evaluation.

Predicts EC numbers from protein sequences, 3D structures, and cofactor features using a **GearNet + BridgeNet + CrossAttention** architecture.

## Key Contributions

1. **MechSplit Benchmark** -- clusters enzymes by catalytic mechanism similarity (M-CSA), exposing 15-30% F1 drops in all SOTA models
2. **Cofactor-Aware Encoding** -- per-residue cofactor features from AlphaFill, cutting the MechSplit performance drop in half

## Architecture

```
ESM-C/ProtTrans         3D Structure         AlphaFill Cofactors
[B, L, 1024/1152]       [B, L, 5, 3]         [B, L, 21]
     |                      |                      |
embedding_proj         structure_proj         cofactor_proj
[B, L, 256]            [B, L, 256]           [B, L, 256]
     |                      |                      |
     |                   GearNet                   |
     |                  [B, L, 256]                |
     |                      |                      |
     +----------+-----------+----------------------+
                |
      BridgeNet (3-way fusion)
      concat -> MLP -> [B, L, 256]
                |
      CrossAttentionBlock
             [B, L, 256]
                |
         EC Classifier (Linear -> ReLU -> Dropout -> Linear)
                |
           Focal Loss (multi-label)
```

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/HySonLab/EnzymeML.git
cd EnzymeML

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r enzymeforge/requirements.txt

# 4. (Optional) Install ESM-C for alternative embeddings
pip install esm
```

### Required Data

Download the [CLEAN dataset](https://drive.google.com/drive/folders/11CdwRMxXDjo0YFd62qNkuQ8MrZb9zFGt) and place the CSVs at:
```
dataset/ec_numbers/Training_set.csv
dataset/ec_numbers/NEW-392.csv
dataset/ec_numbers/Price-149.csv
```

## Pipeline Overview

The project is organized into **4 notebooks**, run in order. Each notebook cell is **crash-resilient**: it loads inputs from disk, processes them, and saves outputs. If the kernel disconnects, re-run from where it stopped -- completed steps are skipped automatically via `os.path.exists()` checks.

```
enzymeforge_data_processing.ipynb   (Step 1)
         |
         v
enzymeforge_model.ipynb             (Step 2, optional verification)
         |
         v
enzymeforge_train.ipynb             (Step 3)
         |
         v
enzymeforge_evaluate.ipynb          (Step 4)
```

---

## Step 1: Data Processing

**Notebook:** `enzymeforge_data_processing.ipynb` (11 cells)

Prepares all data artifacts from raw CSVs to GPU-ready tensors. Run cells sequentially; each saves its output to `data/enzymeforge/processed/`.

| Cell | What it does | Output file |
|------|-------------|-------------|
| 0 | Header (markdown) | -- |
| 1 | Configuration + directory creation | `config.json` |
| 2 | Load CLEAN CSVs (tab-separated) | `clean_records.pkl` |
| 3 | Build EC number <-> index mapping | `ec_mapping.pkl` |
| 4 | Build MechSplit benchmark from M-CSA | `mechsplit.pkl` |
| 5 | Download AlphaFold structures | `structures/{uid}.pt`, `structure_index.pkl` |
| 6 | Consolidate 3D coordinates | `all_structures.pkl` |
| 7 | Extract AlphaFill cofactor features | `all_cofactors.pkl` |
| 8 | Generate sequence embeddings (GPU) | `all_embeddings.pkl` |
| 9 | Build multi-hot EC label vectors | `ec_labels.pkl` |
| 10 | Summary + metadata | `enzymeforge_metadata.pkl` |

**Time estimate:** Cell 5 (structure download) and Cell 8 (embeddings) are the slowest. If the kernel disconnects during either, just re-run -- already-downloaded structures and cached embeddings are skipped.

**After completion**, verify the summary printed by Cell 10. The feature coverage report shows what percentage of entries have all required features.

---

## Step 2: Model Verification (Optional)

**Notebook:** `enzymeforge_model.ipynb` (3 cells)

Verifies the `EnzymeForgePredictor` model architecture. No training -- just import, parameter count, dummy forward pass, and gradient flow check.

| Cell | What it does |
|------|-------------|
| 0 | Header (markdown) |
| 1 | Import model from `enzymeforge.models`, print parameter breakdown |
| 2 | Dummy forward pass (B=4, L=128) + backward pass gradient check |

Run this once to confirm the model loads correctly and gradients flow through all parameters.

---

## Step 3: Training

**Notebook:** `enzymeforge_train.ipynb` (6 cells)

Trains the model on two benchmarks: **Standard Split** (CLEAN) and **MechSplit**.

| Cell | What it does | Output files |
|------|-------------|-------------|
| 0 | Header (markdown) | -- |
| 1 | Config + shared utilities (must run first) | -- |
| 2 | Train on Standard Split | `enzymeforge_standard_best.pt`, `enzymeforge_standard_history.json` |
| 3 | Evaluate Standard Split on test sets | `standard_test_results.json` |
| 4 | Train on MechSplit | `enzymeforge_mechsplit_best.pt`, `enzymeforge_mechsplit_history.json` |
| 5 | Summary + training curves plot | `training_curves.png` |

**Important:**
- **Cell 1 must run first** after every kernel restart. It defines all shared functions (dataset, collate, training loop, metrics).
- **Cells 2-5 are independent** after Cell 1. If the kernel dies during Cell 4, re-run Cell 1, then jump directly to Cell 4.
- Existing checkpoints are detected and skipped automatically.
- GPU required. Training uses focal loss, AdamW optimizer, StepLR scheduler, and early stopping (patience=5).

---

## Step 4: Evaluation

**Notebook:** `enzymeforge_evaluate.ipynb` (5 cells)

Evaluates trained checkpoints and produces comparison figures.

| Cell | What it does | Output files |
|------|-------------|-------------|
| 0 | Header (markdown) | -- |
| 1 | Config + shared utilities (must run first) | -- |
| 2 | Evaluate Standard checkpoint on NEW-392 + Price-149 | `standard_eval.json` |
| 3 | Evaluate MechSplit checkpoint on MechSplit test set | `mechsplit_eval.json` |
| 4 | Comparison table + bar chart | `comparison.csv`, `standard_vs_mechsplit.png` |

**Same pattern:** Cell 1 first, then Cells 2-4 independently. Results are cached to JSON, so re-running a completed cell is instant.

---

## Project Structure

```
EnzymeML/
├── enzymeforge/                    # Python package
│   ├── models/
│   │   ├── enzymeforge.py          # EnzymeForgePredictor (GearNet + BridgeNet + CrossAttention)
│   │   └── __init__.py
│   ├── data/
│   │   ├── mechsplit.py            # MechSplit benchmark builder
│   │   ├── download_structures.py  # AlphaFold structure downloader
│   │   ├── cofactor_extractor.py   # AlphaFill cofactor feature extraction
│   │   ├── generate_embeddings.py  # ProtTrans / ESM-C embedding generation
│   │   └── prepare_ec_data.py      # CLI data pipeline (alternative to notebook)
│   ├── train/
│   │   ├── data_loader_ec.py       # Dataset + collate function
│   │   ├── train_enzymeforge.py    # Training script
│   │   └── losses.py               # Focal loss, BCE
│   ├── evaluate/
│   │   └── evaluate.py             # Evaluation utilities
│   └── utils/
│       └── features_extractors.py  # Adjacency matrix, alignment
├── enzymeforge_data_processing.ipynb  # Step 1: Data pipeline
├── enzymeforge_model.ipynb            # Step 2: Model verification
├── enzymeforge_train.ipynb            # Step 3: Training
├── enzymeforge_evaluate.ipynb         # Step 4: Evaluation
├── dataset/ec_numbers/                # CLEAN benchmark CSVs
└── data/enzymeforge/                  # Generated data artifacts
    ├── processed/                     #   Pickle files from Step 1
    ├── checkpoints/                   #   Model checkpoints from Step 3
    └── figures/                       #   Evaluation outputs from Step 4
```

## Configuration

All paths are computed from `~/Documents/Code/EnzymeML` using `os.path.expanduser('~')`, so they work on any user account. Each notebook cell defines:

```python
BASE_DIR = os.path.join(os.path.expanduser('~'), 'Documents', 'Code', 'EnzymeML')
```

To change the base directory, update `BASE_DIR` in:
- `enzymeforge_data_processing.ipynb` Cell 1 (`Config` dataclass) and Cells 2-10
- `enzymeforge_model.ipynb` Cell 1 (`PROJECT_ROOT`)
- `enzymeforge_train.ipynb` Cell 1 (`TrainConfig.base_dir`)
- `enzymeforge_evaluate.ipynb` Cell 1 (`EvalConfig.base_dir`)

Key hyperparameters (set in `TrainConfig`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `batch_size` | 4 | Training batch size |
| `epochs` | 100 | Maximum training epochs |
| `lr` | 1e-4 | Learning rate |
| `patience` | 5 | Early stopping patience |
| `embed_dim` | 256 | Model embedding dimension |
| `num_heads` | 4 | Attention heads |
| `embedding_backend` | `prottrans` | `prottrans` (1024d) or `esmc` (1152d) |

## Crash Recovery

Every notebook cell follows this pattern:

```python
OUTPUT = os.path.join(OUTPUT_DIR, 'result.pkl')

if os.path.exists(OUTPUT):
    print('Already done, loading...')
    result = pickle.load(open(OUTPUT, 'rb'))
else:
    inputs = pickle.load(open(PREV_OUTPUT, 'rb'))
    result = process(inputs)
    pickle.dump(result, open(OUTPUT, 'wb'))
```

If the kernel dies at any point:
1. Restart the kernel
2. For training/evaluation notebooks: re-run Cell 1 (utilities)
3. Jump to the cell that was interrupted -- all prior cells are skipped
