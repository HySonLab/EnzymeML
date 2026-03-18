# EnzymeForge Autoresearch

This is an experiment to autonomously optimize the EnzymeForge enzyme function predictor using real protein data.

## Background

EnzymeForge predicts EC numbers (enzyme classification) from protein sequences, 3D structures, and cofactor features. The architecture uses GearNet (structure message passing) + BridgeNet (3-way fusion) + CrossAttention + EC classifier. The key innovation is cofactor-aware encoding from AlphaFill.

**Dataset scale:**
- 75,028 proteins from the CLEAN benchmark
- 5,106 EC classes (highly imbalanced, long-tail distribution)
- ESM-C embeddings: [L, 1152] per protein (lazy-loaded from .pt files)
- 3D structures: [L, 5, 3] backbone atoms (73,646 proteins with structures)
- Cofactor features: [L, 21] from AlphaFill (73,646 proteins)
- Standard split: ~58K train / ~14K val / 541 test (NEW-392 + Price-149)
- MechSplit: ~22K train / ~5K val / ~6K test (mechanism-clustered)

**Model pipeline:**
```
ESM-C embeddings           [B, L, 1152]
3D Structure coords        [B, L, 5, 3]
AlphaFill cofactor features [B, L, 21]
        ↓
embedding_proj / structure_proj / cofactor_proj  → all [B, L, 256]
        ↓
GearNet (structure message passing via GRU on adjacency graph)
        ↓
BridgeNet3Way (concat 3 modalities → MLP fusion → [B, L, 256])
        ↓
CrossAttentionBlock (TransformerEncoderLayer)
        ↓
Masked mean pooling → [B, 256]
        ↓
EC Classifier (Linear → ReLU → Dropout → Linear → 5106 classes)
        ↓
Focal Loss (handles class imbalance)
```

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar17`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current state.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `program.md` — this file, repository context.
   - `prepare.py` — fixed constants, data loading, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Run `python prepare.py` to check all pickle files load correctly.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget** (default 15 minutes, configurable via `ENZYMEFORGE_TIME_BUDGET` env var). You launch it as: `python train.py`.

**Split selection**: Set `ENZYMEFORGE_SPLIT=standard` (default) or `ENZYMEFORGE_SPLIT=mechsplit`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, fusion strategy, optimizer, hyperparameters, loss function, dropout, attention mechanism, pooling strategy, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, and constants.
- Install new packages or add dependencies.
- Modify the evaluation harness. `evaluate_macro_f1` in `prepare.py` is the ground truth metric.

**The goal is simple: get the highest val_macro_f1.** Since the time budget is fixed, everything is fair game. Higher macro-F1 is better.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful F1 gains, but don't OOM.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Removing something for equal or better results is a great outcome.

**The first run**: Your very first run should always establish the baseline.

## Key challenges at this scale

With 5,106 EC classes and ~73K proteins:
- **Long-tail distribution**: Most EC classes have very few examples. Macro-F1 heavily penalizes poor performance on rare classes.
- **Large output layer**: The classifier head projects to 5,106 classes. This is a significant portion of model parameters.
- **Embedding I/O**: Lazy loading from 74K .pt files adds per-step overhead. Batch size and num_workers tuning matter.
- **Training throughput**: At batch_size=4 with ~58K train samples, one epoch = ~14.5K steps. In 15 minutes, you may only complete 1-3 epochs depending on hardware.

## Key Research Directions

Here are promising directions to explore, roughly ordered by expected impact:

### High Priority
1. **Better class imbalance handling**: Class weights in focal loss, LDAM loss, or balanced sampling. With 5106 classes, many are extremely rare.
2. **Larger embed_dim**: Try 384 or 512 — more capacity helps with 5106 classes.
3. **Learning rate tuning**: Try 1e-3, 5e-4, warmup cosine schedules.
4. **Deeper GearNet**: Multi-step message passing (2-3 rounds) with residual connections.
5. **Better fusion**: Gated fusion, FiLM conditioning, or cross-modal attention instead of simple concat.

### Medium Priority
6. **Label smoothing**: Smooth targets for proteins near EC boundaries.
7. **Deeper CrossAttention**: Stack 2-3 transformer layers.
8. **Hierarchical EC prediction**: Multi-task with EC level prediction (e.g., predict EC level 1-4 simultaneously).
9. **Mixed precision (AMP)**: Use torch.amp.autocast for faster training, fitting more epochs in the budget.
10. **Attention-based pooling**: Replace mean pooling with learned attention pooling.

### Exploratory
11. **Cofactor-conditioned attention**: Use cofactor features to modulate attention weights.
12. **Structure-aware positional encoding**: Use 3D coordinates as positional features.
13. **Multi-head GearNet**: Multiple adjacency thresholds (6Å, 8Å, 12Å).
14. **Graph attention (GAT)**: Replace GRU message passing with graph attention.
15. **Curriculum learning**: Start with common EC classes, progressively add rare ones.

### Anti-patterns (likely won't help)
- Making the model much smaller (it needs capacity for 5106 classes)
- Removing cofactor features (that's the key contribution)
- Complex data augmentation (fixed data in prepare.py)

## Output format

The script prints a summary like this:

```
---
val_macro_f1:      0.123400
test_macro_f1:     0.110200
test_accuracy:     0.654300
test_f1_max:       0.891200
training_seconds:  900.1
total_seconds:     925.3
peak_vram_mb:      4520.0
num_epochs:        3
num_steps:         43500
num_params_M:      2.5
best_epoch:        2
embed_dim:         256
num_heads:         4
batch_size:        4
lr:                0.0003
```

Extract the key metric:

```
grep "^val_macro_f1:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated).

The TSV has a header row and 5 columns:

```
commit	val_macro_f1	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_macro_f1 achieved (e.g. 0.123400) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_macro_f1	memory_gb	status	description
a1b2c3d	0.085200	4.4	keep	baseline (256 dim, 1 GearNet step, concat fusion)
b2c3d4e	0.102300	5.1	keep	embed_dim=384 num_heads=6 lr=5e-4
c3d4e5f	0.091500	4.4	discard	3-step GearNet (no improvement)
d4e5f6g	0.000000	0.0	crash	batch_size=16 (OOM)
```

## The experiment loop

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `python train.py > run.log 2>&1`
5. Read out the results: `grep "^val_macro_f1:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the stack trace and attempt a fix. If you can't fix after a few attempts, give up.
7. Record the results in the tsv (do not commit results.tsv)
8. If val_macro_f1 improved (higher), you "advance" the branch, keeping the git commit
9. If val_macro_f1 is equal or worse, you git reset back to where you started

**Timeout**: Each experiment should take ~15 minutes. If a run exceeds 25 minutes, kill it and treat as failure.

**Crashes**: If something is easy to fix (typo, missing import), fix and re-run. If fundamentally broken, log "crash" and move on.

**NEVER STOP**: Once the loop begins, do NOT pause to ask the human. The human might be sleeping. You are autonomous. If you run out of ideas, think harder — re-read the code, try combining previous near-misses, try radical architectural changes. The loop runs until the human interrupts you.

**IMPORTANT — immutability**: Never mutate existing objects. Always create new ones. This is a hard constraint of the codebase.
