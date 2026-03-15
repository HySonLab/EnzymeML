# EnzymeForge Autoresearch

This is an experiment to autonomously optimize the EnzymeForge enzyme function predictor.

## Background

EnzymeForge predicts EC numbers (enzyme classification) from protein sequences, 3D structures, and cofactor features. The architecture uses GearNet (structure message passing) + BridgeNet (3-way fusion) + CrossAttention + EC classifier. The key innovation is cofactor-aware encoding from AlphaFill.

**Model pipeline:**
```
ESM-C/ProtTrans embeddings [B, L, 1024/1152]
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
EC Classifier (Linear → ReLU → Dropout → Linear → num_classes)
        ↓
Focal Loss (handles class imbalance)
```

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar15`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current state.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — this file, repository context.
   - `prepare.py` — fixed constants, data loading, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Run `python prepare.py` to check all pickle files load correctly.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget** (default 15 minutes, configurable via `ENZYMEFORGE_TIME_BUDGET` env var). You launch it as: `python train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, fusion strategy, optimizer, hyperparameters, loss function, dropout, attention mechanism, pooling strategy, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, and constants.
- Install new packages or add dependencies.
- Modify the evaluation harness. `evaluate_macro_f1` in `prepare.py` is the ground truth metric.

**The goal is simple: get the highest val_macro_f1.** Since the time budget is fixed, everything is fair game. Higher macro-F1 is better (unlike val_bpb which is lower-is-better).

**VRAM** is a soft constraint. Some increase is acceptable for meaningful F1 gains, but don't OOM.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Removing something for equal or better results is a great outcome.

**The first run**: Your very first run should always establish the baseline.

## Key Research Directions

Here are promising directions to explore, roughly ordered by expected impact:

### High Priority
1. **Deeper GearNet**: Currently uses a single GRU step. Try multi-step message passing (2-3 rounds), relational graph convolution, or edge features.
2. **Better fusion**: BridgeNet is a simple concat+MLP. Try gated fusion, FiLM conditioning, tensor product, bilinear interaction, or cross-modal attention.
3. **Multi-head GearNet**: Multiple message passing heads with different adjacency thresholds (e.g., 6A, 8A, 12A).
4. **Larger embed_dim**: Try 384 or 512 (more capacity for cross-modal representation).
5. **Learning rate tuning**: Try 3e-4, 5e-4, or warmup cosine with different min_lr.

### Medium Priority
6. **Label smoothing**: Add label smoothing to focal loss (proteins near EC boundaries).
7. **Deeper CrossAttention**: Stack 2-3 transformer layers instead of 1.
8. **Residual connections**: Add skip connections around GearNet and BridgeNet.
9. **Layer normalization**: Add LayerNorm between components.
10. **Mixed precision (AMP)**: Use torch.amp.autocast for faster training, allowing more epochs.

### Exploratory
11. **Cofactor-conditioned attention**: Use cofactor features to modulate attention weights.
12. **Structure-aware positional encoding**: Use 3D coordinates as positional features in attention.
13. **Hierarchical pooling**: Attention-based pooling instead of mean pooling.
14. **Auxiliary losses**: Multi-task with EC level prediction (e.g., predict both EC1 and EC1.2.3.4).
15. **Graph attention (GAT)**: Replace GRU message passing with graph attention.

### Anti-patterns (likely won't help)
- Making the model much smaller (it's already compact at ~1M params)
- Removing cofactor features (that's the key contribution)
- Complex data augmentation (fixed data in prepare.py)

## Output format

The script prints a summary like this:

```
---
val_macro_f1:      0.723400
test_macro_f1:     0.710200
test_accuracy:     0.854300
test_f1_max:       0.891200
training_seconds:  900.1
total_seconds:     925.3
peak_vram_mb:      4520.0
num_epochs:        47
num_steps:         1880
num_params_M:      1.2
best_epoch:        39
embed_dim:         256
num_heads:         4
batch_size:        4
lr:                0.0001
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
2. val_macro_f1 achieved (e.g. 0.723400) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_macro_f1	memory_gb	status	description
a1b2c3d	0.723400	4.4	keep	baseline
b2c3d4e	0.741200	4.5	keep	increase embed_dim to 384
c3d4e5f	0.718900	4.4	discard	switch GearNet to 3-step message passing
d4e5f6g	0.000000	0.0	crash	double batch size (OOM)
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
