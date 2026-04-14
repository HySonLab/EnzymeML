# EnzymeForge: A Beginner's Guide

**Author:** Han Le
**Date:** March 26, 2026

This guide explains the EnzymeForge project for readers with basic knowledge of AI and biology. It walks through *what* the system does, *why* it exists, *how* it works, and *where* each piece of code lives -- without assuming deep expertise in either field.

---

## Table of Contents

1. [What Does EnzymeForge Do?](#1-what-does-enzymeforge-do)
2. [Why Does It Exist? (The Two Problems)](#2-why-does-it-exist)
3. [The Three Inputs: What the Model Sees](#3-the-three-inputs)
4. [How the Model Works (Step by Step)](#4-how-the-model-works)
5. [Model Variants: Six Configurations](#5-model-variants)
6. [The Data Pipeline: From Raw Files to Training Batches](#6-the-data-pipeline)
7. [Training: How the Model Learns](#7-training)
8. [Evaluation: Measuring Performance](#8-evaluation)
9. [Code Map: Where Everything Lives](#9-code-map)
10. [Running the Code](#10-running-the-code)
11. [Glossary](#11-glossary)

---

## 1. What Does EnzymeForge Do?

**EnzymeForge predicts what an enzyme does, given its amino acid sequence and 3D shape.**

Every enzyme in nature has an **EC number** (Enzyme Commission number) -- a 4-digit code like `1.1.1.1` that describes its chemical function. For example:

| EC Number | Function | Example Enzyme |
|-----------|----------|----------------|
| 1.1.1.1 | Alcohol dehydrogenase | Converts ethanol to acetaldehyde |
| 2.7.11.1 | Protein kinase | Adds a phosphate to another protein |
| 3.4.21.4 | Trypsin | Cuts other proteins at specific sites |

The 4 levels of the EC number get progressively more specific:
- **Level 1** (e.g., `1._._._ `): General reaction type (oxidation, transfer, hydrolysis, ...)
- **Level 2** (e.g., `1.1._._`): What kind of bond is acted on
- **Level 3** (e.g., `1.1.1._`): More specific chemistry
- **Level 4** (e.g., `1.1.1.1`): The exact reaction

There are roughly **5,100 distinct EC numbers** in the dataset. Predicting the right one from a protein's sequence and structure is a classification problem with thousands of classes, many of which have very few examples (37% have just a single training sample).

**Why does this matter?** About 200 million proteins in UniProt have no experimentally verified function. Accurate EC prediction enables drug discovery, enzyme engineering, and understanding of metabolism -- without wet-lab experiments for every protein.

---

## 2. Why Does It Exist?

EnzymeForge addresses two specific gaps in existing approaches:

### Gap 1: Benchmark Leakage (The "Cheating" Problem)

Standard benchmarks (like the CLEAN benchmark) split proteins randomly into training and test sets. The problem: proteins that catalyze the **same chemical mechanism** can end up in both the training and test sets. A model can then memorize "proteins that look like X always do reaction Y" without truly understanding enzyme function.

**Analogy:** Imagine testing a student's understanding of math by giving them the same homework problems on the exam, just with different numbers plugged in. They might score 95% by pattern-matching, but fail when given a truly new type of problem.

**EnzymeForge's solution: MechSplit.** We created a new benchmark that clusters enzymes by their catalytic *mechanism* (the step-by-step chemical process). Entire mechanism clusters go into either train or test -- never both. This forces the model to generalize to *truly novel* chemistry. State-of-the-art models drop 15-30% in performance on MechSplit vs. the standard benchmark.

### Gap 2: Cofactor Blindness (The Missing Clue)

Existing models use only the protein's sequence and/or its 3D shape. They ignore **cofactors** -- small helper molecules that bind to the enzyme and are essential for its function. Different cofactors are highly informative about what an enzyme does:

| Cofactor | What it tells you |
|----------|-------------------|
| NAD+/NADH | Electron transfer (oxidoreductase, EC 1.x) |
| ATP | Phosphate transfer (kinase, EC 2.7.x) |
| Heme | Oxygen chemistry |
| Coenzyme A | Acyl group transfer |
| Pyridoxal phosphate (PLP) | Amino acid transformations |

**EnzymeForge's solution:** We use **AlphaFill**, a tool that computationally predicts which cofactors bind to each residue of a protein. This gives us a per-residue cofactor feature vector (21 types of cofactors, hence a `[L, 21]` tensor where L = protein length). Adding this information halves the performance drop on MechSplit.

---

## 3. The Three Inputs: What the Model Sees

For each protein, EnzymeForge receives three types of information:

### 3.1 Sequence Embeddings: "What amino acids are there?"

We don't feed the raw amino acid letters (A, C, D, E, F, ...) directly to the model. Instead, we first pass the sequence through a **pre-trained protein language model** (either ProtTrans or ESM-C) that converts each amino acid into a rich numerical vector. This is similar to how GPT converts words into embeddings.

- **Input shape:** `[L, 1024]` (ProtTrans) or `[L, 1152]` (ESM-C)
- **L** = number of amino acids in the protein (varies per protein, typically 100-1000)
- Each amino acid becomes a 1024-dimensional vector encoding its context in the full sequence

**Analogy:** Think of it like converting each word in a sentence into a vector that captures not just the word itself, but its meaning in context. The word "bank" has different embeddings in "river bank" vs "money bank".

### 3.2 3D Structure: "What is the protein's shape?"

Proteins fold into complex 3D shapes that determine their function. We represent the structure as the **xyz coordinates of 5 backbone atoms** for each amino acid:

- **Input shape:** `[L, 5, 3]` (L residues x 5 atoms x 3 coordinates)
- The 5 atoms per residue: N (nitrogen), CA (alpha carbon), C (carbonyl carbon), O (oxygen), R-group (side chain)

From these coordinates, we also compute an **adjacency matrix** `[L, L]` -- a binary matrix where entry (i, j) = 1 if residues i and j are within 8 Angstroms of each other in 3D space (about the distance of a hydrogen bond). This tells the model which residues are physically close, even if they're far apart in the sequence.

**Analogy:** The sequence is like reading a book left-to-right. The 3D structure is like seeing how the pages fold when the book is crumpled up -- distant paragraphs might end up touching.

### 3.3 Cofactor Features: "What helper molecules are bound?"

From AlphaFill, we get a per-residue annotation of which cofactors are nearby:

- **Input shape:** `[L, 21]` (L residues x 21 cofactor types)
- Each value indicates the presence/proximity of a particular cofactor type at that residue
- **84.3% of values are zero** (most residues have no cofactor nearby) -- this sparsity is a key challenge

**Analogy:** Imagine annotating each word in a recipe with which kitchen tool is being used at that step. Most words don't involve a tool, but when one appears ("whisk the eggs"), it tells you a lot about what's happening.

---

## 4. How the Model Works (Step by Step)

Here's the full data flow, explained one step at a time:

```
Step 1: PROJECT each input into a common 256-dimensional space
Step 2: PROCESS the structure through GearNet (message passing on the 3D graph)
Step 3: FUSE the three modalities with BridgeNet
Step 4: REFINE with self-attention (CrossAttentionBlock)
Step 5: INTEGRATE cofactor context (optional CofactorCrossAttention)
Step 6: POOL per-residue features into one vector per protein
Step 7: CLASSIFY into one of ~5,100 EC numbers
```

### Step 1: Projection

Each input has a different dimensionality (sequence: 1024 or 1152, structure: 15 after flattening 5x3, cofactor: 21). We project all three into the same 256-dimensional space using simple linear layers:

```
embedding_proj: [L, 1024] -> [L, 256]     (one matrix multiplication)
structure_proj: [L,   15] -> [L, 256]     (one matrix multiplication)
cofactor_proj:  [L,   21] -> [L, 256]     (one matrix multiplication)
```

This is like translating three different languages into a common language before combining them.

**Code location:** `enzymeforge/models/enzymeforge.py`, lines 280-296 in `EnzymeForgePredictor.__init__`

### Step 2: GearNet (Structure Processing)

Raw 3D coordinates don't directly tell the model about structural relationships. GearNet is a **graph neural network** that propagates information between nearby residues in 3D space.

How it works (for each message-passing step):
1. Each residue "sends a message" to its 3D neighbors (residues within 8A)
2. Each residue collects all incoming messages and combines them
3. The residue updates its own representation using a GRU cell (a type of recurrent unit)
4. A residual connection adds the update to the original, and LayerNorm stabilizes the values

After `num_steps` rounds (default: 1), each residue's representation encodes information from its spatial neighborhood.

**Analogy:** Imagine a game of telephone played on a 3D protein structure. Each residue whispers to its physical neighbors, who then whisper to *their* neighbors. After a few rounds, each residue "knows" about its local structural environment.

**Code location:** `enzymeforge/models/components.py`, lines 21-52 (`GearNet` class)

### Step 3: BridgeNet (Fusion)

Now we have three 256-dimensional representations per residue:
- `x_seq` from the sequence encoder
- `gear_feats` from GearNet (structure)
- `x_cofactor` from the cofactor projection

BridgeNet combines them. There are two fusion strategies:

**Concat fusion** (BridgeNetConcat): Concatenate all three into a 768-dim vector, then pass through a 2-layer MLP to produce a 256-dim fused vector. Simple and reliable.

```
[x_seq | gear_feats | x_cofactor]  ->  MLP(768, 256, 256)  ->  fused [256]
```

**Gated fusion** (BridgeNetGated): Learn a per-residue importance weight for each modality (via softmax), then take a weighted sum. The model can learn to pay more attention to cofactor information for some residues and to sequence information for others.

```
weights = softmax(gate_network([x_seq | gear_feats | x_cofactor]))  ->  [w1, w2, w3]
fused = w1 * x_seq + w2 * gear_feats + w3 * x_cofactor
```

**Code location:** `enzymeforge/models/enzymeforge.py`, lines 15-97 (`BridgeNetConcat`, `BridgeNetGated`)

### Step 4: Self-Attention (CrossAttentionBlock)

After fusion, the per-residue representations are refined through a **Transformer encoder layer**. This is the same self-attention mechanism used in BERT and GPT:

- Each residue computes "queries" and "keys" to determine which other residues are most relevant
- It then takes a weighted average of "values" from all residues
- This allows long-range dependencies (residues far apart in sequence but functionally related can exchange information)

**Code location:** `enzymeforge/models/components.py`, lines 60-72 (`CrossAttentionBlock`)

### Step 5: Cofactor Cross-Attention (Optional)

This is the **key architectural innovation** of EnzymeForge. In standard cross-attention:
- **Queries** = protein residue features (what the protein "asks")
- **Keys/Values** = cofactor embeddings (what the cofactor "answers")

Each protein residue can selectively attend to cofactor information. A residue near a bound NAD+ molecule will learn to incorporate that signal, while a residue far from any cofactor will learn to use a default "no cofactor" embedding.

This is fundamentally different from just concatenating cofactor features (Step 3). Concatenation treats cofactor as a static feature; cross-attention allows dynamic, position-dependent interaction between protein and cofactor.

**Code location:** `enzymeforge/models/components.py`, lines 75-162 (`CofactorCrossAttention`)

### Step 6: Pooling

So far, we have per-residue features `[B, L, 256]` (B = batch size, L = protein length). But we need a single vector per protein to classify its EC number. Two options:

**Masked mean pooling** (default): Average all residue vectors, ignoring padding positions.

**Cofactor-aware pooling** (optional): Learn attention weights conditioned on cofactor context. Residues near cofactors (often the catalytic site) get higher weight. This focuses the pooled representation on the functionally important parts of the protein.

**Code location:** `enzymeforge/models/components.py`, lines 165-214 (`CofactorAwarePooling`)

### Step 7: Classification

The pooled 256-dimensional protein vector goes through a classification head that outputs logits (raw scores) for each of the ~5,100 EC classes.

Three classification strategies:

**Flat classifier** (default): A simple MLP `[256 -> 128 -> num_classes]`.

**Cosine classifier**: Uses cosine similarity between the protein vector and learned class prototypes, with a learnable temperature. Prevents common classes from dominating rare ones by normalizing weight magnitudes.

**Hierarchical classifier** (HierarchicalECHead): Predicts EC level-by-level. First predicts level 1 (7 classes), then level 2 conditioned on level 1, then level 3 conditioned on level 2, etc. This enforces consistency -- the model can't predict `3.1.1.7` without first predicting `3`.

**Code location:**
- Flat: `enzymeforge/models/enzymeforge.py`, lines 352-360
- Cosine: `enzymeforge/models/components.py`, lines 396-432 (`CosineClassifier`)
- Hierarchical: `enzymeforge/models/components.py`, lines 317-393 (`HierarchicalECHead`)

---

## 5. Model Variants: Six Configurations

The architecture described above is configurable. Six variants have been implemented, each testing a different hypothesis:

### Variant Comparison Table

| Variant | Sequence | Structure | Cofactor | Fusion | Special | What It Tests |
|---------|:--------:|:---------:|:--------:|--------|---------|---------------|
| **baseline** | Yes | Yes | **No** | concat | -- | Performance WITHOUT cofactor (the control) |
| **enzymeforge** | Yes | Yes | Yes (linear) | concat | Cosine classifier | Does cofactor help? (core hypothesis) |
| **enzymeforge_v3_crossattn** | Yes | Yes | Yes (linear) | gated | Cross-attention + cofactor-aware pooling | Does HOW you integrate cofactor matter? |
| **enzymeforge_v4** | Yes | Yes | Yes (sparse) | gated | All of the above + hierarchical head + mixup | Best data-driven design |
| **seq_only** | Yes | **No** | **No** | -- | -- | Does 3D structure help at all? |
| **mechsplit_robust** | Yes | **No** | Yes (linear) | gated | Cross-attention + cofactor-aware pooling | Dropping structure helps on MechSplit |

### What Each Variant Tells Us

1. **baseline vs enzymeforge:** The only difference is adding cofactor features (~5,000 extra parameters). If `enzymeforge` wins, cofactors are genuinely informative.

2. **enzymeforge vs v3_crossattn:** Same cofactor information, different integration method (concat vs cross-attention). Tests whether the integration *architecture* matters, or just having the data is enough.

3. **enzymeforge_v4:** Addresses specific data challenges:
   - 84% cofactor sparsity -> SparseCofactorEncoder (learns per-type importance)
   - 37% singleton EC classes -> HierarchicalECHead (shares info across EC levels)
   - Overfitting gap -> Stronger dropout + mixup augmentation

4. **seq_only vs baseline:** If they perform similarly, 3D structure adds little value and the sequence embedding already captures structural information.

5. **mechsplit_robust:** A surprising finding from automated experiments: on MechSplit, dropping the structure branch *improves* generalization. This suggests that GearNet may overfit to structural patterns that don't transfer to novel mechanisms.

**Code location:** `enzymeforge/models/enzymeforge.py`, lines 101-195 (`VARIANT_PRESETS` dictionary)

---

## 6. The Data Pipeline: From Raw Files to Training Batches

### 6.1 Where the Data Comes From

```
CLEAN Benchmark CSVs  -->  ~120K protein records with EC labels
       (from Yu et al., 2023)

PDB / AlphaFold       -->  3D backbone coordinates [L, 5, 3]

AlphaFill              -->  Per-residue cofactor features [L, 21]

ProtTrans / ESM-C      -->  Sequence embeddings [L, 1024 or 1152]

M-CSA Database         -->  734 mechanism-annotated enzymes for MechSplit
```

### 6.2 Processed Data Format

All raw data is pre-processed by a Jupyter notebook (`enzymeforge_data_processing.ipynb`) into pickle files stored in `data/enzymeforge/processed/`:

| File | What It Contains | Format |
|------|-----------------|--------|
| `clean_records.pkl` | Protein IDs, sequences, EC labels, split assignments | List of dicts |
| `ec_mapping.pkl` | EC string <-> integer index mapping | `{ec_to_idx, idx_to_ec, num_classes}` |
| `all_structures.pkl` | 3D coordinates per protein | `{protein_id: (tensor [L,5,3], pdb_sequence)}` |
| `all_cofactors.pkl` | Cofactor features per protein | `{protein_id: tensor [L, 21]}` |
| `embeddings_pt/` | Sequence embeddings (one file per protein) | Individual `.pt` files |
| `mechsplit.pkl` | Train/test protein lists for MechSplit | `{train_entries, test_entries}` |

### 6.3 Lazy Embedding Loading

The full set of embeddings is ~2.4 GB. Loading everything into RAM at once would be wasteful. The `LazyEmbeddingDict` class loads individual `.pt` files on demand and keeps the 10,000 most recently accessed ones in an LRU cache. This is transparent to the rest of the code -- it behaves like a regular Python dictionary.

**Code location:** `enzymeforge/train/data_loader_ec.py`, lines 31-88

### 6.4 The Dataset and Collation

`EnzymeForgeDataset` is a standard PyTorch Dataset. For each protein, it:
1. Loads the sequence embedding from the lazy dict
2. Loads the 3D structure coordinates
3. **Aligns** the embedding to the structure (PDB structures may cover only part of the full sequence)
4. Loads cofactor features (or zeros if unavailable)
5. Returns a tuple: `(embedding, ec_label, mask, structure, cofactor_features)`

**Variable-length handling:** Proteins have different lengths (L varies from ~50 to ~1000+). The `enzymeforge_collate_fn` pads all tensors in a batch to the same maximum length and creates a mask tensor to indicate which positions are real vs padding.

**Code location:** `enzymeforge/train/data_loader_ec.py`, lines 90-215

### 6.5 Two Evaluation Splits

**Standard Split** (CLEAN benchmark):
- Train: ~58,600 proteins (80% for training, 20% for validation)
- Test: 541 proteins (392 from NEW + 149 from Price database)
- Limitation: sequence-similar enzymes can appear in both train and test

**MechSplit** (our contribution):
- 734 enzymes from the M-CSA database with annotated catalytic mechanisms
- Entire mechanism clusters are assigned to train or test
- Forces generalization to truly novel chemistry
- Models typically drop 15-30% performance vs the standard split

---

## 7. Training: How the Model Learns

### 7.1 The Training Loop

Each training epoch:
1. **Forward pass:** Feed a batch through the model, get EC class logits
2. **Compute loss:** Compare predictions to ground truth using focal loss
3. **Backward pass:** Compute gradients (how much each parameter should change)
4. **Update weights:** Apply gradients via the AdamW optimizer
5. **Validate:** Run the model on the validation set (no gradient updates)
6. **Checkpoint:** Save the model if validation macro-F1 improved
7. **Early stopping:** If no improvement for 12 epochs, stop training

### 7.2 Loss Functions

**Why not just use cross-entropy?** The dataset is extremely imbalanced -- some EC classes have thousands of examples, others have just one. Standard cross-entropy would optimize for common classes and ignore rare ones.

**Focal Loss** (the default) addresses this by down-weighting easy/common examples:

```
Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)
```

- `p_t` = model's predicted probability for the correct class
- When `p_t` is high (easy example), `(1 - p_t)^gamma` becomes very small, reducing its loss contribution
- When `p_t` is low (hard example), the loss stays large, forcing the model to focus on it
- `alpha = 0.25`, `gamma = 2.0` (defaults)

Additionally, **class weights** based on effective number of samples (Cui et al., CVPR 2019) give higher weight to rare classes. This prevents the 37% of singleton EC classes from being ignored.

Other loss functions available (configured via `loss_type` in the config):
- **sigmoid_focal_bce**: Treats each EC class as an independent binary problem (can predict multiple ECs)
- **hierarchical_ec_loss**: Computes focal loss at each EC hierarchy level with increasing weight for finer levels
- **mixup_ec_focal_loss**: For mixup-augmented batches (interpolates between two samples)
- **supcon_loss**: Supervised contrastive loss (pulls same-class embeddings together in embedding space)

**Code location:** `enzymeforge/train/losses.py` (276 lines, 6 loss functions)

### 7.3 Key Training Techniques

| Technique | What It Does | Why |
|-----------|-------------|-----|
| **Mixed precision (AMP)** | Uses float16 for forward pass, float32 for loss | 2x faster, uses less GPU memory |
| **Gradient accumulation** (16 steps) | Accumulates gradients over 16 mini-batches before updating | Effective batch size = 4 x 16 = 64, without needing 64 samples in GPU memory |
| **Gradient clipping** (max_norm=1.0) | Caps gradient magnitude | Prevents training instability from rare large gradients |
| **Cosine annealing LR** | Learning rate decreases following a cosine curve | Smooth convergence, avoids overshooting |
| **Linear warmup** (3 epochs) | LR ramps up from near-zero to target over 3 epochs | Prevents early training instability |
| **Early stopping** (patience=12) | Stops if no macro-F1 improvement for 12 epochs | Prevents overfitting, saves compute |
| **Cofactor dropout** (0.2-0.3) | Randomly zeros cofactor features during training | Prevents over-reliance on cofactor signal; handles missing AlphaFill data |
| **Mixup** (v4 only, alpha=0.2) | Blends two samples: `lam*sample_A + (1-lam)*sample_B` | Data augmentation for regularization |

### 7.4 Two-Stage Training

After the main training loop finishes, an optional **Stage 2** runs for 5 more epochs:
1. **Freeze** all model parameters except the classifier head
2. Create a **class-balanced sampler** (each EC class is equally likely to be sampled)
3. Retrain only the classifier at 10x lower learning rate

This is based on [Kang et al., ICLR 2020](https://arxiv.org/abs/1910.09217): the idea is that the backbone learns good representations during Stage 1, but the classifier becomes biased toward common classes. Stage 2 rebalances the classifier without disrupting the learned representations.

**Code location:** `enzymeforge/train/train_enzymeforge.py`, lines 584-701

---

## 8. Evaluation: Measuring Performance

### 8.1 Metrics

| Metric | What It Measures | Interpretation |
|--------|-----------------|----------------|
| **Macro-F1** (primary) | Average F1 score across all EC classes | Treats rare and common classes equally. THE metric we optimize for. |
| **Accuracy** | % of proteins correctly classified | Biased toward common classes (a model predicting only the top class could get high accuracy) |
| **F1-max** | Highest per-class F1 score | Shows best-case performance |
| **Top-k accuracy** (k=1,3,5) | % where the correct class is in the top k predictions | Useful when multiple EC classes are plausible |
| **Macro AUROC** | Average area under ROC curve | Measures ranking quality (can the model distinguish classes at all thresholds?) |

**Why macro-F1?** With 5,100 classes, many of which have 1-5 examples, accuracy would be dominated by the few classes with thousands of examples. Macro-F1 gives equal weight to every class, rewarding models that handle the long tail well.

### 8.2 Current Results (As of March 25, 2026)

Two experiments are actively running on the standard split:

| Metric | baseline | enzymeforge_v4 |
|--------|----------|----------------|
| Best Macro-F1 | **0.2597** | 0.2404 |
| Best Accuracy | 0.8722 | **0.8791** |
| Best Val Loss | 0.3902 | **0.2800** |

These are preliminary (both still training). The remaining 9 runs (including MechSplit evaluations) are queued.

**Code location:** `enzymeforge/evaluate/evaluate.py` (269 lines)

---

## 9. Code Map: Where Everything Lives

```
EnzymeML/
|
|-- enzymeforge/                          # Main package
|   |-- models/
|   |   |-- components.py    (434 lines)  # Building blocks (GearNet, attention, encoders, classifiers)
|   |   |-- enzymeforge.py   (459 lines)  # Main model (BridgeNet fusion, variant presets, predictor)
|   |
|   |-- train/
|   |   |-- train_enzymeforge.py (760 lines)  # Training loop (optimizer, validation, checkpointing)
|   |   |-- data_loader_ec.py    (632 lines)  # Dataset, lazy loading, collation, split builders
|   |   |-- losses.py            (276 lines)  # All loss functions
|   |
|   |-- evaluate/
|   |   |-- evaluate.py      (269 lines)  # Load checkpoint, run inference, compute metrics
|   |   |-- statistics.py    (585 lines)  # Detailed per-class statistics
|   |
|   |-- utils/
|   |   |-- features_extractors.py (108 lines)  # Adjacency matrix, sequence-structure alignment
|   |
|   |-- configs/
|       |-- enzymeforge_config.yaml  (96 lines)  # Main configuration file
|
|-- autoresearch/                         # Autonomous optimization experiments
|   |-- train.py             (377 lines)  # Simplified training for automated sweeps
|   |-- prepare.py           (462 lines)  # Ground-truth data loading and evaluation (READ ONLY)
|
|-- data/enzymeforge/processed/           # Pre-processed data (pickle files + embeddings)
|-- dataset/ec_numbers/                   # Raw CLEAN benchmark CSVs
```

### File-by-File Summary

| File | Role | Key Classes/Functions |
|------|------|----------------------|
| **components.py** | Neural network building blocks | `GearNet` (graph message passing), `CrossAttentionBlock` (self-attention), `CofactorCrossAttention` (protein-cofactor attention), `CofactorAwarePooling` (weighted pooling), `SparseCofactorEncoder` (handles 84% sparsity), `HierarchicalECHead` (4-level EC classifier), `CosineClassifier` (normalized classifier) |
| **enzymeforge.py** | Model assembly and variant presets | `BridgeNetConcat` (concat fusion), `BridgeNetGated` (gated fusion), `VARIANT_PRESETS` (6 variant configs), `EnzymeForgePredictor` (the full model) |
| **train_enzymeforge.py** | Training orchestration | `train()` (main loop), `validate()` (eval pass), `compute_metrics()` (F1, accuracy), `compute_class_weights()` (class balancing), `build_scheduler()` (LR schedule), `mixup_data()` (data augmentation) |
| **data_loader_ec.py** | Data loading and batching | `LazyEmbeddingDict` (memory-efficient loading), `EnzymeForgeDataset` (per-sample processing), `enzymeforge_collate_fn` (batch padding), `create_dataloaders()` (builds train/val/test loaders) |
| **losses.py** | Loss functions | `ec_focal_loss()` (main loss), `hierarchical_ec_loss()` (per-level loss), `sigmoid_focal_bce()` (multi-label), `supcon_loss()` (contrastive), `mixup_ec_focal_loss()` (mixup) |
| **evaluate.py** | Evaluation pipeline | `load_checkpoint()`, `evaluate_loader()`, `_compute_full_metrics()` (per-class F1, AUROC) |
| **features_extractors.py** | Low-level utilities | `get_adjacency_matrix()` (CA-CA distances -> binary graph), `align_embedding_to_structure()` (handle length mismatches) |

---

## 10. Running the Code

### Prerequisites

```bash
pip install -r enzymeforge/requirements.txt
```

### Train a Model

```bash
# Train the baseline (no cofactor) on the standard split
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split standard --variant baseline --device cuda:0

# Train the core EnzymeForge model (with cofactor)
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split standard --variant enzymeforge --device cuda:0

# Train on MechSplit benchmark
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split mechsplit --variant enzymeforge_v4 --device cuda:0
```

### Evaluate a Checkpoint

```bash
python enzymeforge/evaluate/evaluate.py \
  --checkpoint enzymeforge/checkpoints/baseline/standard/seed_42/best.pt \
  --device cuda:0
```

### Key Configuration Knobs

Edit `enzymeforge/configs/enzymeforge_config.yaml` to change:

| Setting | Default | What It Controls |
|---------|---------|-----------------|
| `train.batch_size` | 4 | Samples per GPU step (keep small due to variable-length padding) |
| `train.lr` | 0.0001 | Learning rate |
| `train.patience` | 12 | Early stopping patience (epochs without improvement) |
| `train.grad_accum_steps` | 16 | Gradient accumulation steps (effective batch = 4 x 16 = 64) |
| `model.embed_dim` | 256 | Internal feature dimension (all modalities projected to this) |
| `model.gearnet_steps` | 1 | Message passing rounds in GearNet |
| `scheduler.warmup_epochs` | 3 | LR warmup period |

---

## 11. Glossary

| Term | Definition |
|------|-----------|
| **Adjacency matrix** | A square matrix where entry (i,j) = 1 if residues i and j are physically close (within 8 Angstroms). Used by GearNet. |
| **AlphaFill** | A tool that computationally transplants cofactor molecules into predicted protein structures, giving per-residue cofactor annotations. |
| **AMP (Automatic Mixed Precision)** | A PyTorch feature that uses float16 for speed-critical operations and float32 for numerically sensitive ones. |
| **Batch** | A group of samples processed together. Batch size 4 means 4 proteins are processed simultaneously. |
| **BridgeNet** | The fusion module that combines sequence, structure, and cofactor features into a single representation. |
| **CLEAN** | A contrastive-learning-based benchmark for enzyme function prediction (Yu et al., 2023). |
| **Cofactor** | A non-protein chemical helper (e.g., NAD+, ATP, heme) required for an enzyme's catalytic activity. |
| **Cross-attention** | An attention mechanism where queries come from one source (protein) and keys/values from another (cofactor). |
| **EC number** | Enzyme Commission number -- a 4-level hierarchical classification of enzyme function (e.g., 1.1.1.1). |
| **Embedding** | A learned numerical vector representation of a discrete input (amino acid, word, etc.). |
| **Epoch** | One complete pass through the entire training dataset. |
| **ESM-C** | A protein language model from Meta AI that produces per-residue embeddings (1152-dimensional). |
| **F1 score** | The harmonic mean of precision and recall: `2 * (precision * recall) / (precision + recall)`. |
| **Focal loss** | A modified cross-entropy loss that down-weights easy examples to focus learning on hard ones. |
| **GearNet** | A graph neural network that propagates information between spatially close residues via message passing on the adjacency graph. |
| **Gradient accumulation** | Summing gradients over multiple mini-batches before updating weights, simulating a larger batch size. |
| **GRU (Gated Recurrent Unit)** | A type of recurrent neural network cell that controls information flow via update and reset gates. |
| **LayerNorm** | A normalization technique that standardizes activations across the feature dimension, stabilizing training. |
| **Logits** | Raw model outputs before applying softmax or sigmoid. Higher logit = model is more confident in that class. |
| **Macro-F1** | The average F1 score across all classes, treating each class equally regardless of its frequency. |
| **MechSplit** | Our mechanism-clustered benchmark that tests generalization to enzymes with truly novel catalytic mechanisms. |
| **Message passing** | The core operation in graph neural networks: nodes exchange information with their neighbors in the graph. |
| **Mixup** | A data augmentation technique that creates synthetic training examples by interpolating between two real samples. |
| **Padding** | Adding zeros to shorter sequences so all proteins in a batch have the same length. The mask tensor indicates which positions are real. |
| **Pooling** | Reducing per-residue features `[L, 256]` to a single protein-level vector `[256]`, typically by averaging. |
| **ProtTrans** | A protein language model (T5-based) that produces per-residue embeddings (1024-dimensional). |
| **Residue** | A single amino acid within a protein chain. A protein of length L has L residues. |
| **Self-attention** | An attention mechanism where queries, keys, and values all come from the same input sequence. |
| **Softmax** | A function that converts raw logits into a probability distribution (all values between 0 and 1, summing to 1). |
| **Tensor** | A multi-dimensional array. `[B, L, D]` means batch_size x sequence_length x feature_dimension. |
| **Transformer** | A neural network architecture based on self-attention, originally from "Attention Is All You Need" (2017). |

---

*This guide reflects the codebase as of March 26, 2026. The project is ~45% complete, with data pipeline and architecture finalized and experiments in progress.*
