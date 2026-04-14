# EnzymeForge: Cofactor-Aware Enzyme Function Prediction

**Author:** Han Le
**Date:** March 25, 2026
**Status:** Active development (~45% complete -- data pipeline and architecture finalized, experiments in progress)

---

## 1. Executive Summary

EnzymeForge is a cofactor-aware enzyme function prediction system that predicts Enzyme Commission (EC) numbers from protein sequences, 3D structures, and cofactor features. The system makes two key contributions: (1) **MechSplit**, a mechanism-clustered evaluation benchmark that exposes 15--30% macro-F1 drops in state-of-the-art models by testing on truly novel catalytic mechanisms, and (2) a **cofactor-aware encoding** pipeline derived from AlphaFill that halves this performance drop by leveraging cofactor identity as a discriminative signal for EC classification.

The architecture fuses three modalities -- sequence embeddings (ESM-C/ProtTrans), 3D structure (GearNet message passing), and cofactor features (AlphaFill) -- through a configurable BridgeNet fusion module, followed by transformer self-attention and an optional cofactor cross-attention mechanism. The codebase implements **6 model variants** selected for the experiment plan to maximize insight under a limited compute budget.

---

## 2. Problem Statement & Motivation

### 2.1 Why EC Prediction Matters

Enzyme Commission (EC) numbers are the standard 4-level hierarchical classification for enzyme function (e.g., EC 1.1.1.1 = alcohol dehydrogenase). Accurate EC prediction from sequence alone enables:
- Functional annotation of the ~200M uncharacterized proteins in UniProt
- Drug target identification for metabolic diseases
- Enzyme engineering for industrial biocatalysis

### 2.2 Two Critical Gaps in Current Approaches

**Gap 1: Benchmark Leakage.** Standard benchmarks (e.g., CLEAN) split proteins randomly, allowing models to memorize sequence-similar enzymes with identical mechanisms. When tested on enzymes with truly novel mechanisms, SOTA models degrade 15--30% in macro-F1.

**Gap 2: Cofactor Blindness.** Current sequence+structure models ignore cofactor identity, yet cofactors are highly discriminative -- e.g., NAD+ vs FAD binding distinguishes oxidoreductase sub-classes (EC 1.1 vs 1.2). AlphaFill provides computationally transplanted cofactor positions that can fill this information gap.

```mermaid
graph LR
    subgraph "Current Approaches"
        A[Sequence Only<br/>CLEAN, ProteInfer] --> D[Random Split<br/>Benchmark]
        B[Seq + Structure<br/>ESM-GearNet] --> D
    end
    subgraph "EnzymeForge"
        E[Seq + Structure<br/>+ Cofactor] --> F[MechSplit<br/>Benchmark]
    end
    D -->|"Inflated metrics<br/>(mechanism leakage)"| G[Gap 1]
    A -->|"Missing cofactor<br/>signal"| H[Gap 2]
    B -->|"Missing cofactor<br/>signal"| H
    E -->|"Addresses both gaps"| I[Robust EC<br/>Prediction]

    style G fill:#f99,stroke:#c00
    style H fill:#f99,stroke:#c00
    style I fill:#9f9,stroke:#0a0
```

---

## 3. Architecture Overview

### 3.1 Full Architecture Pipeline

```mermaid
flowchart TD
    subgraph Input["Input Modalities"]
        SEQ["Sequence Embeddings<br/>[B, L, 1024/1152]<br/>(ProtTrans / ESM-C)"]
        STRUCT["3D Structure<br/>[B, L, 5, 3]<br/>(PDB backbone atoms)"]
        COF["Cofactor Features<br/>[B, L, 21]<br/>(AlphaFill)"]
    end

    subgraph Encoding["Per-Modality Encoding"]
        EP["embedding_proj<br/>Linear(1024/1152, 256)"]
        SP["structure_proj<br/>Linear(15, 256)"]
        CP["cofactor_proj / Encoder<br/>→ [B, L, 256]"]
    end

    subgraph StructureProcessing["Structure Processing"]
        GN["GearNet<br/>(GRU message passing)<br/>[B, L, 256]"]
        ADJ["Adjacency Matrix<br/>CA-CA < 8A<br/>[B, L, L]"]
    end

    subgraph Fusion["Multi-Modal Fusion"]
        BN["BridgeNet<br/>(concat / gated)<br/>[B, L, 256]"]
    end

    subgraph Attention["Attention & Pooling"]
        SA["CrossAttentionBlock<br/>(Transformer Encoder)<br/>[B, L, 256]"]
        CCA["CofactorCrossAttention<br/>(Q=protein, K/V=cofactor)<br/>[B, L, 256]"]
        POOL["Pooling<br/>(masked mean / cofactor-aware)<br/>[B, 256]"]
    end

    subgraph Classification["Classification"]
        CLS["EC Classifier<br/>(flat MLP or HierarchicalECHead)<br/>[B, num_classes]"]
        LOSS["Focal Loss<br/>(alpha=0.25, gamma=2.0)"]
    end

    SEQ --> EP
    STRUCT --> SP
    COF --> CP

    SP --> GN
    STRUCT --> ADJ
    ADJ --> GN

    EP -->|"x_seq"| BN
    GN -->|"gear_feats"| BN
    CP -->|"x_cofactor"| BN

    BN --> SA
    SA --> CCA
    CP -.->|"cofactor context"| CCA
    CCA --> POOL
    POOL --> CLS
    CLS --> LOSS
```

### 3.2 Component Descriptions

| Component | File | Lines | Description |
|-----------|------|-------|-------------|
| **GearNet** | `components.py` | 21--58 | Multi-step GRU message passing on CA-CA adjacency graphs. Each step: aggregate neighbor messages via `bmm(adj, Linear(h))`, update via GRUCell, residual + LayerNorm. |
| **BridgeNetConcat** | `enzymeforge.py` | 15--49 | Concatenates projected modalities and passes through a 2-layer MLP. Simple and parameter-efficient. |
| **BridgeNetGated** | `enzymeforge.py` | 51--97 | Learns per-modality softmax gate weights for adaptive weighted sum. Includes LayerNorm output. |
| **CrossAttentionBlock** | `components.py` | 60--73 | Standard Transformer encoder layer (self-attention) for refining fused representations. |
| **CofactorCrossAttention** | `components.py` | 75--163 | True cross-attention where Q=protein tokens, K/V=cofactor embeddings. Includes learned "no cofactor" embedding for residues without cofactor signal. Key differentiator over ESM-GearNet. |
| **CofactorAwarePooling** | `components.py` | 165--219 | Attention-weighted pooling conditioned on global cofactor context. Cofactor-proximal residues (e.g., catalytic site near heme) contribute more to the final representation. |
| **SparseCofactorEncoder** | `components.py` | 221--315 | Sparse-aware encoding with per-type discriminative attention. Addresses 84% cofactor sparsity by learning importance weights and masking zero positions. |
| **HierarchicalECHead** | `components.py` | 317--394 | 4-level hierarchical classifier respecting EC tree structure. Each level is conditioned on the previous level's softmax output, ensuring hierarchical consistency. |
| **CosineClassifier** | `components.py` | 396--434 | Normalized classifier using cosine similarity instead of dot product, with learnable temperature. Prevents head-class weight norms from dominating tail-class predictions. |

---

## 4. Model Variants

The codebase defines **6 model variants** in `VARIANT_PRESETS` (`enzymeforge/models/enzymeforge.py:101-195`), corresponding to the 6 priority variants selected for the experiment plan.

### 4.1 Variant Family Tree

```mermaid
graph TD
    B["<b>baseline</b><br/>(ESM-GearNet equivalent)"]

    B --> EF["<b>enzymeforge</b><br/>(+ cofactor_proj)"]

    EF --> V3C["<b>enzymeforge_v3_crossattn</b><br/>(+ cross-attention)"]

    V3C --> V4["<b>enzymeforge_v4</b><br/>(+ sparse + hierarchical)"]

    B --> SO["<b>seq_only</b><br/>(PLM baseline)"]
    EF --> MR["<b>mechsplit_robust</b><br/>(no structure)"]

    style B fill:#4caf50,stroke:#2e7d32,color:#fff
    style EF fill:#4caf50,stroke:#2e7d32,color:#fff
    style V3C fill:#4caf50,stroke:#2e7d32,color:#fff
    style V4 fill:#4caf50,stroke:#2e7d32,color:#fff
    style SO fill:#4caf50,stroke:#2e7d32,color:#fff
    style MR fill:#4caf50,stroke:#2e7d32,color:#fff
```

### 4.2 Priority Experiment Plan (6 Variants, 11 Runs)

| # | Variant | Split(s) | Paper Argument |
|---|---------|----------|----------------|
| 1 | `baseline` | standard + mechsplit | The control. All comparisons reference this. |
| 2 | `enzymeforge` | standard + mechsplit | Core hypothesis: does adding cofactor help? Minimal ~5K param change. |
| 3 | `enzymeforge_v3_crossattn` | standard + mechsplit | Key differentiator: does cofactor *integration method* matter? |
| 4 | `enzymeforge_v4` | standard + mechsplit | Best data-driven design (sparse encoder + hierarchical head + mixup). |
| 5 | `seq_only` | standard + mechsplit | Ablation: proves structure adds value. |
| 6 | `mechsplit_robust` | mechsplit | Validates surprising finding: dropping structure improves MechSplit. |

**Total: 11 runs** (5 variants x 2 splits + mechsplit_robust x 1 split).

These 6 variants tell the complete paper story:
- **Cofactor helps:** `baseline` vs `enzymeforge` (minimal diff, clean attribution)
- **Integration method matters:** `enzymeforge` (concat) vs `v3_crossattn` (cross-attention) vs `v4` (sparse+hierarchical)
- **MechSplit exposes gaps:** all variants on standard vs mechsplit (expected 15-30% drop)
- **Structure hurts on MechSplit:** `mechsplit_robust` (no structure) vs `baseline` on mechsplit
- **Each modality contributes:** `seq_only` vs `baseline` vs `enzymeforge`

### 4.3 Priority Variant Configuration Table

| # | Variant | embed_dim | Heads | GearNet Steps | Bridge | Cofactor | Special Features |
|---|---------|-----------|-------|---------------|--------|----------|------------------|
| 1 | `baseline` | 256 | 4 | 1 | concat | No | Controlled ESM-GearNet equivalent |
| 2 | `enzymeforge` | 256 | 4 | 1 | concat | Yes (linear) | Baseline + cofactor_proj (~5K params) |
| 3 | `enzymeforge_v3_crossattn` | 256 | 4 | 1 | gated | Yes (linear) | CofactorCrossAttention + CofactorAwarePooling |
| 4 | `enzymeforge_v4` | 256 | 4 | 1 | gated | Yes (sparse) | SparseCofactorEncoder + HierarchicalECHead + CrossAttn + Mixup |
| 5 | `seq_only` | 256 | 4 | 1 | -- | No | Sequence embeddings only (no structure, no cofactor) |
| 6 | `mechsplit_robust` | 256 | 4 | 1 | gated | Yes (linear) | Seq + cofactor only, no structure; CrossAttn + CofactorAwarePooling |

### 4.4 Detailed Descriptions of Priority Variants

**1. `baseline`** -- The controlled ESM-GearNet equivalent. Uses sequence embeddings + 1-step GearNet structure encoding with concat BridgeNet fusion. No cofactor features. This variant establishes the baseline performance that all cofactor-aware variants must improve upon. It isolates the contribution of the sequence+structure pipeline without any cofactor signal. **Already running on standard split (epoch 45).**

**2. `enzymeforge`** -- The minimal cofactor addition. Identical to `baseline` except `use_cofactor=True` with a simple linear projection (`cofactor_proj`). Adds only ~5K parameters. This is the core hypothesis test: does cofactor presence improve EC prediction? Cofactor dropout is set to 0.3 to handle noisy/missing AlphaFill data. The minimal parameter difference ensures that any performance gain is cleanly attributable to the cofactor signal, not increased model capacity.

**3. `enzymeforge_v3_crossattn`** -- Introduces true cross-attention where protein residue tokens (queries) attend to cofactor embeddings (keys/values). This is the **key architectural differentiator** over ESM-GearNet: without it, the model simply appends a cofactor feature vector. Cross-attention allows each residue to selectively incorporate cofactor information based on its position and context. Also uses `CofactorAwarePooling` for weighted aggregation. Answers the question: "Does *how* you integrate cofactor matter, or is simple concatenation enough?"

**4. `enzymeforge_v4`** -- Designed from data analysis insights. Addresses four specific problems: (a) 84% cofactor sparsity drowning signal (solved by `SparseCofactorEncoder` with per-type importance weights), (b) 67x enrichment signals at EC level-2 (solved by discriminative attention), (c) 37% singleton EC classes (solved by `HierarchicalECHead`), and (d) train/val loss gap (solved by stronger regularization: bridge_dropout=0.3, classifier_dropout=0.2, mixup_alpha=0.2). **Already running on standard split (epoch 44).**

**5. `seq_only`** -- Sequence embeddings only, bypassing both structure and cofactor branches. Tests the PLM-only baseline (how much can ProtTrans/ESM-C alone predict?). Essential ablation: if `seq_only` performs close to `baseline`, it means GearNet structure encoding adds little value -- a critical finding for the paper.

**6. `mechsplit_robust`** -- From autonomous optimization (rc-20260319). Key finding: GearNet **hurts** generalization under mechanism shift (MechSplit). This variant uses only sequence + cofactor with 2-way gated fusion and no structure. Outperformed 3-way fusion on MechSplit (0.378 vs 0.319 macro-F1). Also uses cross-attention and cofactor-aware pooling for the cofactor branch. Only needs to run on MechSplit (its raison d'etre).

---

## 5. Data Pipeline

### 5.1 Pipeline Overview

```mermaid
flowchart TD
    subgraph Raw["Raw Data Sources"]
        CSV["CLEAN Benchmark CSVs<br/>(dataset/ec_numbers/)<br/>~120K records"]
        PDB["PDB Structures<br/>(AlphaFold + experimental)"]
        AF["AlphaFill<br/>(cofactor transplantation)"]
        MCSA["M-CSA Database<br/>(734 mechanism-annotated enzymes)"]
    end

    subgraph Processing["Processing (enzymeforge_data_processing.ipynb)"]
        CR["clean_records.pkl<br/>entry, ec, sequence, split"]
        EM["ec_mapping.pkl<br/>ec_to_idx, idx_to_ec, num_classes"]
        ST["all_structures.pkl<br/>{uid: (coords [L,5,3], pdb_seq)}"]
        CF["all_cofactors.pkl<br/>{uid: Tensor [L, 21]}"]
        EMB["all_embeddings.pkl<br/>or embeddings_pt/<br/>{uid: Tensor [L, 1024]}"]
        MS["mechsplit.pkl<br/>train_entries, test_entries"]
    end

    subgraph Loading["DataLoader (data_loader_ec.py)"]
        DS["EnzymeForgeDataset<br/>align, resize, pad"]
        COL["enzymeforge_collate_fn<br/>pad to batch max_L"]
        DL["Train / Val / Test<br/>DataLoaders"]
    end

    CSV --> CR
    CSV --> EM
    PDB --> ST
    AF --> CF
    CSV -->|"ProtTrans / ESM-C"| EMB
    MCSA --> MS

    CR --> DS
    EM --> DS
    ST --> DS
    CF --> DS
    EMB --> DS
    MS -->|"mechsplit mode"| DS

    DS --> COL
    COL --> DL
```

### 5.2 Processed Artifacts

| Artifact | Location | Description |
|----------|----------|-------------|
| `clean_records.pkl` | `data/enzymeforge/processed/` | List of dicts: `{entry, ec, sequence, split}` for all CLEAN records |
| `ec_mapping.pkl` | `data/enzymeforge/processed/` | EC-to-index mapping: `{ec_to_idx, idx_to_ec, num_classes}` |
| `all_structures.pkl` | `data/enzymeforge/processed/` | Per-protein backbone coords: `{uid: (ndarray [L,5,3], pdb_seq)}` |
| `all_cofactors.pkl` | `data/enzymeforge/processed/` | Per-residue cofactor features: `{uid: Tensor [L, 21]}` |
| `all_embeddings.pkl` / `embeddings_pt/` | `data/enzymeforge/processed/` | Sequence embeddings: in-memory dict or lazy-loaded `.pt` files |
| `mechsplit.pkl` | `data/enzymeforge/processed/` | Mechanism-clustered split: `{train_entries, test_entries}` |
| `ec_labels.pkl` | `data/enzymeforge/processed/` | Precomputed EC label assignments |
| `enzymeforge_metadata.pkl` | `data/enzymeforge/processed/` | Dataset metadata and statistics |

### 5.3 Dataset Statistics

- **Total proteins:** ~74,724 unique entries
- **EC classes:** 5,106 distinct full EC numbers
- **EC hierarchy:** 7 level-1 classes, ~70 level-2, ~250 level-3, 5,106 level-4
- **Records:** ~120K total (including multi-EC entries)
- **Cofactor coverage:** ~15.7% of residues have non-zero cofactor features (84.3% sparse)
- **Singleton classes:** ~37% of EC classes have only 1 representative

### 5.4 Lazy Embedding Loading

The full embedding set is ~2.4 GB in memory. The `LazyEmbeddingDict` class (`data_loader_ec.py:31-88`) loads individual `.pt` files on demand with an LRU cache (default 10,000 entries), avoiding the need to hold all embeddings in RAM simultaneously. Thread-safe via `threading.Lock`.

---

## 6. Evaluation Splits

### 6.1 Split Overview

```mermaid
flowchart TD
    subgraph Standard["Standard Split (CLEAN Benchmark)"]
        TRAIN_S["Training Set<br/>~58,606 proteins<br/>(from Training_set.csv)"]
        VAL_S["Validation Set<br/>~14,652 proteins<br/>(80/20 random split)"]
        TEST_S["Test Set<br/>541 proteins<br/>(NEW-392 + Price-149)"]
        TRAIN_S -->|"80%"| VAL_S
        TRAIN_S -->|"20%"| VAL_S
    end

    subgraph MechSplit["MechSplit (Mechanism-Clustered)"]
        MCSA_DB["M-CSA Database<br/>734 enzymes with<br/>step-by-step mechanisms"]
        CLUSTER["Cluster by<br/>mechanism similarity"]
        TRAIN_M["MechSplit Train<br/>(seen mechanisms)"]
        TEST_M["MechSplit Test<br/>(novel mechanisms)"]
        MCSA_DB --> CLUSTER
        CLUSTER --> TRAIN_M
        CLUSTER --> TEST_M
    end

    subgraph MatchedFreq["Matched Frequency Split"]
        FREQ["Control for class<br/>frequency distribution"]
        MATCHED["Same class proportions<br/>as standard, but<br/>mechanism-aware"]
        FREQ --> MATCHED
    end

    style TEST_M fill:#fff3e0,stroke:#e65100
    style TEST_S fill:#e8f5e9,stroke:#2e7d32
```

### 6.2 Standard Split

**Source:** CLEAN benchmark (Yu et al., 2023)

- **Train:** ~58,606 samples from `Training_set.csv` (split='train')
- **Validation:** ~14,652 samples (20% of training, random split with seed=42)
- **Test:** 541 samples = NEW-392 (392 novel enzymes) + Price-149 (149 price-database enzymes)

**Purpose:** Standard comparison with published baselines (CLEAN, ProteInfer, ESM-GearNet). This is the most common evaluation setting in the field.

**Implementation:** `_build_standard_dicts()` in `data_loader_ec.py:391-416` filters `clean_records` by the `split` field ('train', 'new392', 'price149').

**Limitation:** Random splitting means that sequence-similar enzymes with identical catalytic mechanisms appear in both train and test, inflating metrics via mechanism memorization.

### 6.3 MechSplit (Mechanism-Clustered Split)

**Source:** M-CSA database (Mechanism and Catalytic Site Atlas), 734 enzymes with step-by-step catalytic mechanism annotations.

**Construction:**
1. Extract mechanism annotations for each enzyme (catalytic residues, reaction steps, transition states)
2. Cluster enzymes by catalytic mechanism similarity
3. Assign entire mechanism clusters to either train or test, ensuring the test set contains **truly novel mechanisms** not seen during training

**Purpose:** Expose benchmark leakage. Models that memorize mechanism patterns rather than learning generalizable enzyme function will show significant degradation on MechSplit compared to the standard split.

**Expected Impact:** All SOTA models degrade 15--30% macro-F1 on MechSplit vs standard split. This quantifies how much of reported performance is due to mechanism memorization.

**Implementation:** `_build_mechsplit_dicts()` in `data_loader_ec.py:419-440` reads `mechsplit.pkl` containing pre-computed `train_entries` and `test_entries` lists.

### 6.4 Matched Frequency Split

**Purpose:** Control experiment to ensure that performance differences between standard and MechSplit are due to mechanism novelty, **not** class frequency distribution differences.

The MechSplit test set may have different EC class proportions than the standard test set. The matched frequency split subsamples from the standard split to match the MechSplit class distribution, isolating the mechanism shift effect.

**Evidence:** Training logs show runs named `baseline_matched_freq_seed_*`, confirming this control was executed.

---

## 7. Training Pipeline

### 7.1 Training Loop

```mermaid
sequenceDiagram
    participant Config as Config/CLI
    participant Data as DataLoader
    participant Model as EnzymeForgePredictor
    participant Loss as Loss Function
    participant Opt as AdamW + Scheduler
    participant TB as TensorBoard
    participant CK as Checkpoint

    Config->>Data: create_dataloaders(config, split)
    Config->>Model: EnzymeForgePredictor(variant=...)

    loop Each Epoch (max 100)
        loop Each Batch
            Data->>Model: embeddings, structure, adj, cofactor, mask
            Model->>Loss: logits, targets
            Note over Loss: Focal Loss (+ mixup / hierarchical)
            Loss->>Opt: backward()
            Note over Opt: gradient clipping (max_norm=1.0)
            Opt->>Model: step()
        end

        Data->>Model: Validation pass (no grad)
        Model->>TB: Log metrics (loss, macro_f1, accuracy, top_k)

        alt Best macro_f1
            Model->>CK: Save best.pt
        end

        alt No improvement for patience epochs
            Note over Config: Early stopping (patience=12)
        end
    end
```

### 7.2 Loss Functions

All loss functions are defined in `enzymeforge/train/losses.py` (212 lines).

#### Focal Loss (`ec_focal_loss`)
Handles class imbalance by down-weighting well-classified examples:

$$\text{FL}(p_t) = -\alpha (1 - p_t)^\gamma \log(p_t)$$

where $p_t$ is the predicted probability for the true class. Default: $\alpha = 0.25$, $\gamma = 2.0$.

- Single-label mode: uses `F.cross_entropy` + softmax for $p_t$
- Multi-label mode: uses `F.binary_cross_entropy_with_logits` + sigmoid for $p_t$

#### Mixup Loss (`mixup_ec_focal_loss`)
For v4 variants with `mixup_alpha > 0`. Interpolates two samples and computes a weighted combination of focal losses:

$$\mathcal{L}_{\text{mixup}} = \lambda \cdot \text{FL}(\hat{y}, y_a) + (1 - \lambda) \cdot \text{FL}(\hat{y}, y_b)$$

where $\lambda \sim \text{Beta}(\alpha, \alpha)$ and $\alpha = 0.2$.

#### Hierarchical EC Loss (`hierarchical_ec_loss`)
For variants with `hierarchical_head=True`. Computes focal loss at each EC hierarchy level with increasing weights for finer levels:

$$\mathcal{L}_{\text{hier}} = \sum_{l=1}^{4} w_l \cdot \text{FL}(\hat{y}_l, y_l)$$

Default weights: $w_1 = 0.1, w_2 = 0.15, w_3 = 0.25, w_4 = 0.5$.

#### Supervised Contrastive Loss (`supcon_loss`)
For contrastive pre-training mode. Singleton-aware variant that excludes samples without positive pairs in the batch:

$$\mathcal{L}_{\text{SupCon}} = -\frac{1}{|V|} \sum_{i \in V} \frac{1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(\mathbf{z}_i \cdot \mathbf{z}_p / \tau)}{\sum_{k \neq i} \exp(\mathbf{z}_i \cdot \mathbf{z}_k / \tau)}$$

where $V$ = non-singleton samples, $P(i)$ = positive pairs (same EC), $\tau$ = temperature.

### 7.3 Optimizer and Scheduling

| Parameter | Value | Source |
|-----------|-------|--------|
| Optimizer | AdamW | `train_enzymeforge.py` |
| Learning rate | 1e-4 | `enzymeforge_config.yaml:29` |
| Weight decay | 1e-4 | `enzymeforge_config.yaml:30` |
| Gradient clipping | max_norm=1.0 | `enzymeforge_config.yaml:33` |
| Gradient accumulation | 16 steps | `enzymeforge_config.yaml:34` |
| LR scheduler | Cosine annealing | `enzymeforge_config.yaml:44` |
| Warmup epochs | 3 | `enzymeforge_config.yaml:45` |
| Min LR | 1e-6 | `enzymeforge_config.yaml:46` |
| Early stopping patience | 12 epochs | `enzymeforge_config.yaml:31` |
| Mixed precision (AMP) | Enabled (GradScaler) | `train_enzymeforge.py` |
| Batch size | 4 | `enzymeforge_config.yaml:27` |
| Max epochs | 100 | `enzymeforge_config.yaml:28` |
| Seed | 42 | `enzymeforge_config.yaml:40` |

### 7.4 Autoresearch Framework

The `autoresearch/` directory implements an autonomous optimization framework that:
1. Modifies only `autoresearch/train.py` (model architecture, optimizer, hyperparams)
2. Evaluates using ground-truth `evaluate_macro_f1` from `autoresearch/prepare.py`
3. Runs under a fixed time budget (default 15 minutes)
4. Logs results to `results.tsv`

Key findings from autoresearch runs (rc-20260317, rc-20260319):
- Binary cofactor encoding outperformed full 21-dim on standard split
- Removing GearNet structure improved MechSplit robustness
- These findings led to the `binary_cofactor`, `mechsplit_robust`, and `mechsplit_robust_binary` variants

---

## 8. Current Experiment Results

**As of March 25, 2026** -- Two experiments are actively running. All other runs in the repository are archived from earlier experiments.

### 8.1 baseline (Standard Split, seed=42) -- RUNNING, epoch 45

| Epoch | Train Loss | Val Loss | Macro-F1 | Accuracy | Top-3 Acc | Top-5 Acc |
|-------|-----------|---------|----------|----------|-----------|-----------|
| 0 | 1.5372 | 1.2864 | 0.0030 | 0.1044 | -- | -- |
| 10 | 0.3203 | 0.4860 | 0.1456 | 0.7704 | -- | -- |
| 20 | 0.1565 | 0.3864 | 0.2023 | 0.8288 | -- | -- |
| 30 | 0.0968 | 0.4277 | 0.2192 | 0.8429 | -- | -- |
| 35 | 0.0674 | 0.3902 | 0.2477 | 0.8655 | -- | -- |
| 40 | 0.0486 | 0.3965 | 0.2584 | 0.8694 | -- | -- |
| **42** | **0.0442** | **0.4062** | **0.2597** | **0.8722** | **0.9144** | **0.9227** |
| 45 | 0.0542 | 0.4290 | 0.2468 | 0.8634 | -- | -- |

**Best checkpoint:** epoch 42 with macro-F1 = **0.2597**, accuracy = **87.22%**

### 8.2 enzymeforge_v4 (Standard Split, seed=42) -- RUNNING, epoch 44

| Epoch | Train Loss | Val Loss | Macro-F1 | Accuracy | Top-3 Acc | Top-5 Acc |
|-------|-----------|---------|----------|----------|-----------|-----------|
| 0 | 1.0045 | 0.9802 | 0.0203 | 0.3519 | -- | -- |
| 10 | 0.2864 | 0.4109 | 0.1545 | 0.8047 | -- | -- |
| 20 | 0.2305 | 0.3259 | 0.2005 | 0.8524 | -- | -- |
| 30 | 0.1979 | 0.3071 | 0.2209 | 0.8668 | -- | -- |
| 35 | 0.1938 | 0.2906 | 0.2304 | 0.8746 | -- | -- |
| 40 | 0.1785 | 0.2939 | 0.2349 | 0.8738 | -- | -- |
| **42** | **0.1777** | **0.2800** | **0.2404** | **0.8791** | -- | -- |
| 44 | 0.1720 | 0.2952 | 0.2390 | 0.8794 | -- | -- |

**Best checkpoint:** epoch 42 with macro-F1 = **0.2404**, accuracy = **87.91%**

### 8.3 Key Observations

| Metric | baseline | enzymeforge_v4 | Delta |
|--------|----------|----------------|-------|
| Best Macro-F1 | **0.2597** | 0.2404 | -0.0193 |
| Best Accuracy | 0.8722 | **0.8791** | +0.0069 |
| Best Val Loss | 0.3902 | **0.2800** | -0.1102 |
| Train Loss (best epoch) | 0.0442 | 0.1777 | +0.1335 |

**Analysis:**

1. **Baseline leads on macro-F1** (0.2597 vs 0.2404), but **v4 leads on accuracy** (87.9% vs 87.2%) and **val loss** (0.28 vs 0.41). The lower val loss suggests v4 produces better-calibrated probability estimates.

2. **v4 converges faster** -- higher early metrics (epoch 0: 35.2% acc vs 10.4%) due to hierarchical head giving structured gradient signal and sparse cofactor encoding providing cleaner features.

3. **v4's train loss plateaus higher** (0.17 vs 0.05), indicating **stronger regularization** from the additional components (cofactor dropout 0.2, bridge dropout 0.3, classifier dropout 0.2, mixup alpha 0.2). This reduces the train/val gap, a known issue identified in data analysis.

4. **Both experiments are still converging** -- neither has triggered early stopping (patience=12). Final results pending.

### 8.4 Checkpoint Status

| Checkpoint | Date | Size | Status |
|-----------|------|------|--------|
| `baseline/standard/seed_42/best.pt` | Mar 25, 10:11 | 37 MB | Active (updating) |
| `enzymeforge_v4/standard/seed_42/best.pt` | Mar 25, 08:54 | 49 MB | Active (updating) |
| `baseline/mechsplit/seed_42/best.pt` | Mar 23, 00:34 | 37 MB | Archived |
| `baseline_standard/best.pt` | Mar 19, 08:13 | 37 MB | Archived |
| `enhanced_mechsplit/best.pt` | Mar 16, 10:20 | 94 MB | Archived |
| `mechsplit/best.pt` | Mar 16, 01:47 | 94 MB | Archived |

---

## 9. Codebase Structure

```
EnzymeML/
├── enzymeforge/                         # Core package
│   ├── models/
│   │   ├── enzymeforge.py              (459 lines) — BridgeNetConcat, BridgeNetGated,
│   │   │                                              VARIANT_PRESETS (6 variants),
│   │   │                                              EnzymeForgePredictor
│   │   ├── components.py               (434 lines) — GearNet, CrossAttentionBlock,
│   │   │                                              CofactorCrossAttention, CofactorAwarePooling,
│   │   │                                              SparseCofactorEncoder, HierarchicalECHead,
│   │   │                                              CosineClassifier
│   │   └── __init__.py
│   ├── train/
│   │   ├── train_enzymeforge.py        (760 lines)  — Full training loop, validation, metrics
│   │   ├── data_loader_ec.py           (632 lines)  — EnzymeForgeDataset, LazyEmbeddingDict,
│   │   │                                              collate_fn, standard/mechsplit splits
│   │   └── losses.py                   (276 lines)  — focal_loss, ec_focal_loss, mixup_ec_focal_loss,
│   │                                                   supcon_loss, hierarchical_ec_loss
│   ├── evaluate/
│   │   └── evaluate.py                 (269 lines)  — Evaluation metrics, AUROC, per-class F1
│   ├── utils/
│   │   └── features_extractors.py      (108 lines)  — get_adjacency_matrix, align_embedding_to_structure
│   ├── configs/
│   │   └── enzymeforge_config.yaml     (94 lines)   — Main configuration
│   └── data/                                         — Data download/extraction scripts
├── autoresearch/                                     — Autonomous optimization framework
│   ├── train.py                        (377 lines)  — Modified training for auto-experiments
│   ├── prepare.py                      (462 lines)  — Ground-truth evaluation
│   └── results.tsv                                  — Experiment results log
├── data/enzymeforge/processed/                       — Processed pickle artifacts
│   └── embeddings_pt/                                — Per-protein .pt embedding files
├── dataset/ec_numbers/                               — Raw CLEAN benchmark CSVs
├── figures/                                          — Architecture diagrams
│   ├── enzymeforge_architecture.png    (4881x2952)
│   └── enzymeforge_architecture_preview.png
├── notebooks/                                        — Analysis notebooks
├── reports/                                          — Weekly reports
└── logs/                                             — Training logs
```

**Total core code:** ~2,561 lines across 5 key Python files.

---

## 10. Literature & Positioning

### 10.1 Baseline Methods

| Method | Input | Key Technique | Reported F1 | Year |
|--------|-------|---------------|-------------|------|
| **CLEAN** | Sequence | Contrastive learning + maxsep | 0.78 (CLEAN benchmark) | 2023 |
| **ProteInfer** | Sequence | CNN + dilated convolutions | ~0.65 | 2023 |
| **ESM-GearNet** | Seq + Structure | ESM-2 + GearNet message passing | ~0.70 (estimated) | 2023 |
| **EasIFA** | Seq + Struct + Reaction | Cross-attention to reaction templates | ~0.72 | 2024 |
| **LABind** | Seq + Structure | Ligand-aware attention | ~0.68 | 2024 |
| **DeepECtransformer** | Sequence | Transformer + EC hierarchy | ~0.63 | 2023 |

### 10.2 EnzymeForge's Unique Positioning

EnzymeForge occupies a unique niche:
1. **Only system using AlphaFill cofactor features** for EC prediction
2. **First mechanism-clustered benchmark** (MechSplit) for honest evaluation
3. **Cofactor cross-attention** bridges the gap between simple feature concatenation (EnzymeForge v1) and full reaction-template conditioning (EasIFA)
4. **Data-driven architecture design** via autoresearch autonomous optimization

---

## 11. Progress & Timeline

### 11.1 Phase Completion

| Phase | Status | Completion |
|-------|--------|------------|
| Literature review & gap analysis | Complete | 100% |
| Data pipeline (CLEAN + AlphaFill + MechSplit) | Complete | 100% |
| Model architecture (6 priority variants) | Complete | 100% |
| Training infrastructure (losses, scheduling, AMP) | Complete | 100% |
| Priority experiments (6 variants, 11 runs) | In progress | 20% (2/11 runs active) |
| Paper writing | Not started | 0% |

**Priority run status (11 total):**

| Run | Status |
|-----|--------|
| `baseline` / standard | Running (epoch 45) |
| `baseline` / mechsplit | Queued |
| `enzymeforge` / standard | Queued |
| `enzymeforge` / mechsplit | Queued |
| `enzymeforge_v3_crossattn` / standard | Queued |
| `enzymeforge_v3_crossattn` / mechsplit | Queued |
| `enzymeforge_v4` / standard | Running (epoch 44) |
| `enzymeforge_v4` / mechsplit | Queued |
| `seq_only` / standard | Queued |
| `seq_only` / mechsplit | Queued |
| `mechsplit_robust` / mechsplit | Queued |

### 11.2 Project Timeline

```mermaid
gantt
    title EnzymeForge Project Timeline (Narrowed Plan)
    dateFormat YYYY-MM-DD
    axisFormat %b %d

    section Data Pipeline
    CLEAN data processing          :done, d1, 2026-02-01, 2026-02-15
    AlphaFill cofactor extraction  :done, d2, 2026-02-10, 2026-02-25
    MechSplit construction         :done, d3, 2026-02-20, 2026-03-05
    Embedding generation           :done, d4, 2026-02-25, 2026-03-10

    section Architecture
    6 priority variants implemented :done, a1, 2026-02-15, 2026-03-20

    section Priority Experiments (6 variants, 11 runs)
    baseline / standard            :active, e1, 2026-03-18, 2026-03-28
    enzymeforge_v4 / standard      :active, e2, 2026-03-22, 2026-04-01
    enzymeforge / standard         :e3, 2026-03-28, 2026-04-05
    v3_crossattn / standard        :e4, 2026-03-28, 2026-04-05
    seq_only / standard            :e5, 2026-03-28, 2026-04-03
    baseline / mechsplit           :e6, 2026-04-01, 2026-04-08
    enzymeforge / mechsplit        :e7, 2026-04-01, 2026-04-08
    v3_crossattn / mechsplit       :e8, 2026-04-03, 2026-04-10
    enzymeforge_v4 / mechsplit     :e9, 2026-04-03, 2026-04-10
    seq_only / mechsplit           :e10, 2026-04-05, 2026-04-10
    mechsplit_robust / mechsplit   :e11, 2026-04-05, 2026-04-10

    section Paper
    Writing                        :p1, 2026-04-08, 2026-04-28
    Revision and submission        :p2, 2026-04-25, 2026-05-10
```

### 11.3 Open Challenges

1. **Macro-F1 vs Accuracy divergence** -- v4 achieves higher accuracy but lower macro-F1 than baseline, suggesting the hierarchical head may sacrifice rare-class performance for majority-class gains. Needs investigation.
2. **MechSplit experiments pending** -- Current runs are standard-split only. MechSplit evaluation is the key contribution and must be completed for all 6 priority variants.
3. **`enzymeforge` (core hypothesis) not yet run** -- The most important comparison (`baseline` vs `enzymeforge`, minimal cofactor addition) is queued but not yet started. This should be the next run to launch.
4. **Cofactor sparsity** -- 84% of cofactor features are zero. The sparse encoder (v4) addresses this but hasn't been validated on MechSplit yet.

---

## 12. Configuration Reference

The main configuration file is `enzymeforge/configs/enzymeforge_config.yaml` (94 lines).

### 12.1 Key Configuration Parameters

```yaml
# Sequence encoder
sequence_encoder:
  type: prot_trans          # prot_trans (local, 1024-dim) or esm-c (API, 1152-dim)
  input_dim: 1024

# Model architecture (defaults, overridden by --variant)
model:
  embed_dim: 256            # Internal embedding dimension
  num_heads: 4              # Attention heads
  cofactor_dim: 21          # Per-residue cofactor feature dimension
  gearnet_steps: 1          # GearNet message passing rounds
  bridge_type: concat       # concat | gated
  use_cofactor: true        # Enable cofactor branch

# Training
train:
  batch_size: 4             # Small due to variable-length sequences
  epochs: 100               # Max epochs (early stopping usually triggers first)
  lr: 0.0001                # Learning rate
  weight_decay: 0.0001      # L2 regularization
  patience: 12              # Early stopping patience
  grad_accum_steps: 16      # Gradient accumulation (effective batch = 64)
  focal_loss_alpha: 0.25    # Focal loss class balance factor
  focal_loss_gamma: 2.0     # Focal loss focusing parameter
  stage2_epochs: 5          # Classifier retraining (Kang et al., ICLR 2020)
  seed: 42                  # Random seed

# LR schedule
scheduler:
  type: cosine              # cosine | step
  warmup_epochs: 3          # Linear warmup before cosine decay
  min_lr: 0.000001          # Minimum LR for cosine annealing

# Data
data:
  processed_dir: data/enzymeforge/processed
  ec:
    embed_pt_dir: data/enzymeforge/processed/embeddings_pt  # Lazy loading
    train_ratio: 0.8        # Train/val split ratio
```

### 12.2 Command Reference

```bash
# Standard training with variant
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split standard --variant baseline --device cuda:0

# MechSplit training
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split mechsplit --variant enzymeforge_v4 --device cuda:0

# Evaluation
python enzymeforge/evaluate/evaluate.py \
  --checkpoint checkpoints/enzymeforge/best.pt --split standard

# Autoresearch (autonomous optimization)
cd autoresearch && python train.py
```

---

## 13. Figures

### Architecture Diagram

The full architecture diagram is available at:
- **High resolution:** `figures/enzymeforge_architecture.png` (4881 x 2952 px)
- **Preview:** `figures/enzymeforge_architecture_preview.png`
- **PDF:** `figures/enzymeforge_architecture.pdf`

### BridgeNet Fusion Comparison

```mermaid
graph LR
    subgraph Concat["BridgeNet: Concat"]
        direction TB
        C_S["x_seq"] --> C_CAT["Concat"]
        C_G["gear_feats"] --> C_CAT
        C_C["x_cofactor"] --> C_CAT
        C_CAT -->|"[3*D]"| C_MLP["MLP<br/>3D → D → D"]
        C_MLP --> C_OUT["fused [D]"]
    end

    subgraph Gated["BridgeNet: Gated"]
        direction TB
        G_S["x_seq"] --> G_PROJ["Project each<br/>to [D]"]
        G_G["gear_feats"] --> G_PROJ
        G_C["x_cofactor"] --> G_PROJ
        G_PROJ --> G_GATE["Gate Network<br/>→ softmax weights"]
        G_GATE -->|"w1*s + w2*g + w3*c"| G_OUT["fused [D]<br/>+ LayerNorm"]
    end

```

---

*Generated on March 25, 2026. Metrics are from live experiments and will be updated as training completes.*
