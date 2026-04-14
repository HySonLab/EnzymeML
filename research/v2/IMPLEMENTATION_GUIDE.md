# EnzymeForge — Implementation Guide (Post-Review Panel)

**Date:** 2026-03-20
**Source:** Bioinformatics agent team review + implementation

---

## 1. Cross-Attention Module (IMPLEMENTED)

### What Was Done

Three new modules added to `enzymeforge/models/components.py`:

#### A. `CofactorCrossAttention` — True cross-attention (Q=protein, K/V=cofactor)
- **Purpose:** The KEY differentiator over ESM-GearNet. Without this, the model is just ESM-GearNet + an appended feature vector.
- **Design:** 1-layer, 4-head MultiheadAttention with pre-norm residual connections and FFN
- **Learned "no cofactor" embedding:** Residues without cofactor signal get a learned embedding (not zero vector) as key/value, preventing the model from treating absence as meaningful signal
- **Parameter cost:** ~527K params (modest — 16% of total model)
- **Complexity:** O(L * L) for cross-attention, but L is protein length (typically 200-800), well within GPU memory

#### B. `CofactorFiLM` — Lightweight alternative (Feature-wise Linear Modulation)
- **Purpose:** If cross-attention is too expensive or doesn't converge, FiLM provides O(L) cofactor conditioning
- **Design:** Cofactor embeddings produce per-residue gamma (scale) and beta (shift): `output = gamma * protein_feats + beta`
- **Near-identity initialization:** gamma ≈ 1, beta ≈ 0 at init, so the model starts as if FiLM isn't there
- **Parameter cost:** ~198K params

#### C. `CofactorAwarePooling` — Attention-weighted pooling conditioned on cofactor
- **Purpose:** Replace masked mean pooling. Allows cofactor-proximal residues (catalytic site) to contribute more to protein-level representation
- **Design:** Global cofactor context queries residue keys; softmax attention weights determine pooling
- **Parameter cost:** ~131K params

### New Variant Presets

| Variant | Cross-Attention | FiLM | Aware Pooling | Bridge | Total Params |
|---------|----------------|------|---------------|--------|-------------|
| `enzymeforge_v3_crossattn` | Yes | No | Yes | gated | 3.2M |
| `enzymeforge_v3_film` | No | Yes | Yes | gated | 2.9M |
| `enzymeforge_v3_full` | Yes | No | Yes | two_stage | 3.5M |

### Data Flow (v3_crossattn)

```
ESM-C [B,L,1024]      Structure [B,L,5,3]      Cofactor [B,L,21]
      |                      |                        |
 embedding_proj        structure_proj           cofactor_proj
 [B,L,256]             [B,L,256]               [B,L,256]  ← x_cofactor (reused below)
      |                      |                        |
      |                GearNet (msg passing)           |
      |                [B,L,256]                       |
      +----------+-----------+------------------------+
                 |
         BridgeNetGated (3-way softmax gating)
                [B,L,256]
                 |
         CrossAttentionBlock (self-attention)     ← existing
                [B,L,256]
                 |
         CofactorCrossAttention                   ← NEW: Q=protein, K/V=x_cofactor
         (learned "no cofactor" for zero-cof residues)
                [B,L,256]
                 |
         CofactorAwarePooling                     ← NEW: cofactor-conditioned weights
                [B,256]
                 |
           EC Classifier → Focal Loss
```

### Usage

```python
# Recommended: cross-attention variant
model = EnzymeForgePredictor(
    input_dim=1024, num_ec_classes=10,
    variant="enzymeforge_v3_crossattn"
)

# Lightweight: FiLM variant (if cross-attention doesn't converge)
model = EnzymeForgePredictor(
    input_dim=1024, num_ec_classes=10,
    variant="enzymeforge_v3_film"
)

# Train command:
# python -m enzymeforge.train.train_enzymeforge \
#   --config enzymeforge/configs/enzymeforge_config.yaml \
#   --split standard --variant enzymeforge_v3_crossattn --device cuda:0
```

### Ablation Plan for the Paper

| Variant | What It Tests | Expected Result |
|---------|--------------|-----------------|
| `baseline` (no cofactor) | Floor performance | Standard seq+struct |
| `enzymeforge` (cofactor concat) | Cofactor via concat only | Modest improvement |
| `enzymeforge_v3_film` | FiLM modulation | Better than concat |
| `enzymeforge_v3_crossattn` | Full cross-attention | Best on MechSplit+ |
| `enzymeforge_v3_crossattn` − pooling | Ablate aware pooling | Quantify pooling contribution |

---

## 2. Matched-Frequency Control Experiment

### Design: 2×2 Factorial Decomposition

The experiment uses 4 split conditions in a factorial design:

|                          | Mechanism Leakage **Permitted** | Mechanism Novelty **Enforced** |
|--------------------------|-------------------------------|-------------------------------|
| **Standard Frequency**   | Standard CLEAN splits (A)     | MM-Uniform control (C)        |
| **MechSplit+ Frequency** | FM-Random control (B)         | MechSplit+ (D)                |

### Split Construction Protocol

#### FM-Random (Frequency-Matched Random) — THE CRITICAL CONTROL

For each seed s ∈ {1..5}:

1. Characterize MechSplit+ test set: count n_i^(test) sequences per EC class
2. Pool all CLEAN sequences belonging to those EC classes
3. For each EC class, sample exactly n_i^(test) into FM-Random test, n_i^(train) into FM-Random train (WITHOUT replacement)
4. Do NOT consider mechanism cluster membership — mechanism leakage is explicitly PERMITTED
5. **Verify:** identical per-class counts (±1), identical set sizes, KS-test p > 0.99 vs MechSplit+ profile
6. **Record:** fraction of test sequences whose mechanism cluster also appears in training (should be >80%)

#### MM-Uniform (Mechanism-Matched Uniform) — SECONDARY CONTROL

For each seed s ∈ {1..5}:

1. Start from MechSplit+ test set (mechanism-novel sequences)
2. Subsample to match standard CLEAN split frequency profile via stratified downsampling
3. Similarly adjust training set frequencies
4. **Verify:** mechanism novelty preserved + frequency ≈ standard split

### Decomposition Formula

```
Delta_total     = A - D    (total observed drop)
Delta_frequency = A - B    (frequency shift effect)
Delta_mechanism = A - C    (mechanism novelty effect)
Delta_interaction = D - (B + C - A)  (synergy term)

Verify: Delta_total = Delta_frequency + Delta_mechanism + Delta_interaction
```

### Statistical Tests

| Comparison | Tests | What It Proves |
|-----------|-------|----------------|
| A vs B | Paired t-test | Frequency shift alone causes degradation? |
| A vs C | Paired t-test | Mechanism novelty alone causes degradation? |
| **B vs D** | **Paired t-test** | **THE KEY TEST: mechanism novelty adds degradation BEYOND frequency shift?** |
| C vs D | Paired t-test | Frequency shift adds degradation beyond mechanism novelty? |

Bonferroni correction: α = 0.0125 for overall α = 0.05. Report Cohen's d effect sizes.

### What Confirms Mechanism Effect Is Real

- **D << B** (MechSplit+ significantly worse than FM-Random despite identical frequency)
- **Delta_mechanism > 50% of Delta_total**
- Pattern holds across all evaluated models

### Presentation Format

**Table:** 2×2 grid with mean F1 ± std across 5 seeds, delta columns, p-values
**Figure:** Waterfall bar chart showing: Standard F1 → (−frequency effect) → (−mechanism effect) → (−interaction) → MechSplit+ F1

### Additional Controls (Priority Order)

1. **Sequence identity control:** Compute max seq ID to training for each test sequence across all 4 conditions
2. **Bootstrap CIs on decomposition:** 10,000 bootstrap samples of per-class F1 values
3. **Per-class regression:** F1_i = β₀ + β₁·log(freq_i) + β₂·mechanism_novel_i + β₃·interaction + ε
4. **Varying threshold:** Repeat at 30% and 70% similarity (dose-response evidence)

---

## 3. bioRxiv Preprint Strategy

### Timeline

| Week | Action |
|------|--------|
| 1-4 | Run MechSplit+ baselines. Get real F1 drop numbers. |
| 5-7 | Run cofactor model experiments. Begin writing. |
| 7 | Prepare Zenodo deposit for MechSplit+ data. Prepare GitHub repo. |
| 8 | Write preprint. Internal review (advisor, trusted colleague). |
| **9** | **Post to bioRxiv. Release MechSplit+ on Zenodo + GitHub.** |
| 9-10 | Twitter thread, blog post, Reddit, Slack/Discord posts. |
| 10-11 | Collect community feedback. Run additional experiments. |
| 12-14 | Submit to Nature Machine Intelligence. Post preprint v2. |

### Recommended Title

> **MechSplit+ Exposes Inflated Performance in Enzyme Function Prediction: A Mechanism-Aware Benchmark and Cofactor-Aware Solution**

### What to Release with Preprint

| Component | Release? | Rationale |
|-----------|----------|-----------|
| MechSplit+ splits (train/val/test) | **Yes, Zenodo DOI** | Forces citation; establishes priority |
| Benchmark construction code | **Yes, GitHub** | Reproducibility; community adoption |
| Evaluation scripts | **Yes** | Anyone can verify F1 drops |
| Full model training code | Hold for journal | Gives lead time |
| Trained model weights | Hold for journal | Same |

### Dissemination Plan

**Day 0 (9am-11am EST):**
- 6-8 tweet thread on X (hook: confrontational "current benchmarks inflate performance")
- Tag authors of benchmarked models (CLEAN, HIT-EC teams)
- LinkedIn post

**Week 1:**
- ML for Proteins Discord (#papers)
- r/bioinformatics, r/MachineLearning
- Blog post on Medium (1500-2000 words, accessible explanation)
- Direct email to 5-10 researchers whose models you benchmarked

**Conference posters:**
- ISMB/ECCB 2026 (if deadline permits)
- MLCB 2026 / NeurIPS workshop track

### Emergency Scooping Protocol

If you hear of competing mechanism-aware benchmark work:
→ Immediately post whatever you have to bioRxiv (benchmark-only is fine)
→ Add cofactor model as v2

### Version Strategy

- **v1 (Week 9):** Full MechSplit+ + best available cofactor results
- **v2 (Week 12-14):** Incorporate community feedback + additional experiments
- **v3 (Post-review):** Revised version with reviewer-requested experiments
- **v4 (Post-acceptance):** Link to published article

---

*Generated: 2026-03-20*
