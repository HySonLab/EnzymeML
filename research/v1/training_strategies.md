# Training Strategy Innovations for EnzymeForge

**Scope:** Strategies NOT already covered in the existing literature review (`literature_review_2024_2026.md`).
**Date:** 2026-03-10
**Focus:** Advanced loss functions, parameter-efficient fine-tuning, data augmentation, multi-task learning, knowledge distillation, and ensembling strategies applicable to cofactor-aware enzyme EC number prediction with extreme class imbalance.

---

## Already Covered in Literature Review (NOT repeated here)

The following are already documented in the existing review:
- Asymmetric Loss (ASL) for multi-label classification (Ridnik et al., ICCV 2021)
- Distribution-Balanced Loss (Wu et al., ECCV 2020)
- Per-label focal parameters (GOBoost, Bioinformatics 2025)
- Hierarchical contrastive loss (EnzHier, ISBRA 2025)
- Label diffusion at test time (GraphEC, SPROF-GO)
- Contrastive pre-training with mechanism-aware pairing (SCREEN, Squidly)
- Evidential deep learning head (HIT-EC)

---

## 1. Advanced Loss Functions Beyond ASL and Focal Loss

### 1.1 PolyLoss: Polynomial Expansion Framework

**Reference:** Leng Z, Tan M, Liu C, et al. PolyLoss: A Polynomial Expansion Perspective of Classification Loss Functions. ICLR 2022. arXiv:2204.12511.

**Core Idea:** Decomposes cross-entropy and focal loss into a series of weighted polynomial bases. The key insight is that adjusting a single coefficient (the leading polynomial term, yielding "Poly-1" loss) is sufficient for significant improvements over both cross-entropy and focal loss.

**Formulation:**
```
L_Poly-1 = L_CE + epsilon_1 * (1 - p_t)
```
where `p_t` is the predicted probability for the true class and `epsilon_1` is a tunable hyperparameter (typically 1.0-2.0).

**Evidence:**
- Outperforms cross-entropy and focal loss on ImageNet (+0.3-0.5% top-1), COCO instance segmentation (+0.3 AP), and 3D object detection
- Only 1 extra hyperparameter, 1 line of code change
- Naturally subsumes cross-entropy (epsilon_1=0) and focal loss as special cases

**Application to EnzymeForge:**
- Replace the current focal loss in `train/losses.py` with Poly-Focal loss (PolyLoss applied on top of focal loss)
- Recommended `epsilon_1` range: 1.0-3.0 (higher for long-tail EC classes)
- Can be combined with per-label parameters from GOBoost: assign per-EC-class epsilon values

**Implementation:**
```python
# Poly-1 Focal Loss (add to train/losses.py)
def poly_focal_loss(logits, targets, gamma=2.0, epsilon_1=1.0):
    focal = sigmoid_focal_loss(logits, targets, gamma=gamma)
    p_t = torch.sigmoid(logits) * targets + (1 - torch.sigmoid(logits)) * (1 - targets)
    poly_term = epsilon_1 * (1 - p_t)
    return focal + poly_term
```

**Hyperparameter Recommendations:**
- `epsilon_1`: grid search [0.5, 1.0, 2.0, 3.0]
- Combine with focal `gamma=2.0`
- Per-class epsilon: `epsilon_1(c) = base_epsilon * (N_max / N_c)^0.25` where N_c is class frequency

### 1.2 Balanced Softmax (BALMS)

**Reference:** Ren J, Yu C, Ma X, et al. Balanced Meta-Softmax for Long-Tailed Visual Recognition. NeurIPS 2020.

**Core Idea:** Standard softmax is biased under long-tailed distributions because it implicitly assumes uniform class priors. Balanced Softmax explicitly models the test-time label distribution shift by adjusting logits with log-prior correction.

**Formulation:**
```
p(y=j | x) = (n_j * exp(z_j)) / sum_k(n_k * exp(z_k))
```
where `n_j` is the number of training samples for class `j` and `z_j` is the logit.

**Evidence:**
- +2-4% accuracy on long-tailed CIFAR-100/ImageNet-LT
- Principled probabilistic derivation (not heuristic reweighting)

**Application to EnzymeForge:**
- For the EC classification head: apply Balanced Softmax instead of standard softmax
- Particularly valuable at EC digit-4 level where class frequencies span 3+ orders of magnitude
- If using hierarchical prediction (like HIT-EC's four-level approach), apply Balanced Softmax at each level independently

**Hyperparameter Recommendations:**
- No extra hyperparameters beyond class frequencies (estimated from training data)
- Can be combined with temperature scaling at test time

### 1.3 Label-Distribution-Aware Margin Loss (LDAM)

**Reference:** Cao K, Wei C, Gaidon A, et al. Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss. NeurIPS 2019.

**Core Idea:** From the perspective of generalization error bounds, tail classes with fewer samples should have larger classification margins. LDAM enforces class-dependent margins proportional to `n_j^{-1/4}`.

**Formulation:**
```
margin(j) = C / n_j^{1/4}
L_LDAM = -log(exp(z_y - margin(y)) / (exp(z_y - margin(y)) + sum_{j!=y} exp(z_j)))
```

**Evidence:**
- +3-5% accuracy on tail classes in CIFAR-10-LT, CIFAR-100-LT
- Theoretically grounded in generalization bounds

**Application to EnzymeForge:**
- Apply at the EC classifier head with deferred re-weighting (DRW): train with standard loss for first 80% of epochs, then switch to LDAM for final 20%
- DRW schedule: epoch ratio [0.6, 0.7, 0.8] for the switch point
- Combine with PolyLoss: `L = L_LDAM + epsilon_1 * (1 - p_t)`

**Hyperparameter Recommendations:**
- Margin constant `C`: grid search [0.1, 0.3, 0.5]
- DRW switch epoch: 80% of total epochs
- Maximum margin clamp: 0.5 (to prevent excessive margins for ultra-rare classes)

### 1.4 Partial-Label and Long-Tail Multi-Label Classification

**Reference:** Zhang ML, et al. Learning in Imperfect Environment: Multi-Label Classification with Long-Tailed Distribution and Partial Labels. ICCV 2023. arXiv:2304.10539.

**Core Idea:** Addresses the joint problem of long-tailed label distributions AND partial (incomplete) labels -- directly relevant to EC prediction where many enzymes have incomplete EC annotations (e.g., 1.1.-.-).

**Method:** Proposes PLT-MLC (Partial-Label Long-Tailed Multi-Label Classification) with:
1. Label-aware rebalancing that accounts for missing labels
2. Prototype-based pseudo-label generation for tail classes
3. Class-aware threshold adjustment

**Application to EnzymeForge:**
- EC databases contain many partial annotations (15.4% in SwissProt per HIT-EC)
- PLT-MLC's pseudo-label strategy could augment tail EC classes
- Prototype-based generation could create soft labels for enzymes with partial EC assignments

---

## 2. Parameter-Efficient Fine-Tuning (PEFT) for Protein Language Models

### 2.1 LoRA for Protein Language Models

**Reference:** Schmirler R, et al. Democratizing Protein Language Models with Parameter-Efficient Fine-Tuning. PNAS 2024;121(26):e2405840121.

**Core Findings:**
- LoRA applied to ESM-2 key and value weight matrices with rank >= 4 achieves comparable or superior performance to full fine-tuning
- Uses 2 orders of magnitude fewer trainable parameters
- Reduces GPU memory requirements, enabling training of deeper layers
- Recommended configuration differs from original LoRA paper: adapters on K and V matrices (not Q)

**Application to EnzymeForge:**
- EnzymeForge uses ESM-C/ProtTrans embeddings (currently frozen). LoRA fine-tuning would allow task-specific adaptation while preserving pre-trained knowledge
- Apply LoRA to the ESM-C 6B model with rank=8, alpha=16, targeting K and V attention matrices
- This enables cofactor-conditioned fine-tuning: the ESM encoder learns to produce embeddings that are more informative for cofactor-binding regions

**Hyperparameter Recommendations:**
- LoRA rank: 4-16 (start with 8)
- LoRA alpha: 2x rank (16 for rank 8)
- Dropout: 0.05-0.1
- Target modules: key_proj, value_proj (K, V attention matrices)
- Learning rate for LoRA parameters: 1e-4 (10x higher than base model learning rate)

### 2.2 QLoRA for Memory-Efficient Training

**Reference:** Schreiber A. ESMBind and QBind: LoRA, QLoRA, and ESM-2 for Predicting Binding Sites and Post Translational Modification. bioRxiv 2023.11.13.566930.

**Core Findings:**
- QLoRA (4-bit quantized LoRA) applied to ESM-2 3B achieves comparable performance to full LoRA
- Enables training ESM-2 3B on a single 24GB GPU
- LoRA rank=8, alpha=32, dropout=0.05 found optimal
- Better than vanilla fine-tuning due to regularization effect

**Application to EnzymeForge:**
- If using ESM-C 6B, QLoRA enables fine-tuning on consumer GPUs
- Particularly valuable for ablation studies where multiple model variants need training
- QLoRA + cofactor features: fine-tune ESM while jointly learning cofactor projections

### 2.3 SeqProFT: LoRA for EC Classification

**Reference:** SeqProFT: Applying LoRA Finetuning for Sequence-only Protein Property Predictions. BMC Bioinformatics 2024;25(1). arXiv:2411.11530.

**Core Findings:**
- LoRA applied to multi-head attention layers of ESM-2
- EC classification shows +11.66% improvement with LoRA fine-tuning
- Smaller LoRA-adapted models match or exceed larger non-adapted models
- Integrates contact map information through multi-head attention

**Specific EC Results:**
- GO-MF: +22.02% improvement
- Fold-superfamily: +24.67% improvement
- EC classification: +11.66% improvement

**Application to EnzymeForge:**
- Direct precedent for LoRA on EC prediction task
- EnzymeForge should compare: frozen ESM embeddings vs. LoRA-adapted ESM embeddings
- Expected gain: 10-15% F1 improvement on standard splits, potentially larger on MechSplit

### 2.4 Adapter Tuning for Signal Peptides (Transferable to EC)

**Reference:** Parameter-efficient fine-tuning on large protein language models improves signal peptide prediction. Genome Research 2024;34(9):1445.

**Core Findings:**
- Adapter tuning (bottleneck adapters inserted between transformer layers) improves state-of-the-art by up to 28.1% MCC
- Overall MCC gain of 3.8% across tasks
- Effective with small training samples (critical for tail EC classes)

**Application to EnzymeForge:**
- Adapter tuning as an alternative to LoRA for ESM/ProtTrans
- Bottleneck dimension: 64-256 (lower for smaller datasets)
- Can be combined with multi-task learning: shared ESM backbone, task-specific adapters for EC prediction vs. active site prediction

### 2.5 Comprehensive Fine-Tuning Comparison (Nature Communications 2024)

**Reference:** Schmirler R, et al. Fine-tuning protein language models boosts predictions across diverse tasks. Nature Communications 2024;15:7303. doi:10.1038/s41467-024-51844-2.

**Core Findings:**
- Compared full fine-tuning of ESM2, ProtT5, and Ankh on 8 tasks
- Task-specific fine-tuning almost always improves downstream predictions
- PEFT reaches similar improvements with 4.5x training acceleration
- ProtT5 benefits most from fine-tuning; ESM2 benefits from larger model sizes

**Application to EnzymeForge:**
- Since EnzymeForge uses ProtTrans (T5-XL), fine-tuning is strongly recommended based on this evidence
- If switching to ESM-C, use LoRA with rank 8-16
- Training schedule: fine-tune for 5-10 epochs with cosine annealing, LR 1e-4 for adapters

---

## 3. Knowledge Distillation

### 3.1 MTDP: Multi-Teacher Distillation for Protein Embeddings

**Reference:** Shang K, et al. Accurate and efficient protein embedding using multi-teacher distillation learning. Bioinformatics 2024;40(9):btae567. doi:10.1093/bioinformatics/btae567.

**Architecture:**
- Student: 6-layer T5 transformer (~20M parameters)
- Teachers: ESM2-33 (~650M) and ProtT5-XL-UniRef50 (~120M)
- Training: masked language modeling + distillation loss (MSE between student and teacher embeddings)
- Pre-trained on ~500K proteins from UniProtKB/Swiss-Prot

**Performance:**
- Achieves +/- 1.5% accuracy of teacher models on function and subcellular localization
- ~70% less encoding time for 10,000 sequences
- ~3% and 1.6% of teacher model sizes respectively

**Application to EnzymeForge:**
- Use MTDP as a lightweight embedding backbone for rapid iteration during development
- For production: use full ESM-C but distill into MTDP-size student for inference speed
- Two-stage approach: (1) train EnzymeForge with full ESM-C, (2) distill the full model into a compact version
- GitHub: https://github.com/KennthShang/MTDP

### 3.2 Label Variance Reduction for Tail Performance

**Reference:** Enhancing Tail Performance in Extreme Classifiers by Label Variance Reduction. OpenReview (NeurIPS 2024 workshop).

**Core Idea:** Label variance (the variability in representations learned for tail classes) is a previously unexamined factor hurting tail performance. Knowledge distillation from a "tail-robust" teacher to a One-vs-All classifier, with formal generalization guarantees, reduces this variance.

**Application to EnzymeForge:**
- Train a teacher model with aggressive rebalancing (oversampling tail EC classes)
- Distill into a student model that inherits the teacher's balanced representations
- Expected benefit: improved F1 on rare EC subclasses (digit-4 level)

### 3.3 Medium-Sized Models Suffice

**Reference:** Schmirler R, et al. Medium-sized protein language models perform well at transfer learning on realistic datasets. Scientific Reports 2025;15. doi:10.1038/s41598-025-05674-x.

**Core Finding:** ESM-2 650M and ESM-C 600M perform only slightly behind ESM-2 15B and ESM-C 6B despite being many times smaller. Larger models do not necessarily outperform smaller ones, particularly when data is limited.

**Application to EnzymeForge:**
- For MechSplit benchmark (relatively small dataset from M-CSA's 734 entries), ESM-2 650M may be sufficient
- This reduces computational requirements for reproducing baselines and running ablation studies
- Reserve the 6B model for final results reporting

---

## 4. Data Augmentation for Protein Sequences and Structures

### 4.1 Automated Protein Augmentation (APA)

**Reference:** Ma C, et al. Enhancing Protein Predictive Models via Proteins Data Augmentation: A Benchmark and New Directions. arXiv:2403.00875, 2024.

**Core Contribution:** First comprehensive benchmark of protein data augmentation methods, with two novel semantic-aware augmentation techniques:

1. **Integrated Gradients Substitution (IGS):** Uses saliency maps (integrated gradients) to identify functionally important residues, then substitutes non-important residues with biologically plausible alternatives (from BLOSUM62 or learned substitution matrices). This preserves the functional core while generating sequence diversity.

2. **Back Translation Substitution (BTS):** Exploits the protein-mRNA-protein pathway -- translate protein to mRNA codons, introduce synonymous or near-synonymous codon mutations, then translate back. This generates biologically realistic sequence variants.

3. **Automated Protein Augmentation (APA):** Meta-learning framework that adaptively selects optimal augmentation combinations per task from a pool of augmentations.

**Performance:** Average +10.55% improvement across 5 protein tasks and 3 architectures.

**Application to EnzymeForge:**
- Apply IGS specifically: preserve active site residues (high saliency) while augmenting non-active-site regions
- BTS generates evolutionary-plausible homologs -- particularly valuable for augmenting tail EC classes with few training examples
- APA framework can be used to find optimal augmentation for EC prediction specifically

**Hyperparameter Recommendations:**
- IGS substitution rate: 10-20% of non-active-site residues
- BTS: use BLOSUM62 substitution probabilities
- APA pool: [IGS, BTS, random masking, cropping, homolog retrieval]

### 4.2 Retrieved Sequence Augmentation (RSA)

**Reference:** Ma C, Zhao H, et al. Retrieved Sequence Augmentation for Protein Representation Learning. EMNLP 2024. arXiv:2302.12563. GitHub: HKUNLP/RSA.

**Core Idea:** Replaces Multiple Sequence Alignment (MSA) -- which is slow and requires careful preprocessing -- with a simple retrieval-augmented approach. For each query protein, retrieve k nearest homologs from a sequence database, and use them as additional context for the model.

**Performance:**
- Surpasses MSA Transformer by 5% average on structural and property prediction
- 373x faster than MSA-based methods
- Enhanced transferability for de novo proteins

**Application to EnzymeForge:**
- For each training enzyme, retrieve k=16 homologs from UniRef50
- Encode retrieved sequences with ProtTrans/ESM, aggregate via attention pooling
- Use aggregated homolog representations as additional input to the CrossAttention block
- Particularly valuable for MechSplit: retrieved sequences from the same mechanism family provide evolutionary context

**Hyperparameter Recommendations:**
- Number of retrieved sequences: k=8-32 (start with 16)
- Retrieval database: UniRef50 or UniRef90
- Aggregation: multi-head attention over retrieved embeddings
- Search method: MMseqs2 for speed, DIAMOND for sensitivity

### 4.3 Mix-Key: Graph Mixup for Molecular Properties

**Reference:** Mix-Key: Graph Mixup with Key Structures for Molecular Property Prediction. Briefings in Bioinformatics 2024;25(3):bbae165. doi:10.1093/bib/bbae165.

**Core Idea:** Adapts mixup/cutmix for graph-structured data (molecules/proteins). Unlike naive node-level interpolation, Mix-Key identifies "key structures" (scaffolds, functional groups) and preserves them during mixing, only interpolating non-key regions.

**Application to EnzymeForge:**
- Identify "key structures" as active site residues + cofactor-proximal residues
- Mix non-key regions between proteins of different EC classes
- Label: soft mixture of parent EC labels weighted by mixing ratio
- This generates structurally diverse training examples while preserving catalytic core

**Embedding-Space Mixup (simpler alternative):**
```python
# Embedding-space mixup for protein representations
def embedding_mixup(emb_a, emb_b, label_a, label_b, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    mixed_emb = lam * emb_a + (1 - lam) * emb_b
    mixed_label = lam * label_a + (1 - lam) * label_b
    return mixed_emb, mixed_label
```

**Hyperparameter Recommendations:**
- Beta distribution alpha: 0.1-0.4 (lower = more extreme mixing)
- Apply at embedding level (after ESM/ProtTrans encoding, before GearNet)
- Only mix within same EC class-level (e.g., same EC digit-1) to preserve hierarchical structure

---

## 5. Multi-Task Learning

### 5.1 SELFprot: Multitask Fine-Tuning for Protein Parameters

**Reference:** SELFprot: Effective and Efficient Multitask Finetuning Methods for Protein Parameter Prediction. J Chem Inf Model 2025;65(8). doi:10.1021/acs.jcim.4c02230.

**Architecture:**
- Modular transformer architecture based on ESM2-35M
- Multitask learning for: kcat, Km, Ki, Kd, IC50, EC50, and functional site residues
- LoRA for parameter-efficient training
- Ensemble learning for robustness

**Performance:**
- Competitive with larger models using an order of magnitude fewer parameters
- Multitask learning provides regularization that improves per-task performance

**Application to EnzymeForge:**
- Joint training objectives for EnzymeForge:
  1. **Primary:** EC number classification
  2. **Auxiliary 1:** Active site residue prediction (binary per-residue, from M-CSA annotations)
  3. **Auxiliary 2:** Cofactor binding residue prediction (binary per-residue, from AlphaFill)
  4. **Auxiliary 3:** Optimal pH prediction (regression, from BRENDA)
  5. **Auxiliary 4:** kcat prediction (regression, from CatPred-DB)
- Shared backbone (ESM + GearNet + BridgeNet), task-specific heads
- Multi-task loss weighting: uncertainty weighting (Kendall et al., CVPR 2018) or GradNorm

### 5.2 Joint Active Site + EC Prediction (GraphEC Pattern)

**Reference:** GraphEC (Song et al., Nature Communications 2024) already uses two-stage training.

**Extension for EnzymeForge (NOT in literature review):**
- **Stage 1:** Pre-train with active site prediction + cofactor binding site prediction (multi-task)
- **Stage 2:** Fine-tune for EC classification using pre-trained representations
- The cofactor binding site prediction task forces the model to learn cofactor-aware representations before EC classification
- Loss weighting: equal weight for active site and cofactor tasks in Stage 1

### 5.3 Multi-Task Loss Balancing

**Reference:** Kendall A, Gal Y, Cipolla R. Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics. CVPR 2018.

**Method:** Learn per-task uncertainty weights that automatically balance the contribution of each task:
```
L_total = sum_i (1 / (2 * sigma_i^2)) * L_i + log(sigma_i)
```
where `sigma_i` is a learnable parameter per task.

**Application to EnzymeForge:**
- Initialize sigma_i = 1.0 for all tasks
- Let the optimizer learn task-specific weights during training
- Monitor per-task losses to detect task conflicts

**Alternative: GradNorm (Chen et al., ICML 2018):**
- Dynamically adjusts loss weights based on gradient norms
- Ensures all tasks train at similar rates
- Hyperparameter: alpha=1.5 (controls gradient norm target)

---

## 6. Self-Supervised and Contrastive Pre-Training

### 6.1 S-PLM: Structure-Aware Protein Language Model

**Reference:** Wang D, et al. S-PLM: Structure-Aware Protein Language Model via Contrastive Learning Between Sequence and Structure. Advanced Science 2025. doi:10.1002/advs.202404212. GitHub: duolinwang/S-PLM.

**Architecture:**
- Sequence encoder: ESM-2 + Structure-Aware Module
- Structure encoder: Swin-Transformer on AlphaFold-predicted contact maps
- Multi-view contrastive learning: aligns sequence and structure representations in a shared latent space
- At inference time: requires only sequence input (structure knowledge is internalized)

**Key Advantage:** Structure-free inference with structure-aware representations.

**Application to EnzymeForge:**
- Use S-PLM embeddings instead of raw ESM-2 embeddings as input to GearNet
- S-PLM already encodes structural information in its sequence embeddings, potentially reducing the need for explicit 3D coordinate input
- Three-way comparison: ESM-2 vs. S-PLM vs. ESM-2 + explicit structure (current approach)

### 6.2 GearNet Geometric Self-Supervised Pre-Training

**Reference:** Zhang Z, et al. Protein Representation Learning by Geometric Structure Pretraining. ICLR 2023.

**Five pre-training tasks for GearNet (NOT yet applied to EnzymeForge):**
1. **Multiview Contrast:** Contrastive learning between different cropped views of the same protein structure
2. **Residue Type Prediction:** Predict masked residue identities from surrounding structure
3. **Distance Prediction:** Predict pairwise residue distances
4. **Angle Prediction:** Predict backbone bond angles
5. **Dihedral Prediction:** Predict backbone dihedral angles (phi, psi)

**Application to EnzymeForge:**
- Pre-train the GearNet component of EnzymeForge on a large set of AlphaFold structures using these geometric tasks
- Then fine-tune on EC prediction with cofactor features
- Pre-training dataset: AlphaFold DB (200M+ structures) or a curated enzyme subset
- Expected benefit: GearNet learns structural patterns relevant to enzyme function before seeing EC labels

**Pre-training Schedule:**
- Dataset: AlphaFold DB Swiss-Prot subset (~500K structures)
- Pre-training epochs: 50-100
- Learning rate: 1e-3 with cosine decay
- Tasks: combine Multiview Contrast + Distance Prediction (best combination per original paper)

### 6.3 DSRPGO: Reconstructive Pre-Training for Function Prediction

**Reference:** DSRPGO: Enhancing Multimodal Protein Function Prediction Through Dual-Branch Dynamic Selection with Reconstructive Pre-Training. arXiv:2511.04040, 2025.

**Core Innovation:**
- **Reconstructive pre-training:** Pre-train by reconstructing low-level protein features (amino acid identity, secondary structure, solvent accessibility) from high-level representations
- **Dynamic selection module (DSM):** At inference, dynamically selects the most informative modality (sequence vs. structure) per protein
- **Bidirectional interaction module:** Enables cross-modal feature exchange

**Application to EnzymeForge:**
- Add reconstructive pre-training objectives: predict cofactor type, active site residues, and secondary structure from the fused BridgeNet representation
- Dynamic selection: let the model learn to weight sequence vs. structure vs. cofactor features per protein (some enzymes may benefit more from cofactor features than others)

---

## 7. Ensembling and Test-Time Strategies

### 7.1 Test-Time Augmentation (TTA) for Proteins

**Approach (adapted from image TTA to protein setting):**

1. **Sequence TTA:** For each test protein, generate k augmented variants via:
   - Conservative amino acid substitutions (BLOSUM62, p_substitution=0.05)
   - Random masking of 5-10% of residues (ESM can handle masked tokens)
   - Homolog retrieval: use top-k retrieved sequences as additional "views"
2. **Structure TTA:** For each test protein:
   - Add Gaussian noise to coordinates (sigma=0.1A)
   - Random rotation (though GearNet should be approximately rotation-invariant)
3. **Aggregate predictions:** Average softmax outputs across augmented views

**Implementation:**
```python
def test_time_augmentation(model, sequence, structure, cofactor, n_aug=5):
    predictions = []
    # Original prediction
    predictions.append(model(sequence, structure, cofactor))
    # Augmented predictions
    for _ in range(n_aug):
        aug_seq = conservative_substitution(sequence, p=0.05)
        aug_struct = add_coordinate_noise(structure, sigma=0.1)
        predictions.append(model(aug_seq, aug_struct, cofactor))
    return torch.stack(predictions).mean(dim=0)
```

**Expected Benefit:** +1-3% F1, especially on boundary cases. Free at training time.

### 7.2 Multi-Seed Ensembling

**Evidence:** CNN ensembles are among the highest-accuracy models for protein engineering tasks (Hie et al., Nature Biotechnology 2024).

**Application to EnzymeForge:**
- Train 5 models with different random seeds
- Ensemble via: (a) average logits, (b) average probabilities, or (c) majority vote
- For MechSplit significance testing: use 5-seed ensembles with paired bootstrap
- Calibration note: ensembles may be poorly calibrated; apply temperature scaling post-hoc

### 7.3 Model Soup (Weight Averaging)

**Reference:** Wortsman M, et al. Model Soups: Averaging Weights of Multiple Fine-tuned Models Improves Accuracy without Increasing Inference Time. ICML 2022.

**Application to EnzymeForge:**
- Train multiple EnzymeForge variants (different learning rates, dropout rates, augmentation strategies)
- Average their weights (not predictions) to create a single "soup" model
- No inference-time cost increase (unlike ensemble prediction averaging)
- Select soup ingredients via greedy search on validation set

---

## 8. Training Schedule Innovations

### 8.1 Deferred Re-Weighting (DRW)

**Reference:** Cao K, et al. Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss. NeurIPS 2019.

**Strategy:**
- Phase 1 (epochs 1 to T_switch): Train with standard loss (no rebalancing)
- Phase 2 (epochs T_switch to T_end): Switch to rebalanced loss (LDAM, class-weighted, or focal with per-class gamma)

**Rationale:** Early training with balanced sampling hurts representation learning; deferred rebalancing improves final classifier quality.

**Application to EnzymeForge:**
- T_switch = 0.8 * total_epochs (e.g., epoch 80 of 100)
- Phase 1: standard focal loss, balanced sampling
- Phase 2: PolyFocal + LDAM margins, class-weighted sampling

### 8.2 Cosine Annealing with Warm Restarts

**Reference:** Loshchilov I, Hutter F. SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR 2017.

**Application to EnzymeForge:**
- Replace current constant LR scheduling with cosine annealing
- Warm restarts every 20 epochs: enables learning rate "resets" that can escape local minima
- Combine with SWA (Stochastic Weight Averaging) during the last 20% of training

**Hyperparameter Recommendations:**
- Initial LR: 1e-3 (GearNet + BridgeNet + classifier)
- LoRA LR: 1e-4
- Cosine period: 20 epochs
- SWA start: epoch 80 (of 100)
- SWA learning rate: 5e-5

### 8.3 Progressive Training: Coarse-to-Fine EC Prediction

**Strategy (novel proposal for EnzymeForge):**
- **Stage 1 (epochs 1-30):** Train on EC digit-1 classification (7 classes)
- **Stage 2 (epochs 31-60):** Expand to EC digit-2 (70+ subclasses), initialize from Stage 1
- **Stage 3 (epochs 61-80):** Expand to EC digit-3 (300+ sub-subclasses)
- **Stage 4 (epochs 81-100):** Full EC digit-4 classification

**Rationale:** Curriculum learning from easy (coarse EC) to hard (fine EC). Each stage provides a warm start for the next, and the model learns hierarchical features progressively.

---

## 9. Label Smoothing and Regularization

### 9.1 Label Smoothing for EC Classification

**Reference:** ICLR 2025 paper: "Towards Understanding Why Label Smoothing Degrades Selective Classification and How to Fix It."

**Key Finding:** Standard label smoothing degrades selective classification (the ability to abstain on uncertain predictions) by suppressing the max logit more when predictions are likely correct. However, Label Smoothing BCE has been shown effective for multi-label settings.

**Application to EnzymeForge:**
- Use Label Smoothing BCE (not standard label smoothing) for the multi-label EC classification head
- Smoothing parameter: epsilon=0.05-0.1 (conservative, to avoid degrading calibration)
- Alternative: only smooth for head classes (frequent EC numbers), keep hard labels for tail classes

**Implementation:**
```python
def label_smoothing_bce(logits, targets, epsilon=0.1):
    smoothed = targets * (1 - epsilon) + (1 - targets) * epsilon / num_classes
    return F.binary_cross_entropy_with_logits(logits, smoothed)
```

### 9.2 R-Drop: Regularized Dropout

**Reference:** Wu X, Luo S, et al. R-Drop: Regularized Dropout for Neural Networks. NeurIPS 2021.

**Core Idea:** Feed each input through the model twice with different dropout masks, then minimize the KL divergence between the two output distributions. This regularizes the model to be consistent across different sub-networks.

**Application to EnzymeForge:**
- Apply R-Drop to the CrossAttention + classifier portion of EnzymeForge
- Alpha (KL weight): 1.0-5.0
- Particularly beneficial for tail EC classes where overfitting is common

---

## 10. Recommended Training Strategy for EnzymeForge

Based on the evidence above, the recommended training strategy combines the highest-evidence innovations:

### Priority 1 (Implement First -- High Evidence, Low Complexity)

| Strategy | Expected Gain | Complexity | Citation |
|----------|--------------|------------|----------|
| LoRA fine-tuning of ESM-C/ProtTrans | +10-15% F1 | Low | SeqProFT 2024, PNAS 2024 |
| PolyFocal Loss | +1-3% F1 | Minimal | PolyLoss ICLR 2022 |
| Deferred Re-Weighting (DRW) | +2-5% tail F1 | Minimal | LDAM NeurIPS 2019 |
| Multi-seed ensembling (5 seeds) | +1-3% F1 | Low | Standard practice |
| Cosine annealing + SWA | +1-2% F1 | Minimal | SGDR ICLR 2017 |

### Priority 2 (Implement Second -- Medium Evidence, Medium Complexity)

| Strategy | Expected Gain | Complexity | Citation |
|----------|--------------|------------|----------|
| LDAM + Balanced Softmax | +3-5% tail F1 | Low-Medium | LDAM NeurIPS 2019 |
| Multi-task: EC + active site + cofactor binding | +3-5% overall | Medium | SELFprot 2025, GraphEC 2024 |
| Retrieved Sequence Augmentation (RSA) | +3-5% F1 | Medium | RSA EMNLP 2024 |
| Protein data augmentation (IGS + BTS from APA) | +5-10% tail | Medium | APA arXiv 2024 |
| GearNet geometric pre-training | +3-5% overall | Medium | GearNet ICLR 2023 |

### Priority 3 (Ablation Study Candidates -- Lower Priority)

| Strategy | Expected Gain | Complexity | Citation |
|----------|--------------|------------|----------|
| MTDP knowledge distillation | Efficiency gain | Medium | MTDP Bioinformatics 2024 |
| S-PLM embeddings | Unclear vs. ESM-C + explicit structure | Medium | S-PLM Advanced Science 2025 |
| Progressive coarse-to-fine training | +1-3% F1 | Medium | Novel proposal |
| Test-time augmentation | +1-2% F1 | Low | Standard practice |
| Embedding-space mixup | +1-3% F1 | Low | Mix-Key BIB 2024 |
| Label smoothing BCE | +0.5-1% F1 | Minimal | ICLR 2025 |
| R-Drop regularization | +1-2% F1 | Low | R-Drop NeurIPS 2021 |
| Model soup | +1-2% F1 | Low | ICML 2022 |

### Proposed Training Pipeline

```
Phase 0: Pre-training (optional but recommended)
  - GearNet geometric pre-training on AlphaFold DB (50 epochs)
  - Multi-task pre-training: active site + cofactor binding (30 epochs)

Phase 1: Main Training (100 epochs)
  Epoch 1-80:  LoRA ESM-C + GearNet + BridgeNet + CrossAttention
               Loss: PolyFocal (gamma=2.0, epsilon_1=2.0)
               Multi-task: EC classification (0.6) + active site (0.2) + cofactor binding (0.2)
               Augmentation: IGS (p=0.15) + RSA (k=16 homologs)
               Schedule: Cosine annealing, T_0=20 epochs

  Epoch 81-100: Switch to DRW
               Loss: PolyFocal + LDAM margins + Balanced Softmax
               SWA: average checkpoints from epoch 85-100

Phase 2: Post-Processing
  - Temperature scaling on validation set
  - Label diffusion (from literature review)
  - Test-time augmentation (5 augmented views)

Phase 3: Ensembling
  - Repeat Phase 1-2 with 5 random seeds
  - Model soup or prediction averaging
```

---

## Formal Citations (New References Not in Literature Review)

1. Leng Z, Tan M, Liu C, et al. PolyLoss: A Polynomial Expansion Perspective of Classification Loss Functions. ICLR 2022. arXiv:2204.12511.

2. Ren J, Yu C, Ma X, et al. Balanced Meta-Softmax for Long-Tailed Visual Recognition. NeurIPS 2020.

3. Cao K, Wei C, Gaidon A, et al. Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss. NeurIPS 2019.

4. Zhang ML, et al. Learning in Imperfect Environment: Multi-Label Classification with Long-Tailed Distribution and Partial Labels. ICCV 2023. arXiv:2304.10539.

5. Schmirler R, et al. Democratizing Protein Language Models with Parameter-Efficient Fine-Tuning. PNAS 2024;121(26):e2405840121.

6. Schreiber A. ESMBind and QBind: LoRA, QLoRA, and ESM-2 for Predicting Binding Sites and Post Translational Modification. bioRxiv 2023.11.13.566930.

7. SeqProFT: Applying LoRA Finetuning for Sequence-only Protein Property Predictions. BMC Bioinformatics 2024. arXiv:2411.11530.

8. Parameter-efficient fine-tuning on large protein language models improves signal peptide prediction. Genome Research 2024;34(9):1445.

9. Schmirler R, et al. Fine-tuning protein language models boosts predictions across diverse tasks. Nature Communications 2024;15:7303. doi:10.1038/s41467-024-51844-2.

10. Shang K, et al. Accurate and efficient protein embedding using multi-teacher distillation learning. Bioinformatics 2024;40(9):btae567. doi:10.1093/bioinformatics/btae567.

11. Schmirler R, et al. Medium-sized protein language models perform well at transfer learning on realistic datasets. Scientific Reports 2025;15. doi:10.1038/s41598-025-05674-x.

12. Ma C, et al. Enhancing Protein Predictive Models via Proteins Data Augmentation: A Benchmark and New Directions. arXiv:2403.00875, 2024.

13. Ma C, Zhao H, et al. Retrieved Sequence Augmentation for Protein Representation Learning. EMNLP 2024. arXiv:2302.12563.

14. Mix-Key: Graph Mixup with Key Structures for Molecular Property Prediction. Briefings in Bioinformatics 2024;25(3):bbae165.

15. SELFprot: Effective and Efficient Multitask Finetuning Methods for Protein Parameter Prediction. J Chem Inf Model 2025;65(8). doi:10.1021/acs.jcim.4c02230.

16. Kendall A, Gal Y, Cipolla R. Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics. CVPR 2018.

17. Wang D, et al. S-PLM: Structure-Aware Protein Language Model via Contrastive Learning Between Sequence and Structure. Advanced Science 2025. doi:10.1002/advs.202404212.

18. Zhang Z, et al. Protein Representation Learning by Geometric Structure Pretraining. ICLR 2023.

19. DSRPGO: Enhancing Multimodal Protein Function Prediction Through Dual-Branch Dynamic Selection with Reconstructive Pre-Training. arXiv:2511.04040, 2025.

20. Wu X, Luo S, et al. R-Drop: Regularized Dropout for Neural Networks. NeurIPS 2021.

21. Wortsman M, et al. Model Soups: Averaging Weights of Multiple Fine-tuned Models Improves Accuracy without Increasing Inference Time. ICML 2022.

22. Loshchilov I, Hutter F. SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR 2017.

23. Towards Understanding Why Label Smoothing Degrades Selective Classification and How to Fix It. ICLR 2025.

24. Survey on Efficient Protein Language Models. Preprints.org, December 2025.

25. Efficient inference, training, and fine-tuning of protein language models. iScience 2025. doi:10.1016/j.isci.2025.112526.
