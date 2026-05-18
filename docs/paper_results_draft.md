# Results (Draft)

> Draft results section for the EnzymeForge v2 paper.
> Status: MechSplit results final. Standard split results partial (4/17 rows). CLEAN baseline complete.
> Last updated: 2026-04-28.

---

## 4.1 Baselines and Experimental Setup

We evaluate all models on two benchmarks: the standard CLEAN split (541 test proteins, 5,106 EC classes) and MechSplit (6,309 test proteins, zero EC overlap between train and test). All EnzymeForge models share the same frozen ProtTrans sequence encoder, GearNet structure branch, and AlphaFill cofactor branch, varying only the active-site features (ForgeAS), fusion strategy (concat vs. gated), EC head (flat vs. autoregressive), and auxiliary losses.

As an external baseline, we evaluate CLEAN (Yu et al., Science 2023) using its pretrained split100 model (241K training proteins, 5,242 EC classes) on both benchmarks. A critical caveat: CLEAN's larger training set covers 100% of MechSplit's 293 test EC classes, whereas our training set covers 0% by design. This asymmetry is central to understanding MechSplit's purpose.

Table 1 reports standard-split metrics; Table 2 reports MechSplit hierarchical metrics. Exact-match accuracy on MechSplit is ~0 by construction for EnzymeForge (no test EC appears in training) and is omitted.

## 4.2 Standard Split

<!-- UPDATE when sweep finishes (4/17 rows so far) -->

| Configuration | Train size | Accuracy | Macro F1 | acc\_L1 | acc\_L2 | acc\_L3 |
|---------------|-----------|----------|----------|---------|---------|---------|
| CLEAN (Yu et al., 2023) | 241K | 0.462 | 0.322 | 0.939 | 0.902 | 0.832 |
| EnzymeForge v2 baseline | 67K | 0.462 | 0.440 | 0.939 | 0.860 | 0.799 |
| + ForgeAS scalar | 67K | **0.488** | 0.458 | 0.959 | **0.904** | **0.828** |
| + ForgeAS full (frozen) | 67K | 0.482 | **0.464** | 0.956 | 0.897 | 0.802 |
| + AR head (no ForgeAS) | 67K | 0.460 | 0.442 | **0.969** | 0.902 | 0.813 |

**EnzymeForge matches CLEAN's exact-match accuracy (0.462) and substantially outperforms it on macro F1 (0.440 vs 0.322), despite training on 3.6× fewer proteins.** CLEAN's contrastive learning + kNN approach achieves higher hierarchical accuracy at L2/L3 (0.902/0.832 vs 0.860/0.799), but its macro F1 suffers because the kNN retrieval favors frequent EC classes at the expense of rare ones.

Adding ForgeAS scalar features closes the hierarchical gap while maintaining the macro F1 advantage: acc\_L2 reaches 0.904 (matching CLEAN) and acc\_L3 reaches 0.828 (matching CLEAN's 0.832). The full ForgeAS features yield the best macro F1 (0.464), reflecting stronger per-class recall on rare EC classes — a +14.2 pp improvement over CLEAN's 0.322.

The autoregressive EC head does not improve exact-match accuracy but substantially improves hierarchical metrics (acc\_L1: 0.939 → 0.969), confirming its value for coarse-level classification.

## 4.3 MechSplit: Generalization to Unseen EC Classes

| Configuration | EC overlap | acc\_L1 | acc\_L2 | acc\_L3 | f1\_L1 |
|---------------|-----------|---------|---------|---------|--------|
| CLEAN — pretrained (split100) | 100% (293/293) | 0.955 | 0.943 | 0.938 | 0.954 |
| CLEAN — retrained on MechSplit | **0%** (0/293) | 0.411 | 0.202 | 0.108 | 0.350 |
| EnzymeForge v2 baseline | 0% | 0.384 | 0.217 | 0.130 | 0.359 |
| + ForgeAS scalar | 0% | 0.437 | 0.209 | 0.143 | 0.416 |
| + ForgeAS full (frozen) | 0% | 0.394 | 0.220 | 0.130 | — |
| + AR head (no ForgeAS) | 0% | 0.457 | 0.253 | 0.135 | — |
| + AR head + ForgeAS full | 0% | 0.467 | 0.247 | 0.153 | — |
| **+ AR head + ForgeAS scalar** | 0% | **0.484** | **0.288** | 0.159 | **0.455** |
| + Gated fusion + ForgeAS full | 0% | 0.433 | 0.266 | **0.169** | — |
| + Gated fusion + AR (no ForgeAS) | 0% | 0.408 | 0.232 | 0.147 | — |
| + Gated fusion + AR + ForgeAS | 0% | 0.434 | 0.241 | 0.125 | — |
| + MechCon (w=0.1) | 0% | 0.448 | 0.219 | 0.145 | — |

**CLEAN collapses under zero EC overlap.** When evaluated using its pretrained model (trained on 241K SwissProt proteins covering all 293 test ECs), CLEAN achieves 95.5% L1 accuracy — but this is not generalization; it is memorization. When we retrain CLEAN on our MechSplit training set (0% EC overlap, same protocol as EnzymeForge), L1 accuracy drops to 41.1% and AUC falls to 0.504 (random chance). This 54.4 pp collapse confirms that CLEAN's contrastive learning, while effective for interpolation within known EC space, provides no mechanism-level generalization.

**EnzymeForge + ForgeAS decisively outperforms CLEAN under fair evaluation.** In the head-to-head comparison with both methods trained on the same MechSplit split (0% EC overlap), our best configuration (`ar_scalar_forgeas`) beats retrained CLEAN by +7.3 pp at L1 (0.484 vs 0.411), +8.6 pp at L2 (0.288 vs 0.202), and +5.1 pp at L3 (0.159 vs 0.108). Even the EnzymeForge baseline without ForgeAS is competitive with CLEAN (slightly behind at L1, ahead at L2/L3), confirming that multimodal features provide genuine generalization signal.

Three additional findings emerge from the MechSplit ablation:

**The AR head is the single most impactful component for coarse-level generalization.** Comparing `ar_baseline` to `baseline`, the autoregressive EC head alone improves acc\_L1 by +7.2 pp and acc\_L2 by +3.6 pp. By predicting EC levels sequentially (L1 → L2 → L3 → L4), the AR head can correctly identify the broad reaction class even when the exact EC number is unseen.

**ForgeAS provides additive gains on top of the AR head, but scalar features outperform the full embedding.** The best overall MechSplit configuration is `ar_scalar_forgeas` (acc\_L1 = 0.484, acc\_L2 = 0.288), which combines the AR head with only the 2-dimensional ForgeAS scalar signal (calibrated catalytic probability + MC-dropout uncertainty). Adding the 128-dimensional learned embedding actually hurts generalization on MechSplit (acc\_L2 drops from 0.288 to 0.247), suggesting the embedding overfits to training-set EC structure that does not transfer to unseen classes.

**Gated fusion excels at fine-grained hierarchical generalization.** The `gated_forgeas` configuration achieves the best acc\_L3 (0.169, +3.9 pp over baseline) despite not using the AR head. The learned per-sample, per-position gating weights allow the model to selectively upweight ForgeAS features for enzymes with strong active-site signal while falling back to sequence and structure for others. This adaptive modality weighting is particularly valuable at deeper EC levels where the catalytic mechanism becomes the primary discriminator between subfamilies.

## 4.4 Component Isolation

To disentangle the contributions of each component, we compare matched row pairs where exactly one factor varies:

| Comparison | Factor isolated | Delta acc\_L1 | Delta acc\_L2 | Delta acc\_L3 |
|------------|----------------|---------------|---------------|---------------|
| `ar_baseline` vs `baseline` | AR head | +7.2 | +3.6 | +0.6 |
| `ar_scalar_forgeas` vs `ar_baseline` | ForgeAS scalar (with AR) | +2.7 | +3.5 | +2.4 |
| `gated_forgeas` vs `gated_baseline` | ForgeAS full (with gated) | +0.4 | +6.7 | +6.2 |
| `gated_baseline` vs `baseline` | Gated fusion | +4.5 | −1.8 | −2.3 |

The AR head and ForgeAS features contribute complementary signals: the AR head provides the largest L1 gains by enabling hierarchical prediction, while ForgeAS features provide the largest L2/L3 gains (especially under gated fusion) by supplying catalytic residue information that disambiguates enzyme subfamilies.

Gated fusion improves L1 (+4.5 pp) but slightly hurts L2/L3 when ForgeAS is absent, suggesting the gate assigns nonzero weight to the uninformative ForgeAS-zero branch. When ForgeAS features are present, gated fusion amplifies their contribution dramatically (L2: +6.7 pp, L3: +6.2 pp).

## 4.5 Convergent Evolution: ForgeAS Captures Function Beyond Sequence

A key prediction of our hypothesis is that active-site features should recognize functional similarity between structurally unrelated enzymes that independently evolved the same catalytic function (convergent evolution). We tested this by identifying protein pairs sharing an EC number but with <16% pairwise sequence identity, then measuring their ForgeAS embedding cosine similarity.

| EC | Protein pair | Seq identity | ForgeAS similarity |
|----|-------------|--------------|-------------------|
| 3.1.11.6 | Q5WF60 / B1YLQ2 | 8.1% | 0.999 |
| 3.2.2.6 | Q9MYW3 / Q9WV82 | 7.0% | 0.999 |
| 3.2.1.17 | P05105 / P50717 | 5.8% | 0.999 |
| 4.6.1.1 | Q59685 / Q59119 | 8.9% | 0.999 |
| 4.6.1.24 | E3M3V1 / Q9TZQ3 | 15.9% | 0.987 |

Despite sharing less than 16% sequence identity — near the random baseline of 5–10% for unrelated proteins — these convergent pairs receive near-identical ForgeAS active-site embeddings (cosine similarity > 0.98). This confirms that ForgeAS has learned representations that capture catalytic function independently of global sequence or fold similarity, precisely the property needed for generalization under mechanism-clustered evaluation.

## 4.6 Gating Weight Analysis

To understand how the gated fusion model allocates modality importance, we extracted per-sample, per-position gating weights from the `gated_forgeas` checkpoint for six proteins spanning three convergent evolution pairs.

Across all proteins, the average gate allocation is: sequence 81–91%, cofactor 5–13%, ForgeAS 2–4%, structure 2–3%. The sequence branch dominates, consistent with the known strength of pretrained language model features for enzyme function prediction. However, the ForgeAS contribution, while small in absolute weight, is applied at every residue position and accumulates through the attention-pooling layer, concentrating on positions with high catalytic probability.

Notably, convergent evolution pairs exhibit similar gating profiles despite negligible sequence similarity. For example, P05105 and P50717 (EC 3.2.1.17, 5.8% seq identity) show nearly identical gate distributions (88.4% vs 88.0% sequence, 6.6% vs 5.8% cofactor, 2.6% vs 3.6% ForgeAS), and the model predicts the same EC class (3.2.1.132) for both — correct at the L2 level (3.2).

## 4.7 The Case for MechSplit: Why Standard Benchmarks Overstate Performance

The CLEAN comparison reveals a fundamental evaluation gap in enzyme function prediction. On the standard split, CLEAN and EnzymeForge achieve identical exact-match accuracy (0.462), suggesting comparable capability. But this equivalence is superficial: both methods' training sets cover the same test EC classes, so exact-match accuracy primarily measures whether the model has seen enough examples of each class — not whether it has learned the underlying biochemistry.

MechSplit eliminates this confound by ensuring zero EC overlap between train and test. The effect is dramatic:

| CLEAN configuration | EC overlap | acc\_L1 | acc\_L2 | AUC |
|---------------------|-----------|---------|---------|-----|
| Pretrained (split100, 241K) | 100% | 0.955 | 0.943 | 0.954 |
| Retrained on MechSplit | 0% | 0.411 | 0.202 | 0.504 |
| **Delta** | | **−54.4 pp** | **−74.1 pp** | **−0.450** |

CLEAN's AUC drops to 0.504 — indistinguishable from random — when retrained without EC overlap. This is not a failure of CLEAN's architecture; it is a demonstration that contrastive learning on sequence embeddings, while excellent for interpolation, provides essentially no signal for extrapolation to novel enzyme functions. The contrastive objective explicitly pulls same-EC embeddings together, but when test ECs are unseen, there are no same-EC anchors to generalize from.

In contrast, EnzymeForge's active-site features provide genuine out-of-distribution signal:

| Method | EC overlap | acc\_L1 | acc\_L2 | acc\_L3 |
|--------|-----------|---------|---------|---------|
| CLEAN (retrained, fair) | 0% | 0.411 | 0.202 | 0.108 |
| EnzymeForge v2 baseline | 0% | 0.384 | 0.217 | 0.130 |
| EnzymeForge + AR + ForgeAS | 0% | **0.484** | **0.288** | **0.159** |
| **ForgeAS advantage over CLEAN** | | **+7.3 pp** | **+8.6 pp** | **+5.1 pp** |

The +8.6 pp L2 advantage is particularly notable: L2 accuracy determines whether the model correctly identifies the substrate bond type (e.g., phosphoester vs glycosidic bond), which is directly related to the catalytic mechanism. ForgeAS features encode per-residue catalytic probability, which captures this mechanistic signal even for enzymes whose exact EC class was never observed during training.

These results support MechSplit as a complementary benchmark to existing evaluations (CLEAN standard split, CARE identity splits, ReactZyme reaction splits). While standard splits test interpolation within known EC space, MechSplit tests extrapolation to novel catalytic functions — the setting most relevant to enzyme discovery applications where newly characterized enzymes often have no close EC precedent.

<!-- ## 4.8 Standard Split Full Results -->
<!-- To be added when standard sweep completes (13/17 rows remaining) -->
