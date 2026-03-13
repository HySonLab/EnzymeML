# Review Round 2: EnzymeForge Research Proposal (Revised)

## Overall Assessment
**Decision:** MINOR REVISION
**Confidence:** 4/5

## Scores (1-10 scale)
- Novelty: 7/10
- Technical Soundness: 7/10
- Significance: 8/10
- Clarity: 9/10
- Experimental Design: 8/10
- Feasibility: 7/10
- **Average: 7.7/10**

## Summary

The revised proposal is a substantial and commendable rework. The authors have addressed all four critical and all seven major weaknesses from Round 1 with genuine intellectual engagement rather than cosmetic changes. The architecture has been radically simplified from a ~15-innovation stack to a single controlled variable (cofactor features adding ~5K parameters to an otherwise standard ESM-GearNet baseline), the MechSplit benchmark now has an explicit validation protocol against simpler splits, falsifiable hypotheses replace speculative gain ranges, and the timeline has been extended from an unrealistic 10 weeks to a credible 6 months. The proposal now tells the clean, focused story that Nature Communications requires: "Does explicit cofactor encoding improve EC prediction on mechanistically novel enzymes?" Two remaining issues prevent immediate acceptance: the MechSplit composite similarity metric still needs tighter specification, and the pilot experiment decision gates need one additional failure contingency.

## Response to Round 1 Concerns

### Critical 1 (No preliminary results): ADEQUATELY ADDRESSED
The authors have restructured the proposal around a two-phase pilot-then-full approach (Section 6.1). Pilots P1 and P2 have explicit success criteria (>=5% micro-F1 degradation for MechSplit, >=2% improvement for cofactor signal), and a clear decision gate determines whether the full experimental campaign proceeds. Four falsifiable hypotheses (H1-H4) with specific failure interpretations (Section 6.4) replace the previous chain of analogies. While actual results are still not presented (this is a proposal, not a paper), the experimental design now makes it clear exactly what will be measured and what constitutes success or failure. This is the appropriate standard for a proposal.

### Critical 2 (Kitchen-sink architecture): ADEQUATELY ADDRESSED
This is the most impressive change in the revision. The architecture has been reduced to: frozen ESM-C + standard GearNet + cofactor_proj (Linear(21, 256)) + standard BridgeNet + standard MLP. The only novel component adds ~5K parameters. All other innovations (KAN, LoRA, virtual nodes, Uni-Mol, E3FP, BRENDA weighting, bidirectional cross-attention, multi-task learning, TTA, RSA) are explicitly deferred to Section 7 ("Deferred Innovations") with clear rationales for deferral. The deferred innovations table (Section 7) is well-organized and honest about why each is excluded. The controlled comparison (ESM-GearNet vs. EnzymeForge, identical except for cofactor branch) is exactly what I requested.

### Critical 3 (MechSplit validity unproven): ADEQUATELY ADDRESSED
Section 3.2 now includes two validation experiments. Experiment V1 compares four split types (random, sequence-identity-30%, structure-TM-0.5, MechSplit-40%) with an explicit interpretation: if MechSplit-40% degradation is statistically indistinguishable from sequence-identity-30%, MechSplit is declared redundant. Experiment V2 computes correlations between mechanism similarity and sequence identity/TM-score/EC match, with a threshold (r > 0.8 = redundant, r < 0.5 = distinct dimension). The decision gate in Section 6.1 (Pilot P1) adds a practical check: if the validation fails, the paper pivots to cofactor contribution on standard splits only.

### Critical 4 (AlphaFill quality): ADEQUATELY ADDRESSED
Section 5 is entirely new and provides a comprehensive characterization plan: coverage analysis per EC digit-1 class, RMSD comparison against experimental crystal structures stratified by cofactor type, and an honest interpretation caveat acknowledging AlphaFill's qualitative nature. The observation that if cofactor features help despite positional noise, the model captures identity and proximity rather than precise geometry, is a mature scientific framing. The handling of zero-cofactor enzymes (all-zeros feature vector, no special treatment) is reasonable given that the learned projection can naturally learn to ignore zero inputs.

### Major 1 (Conflation of contributions): ADEQUATELY ADDRESSED
Section 1.3 now frames the two contributions as complementary rather than independent: "MechSplit reveals the weakness, cofactor encoding addresses it." This is a stronger framing than separation because it provides a narrative arc. Critically, the decision gate structure (Section 6.1) allows the contributions to be decoupled if necessary: if MechSplit fails validation, the paper focuses on cofactor features on standard splits; if cofactor features fail, MechSplit still stands as a benchmark contribution. This is well-designed.

### Major 2 (Unsubstantiated claims): ADEQUATELY ADDRESSED
The "halving of degradation" claim has been removed entirely and replaced with falsifiable hypothesis H2: ">=3% micro-F1 improvement on MechSplit-40%." The explicit failure interpretation ("If this threshold is not met, we conclude that ESM-C implicitly captures sufficient cofactor-binding geometry") is exactly the right scientific attitude. All four hypotheses (H1-H4) are specific, testable, and have clear negative-result interpretations.

### Major 3 (KAN overstated): ADEQUATELY ADDRESSED
KAN is now deferred to ablation A3, not a core component. It appears only in the deferred innovations table (Section 7) and the ablation matrix (Section 6.3). The macro-F1 claim is no longer front-and-center. This is appropriate.

### Major 4 (Feasibility/timeline): ADEQUATELY ADDRESSED
The timeline has been extended from 10 weeks to 6 months (Section 8). Total training runs have been reduced from 200+ to ~65, with a concrete GPU-hour estimate (~780 GPU-hours = ~8 days on 4x A100). The phased structure (pilot in months 1-2, full MechSplit in months 2-3, full experiments in months 3-5, writing in months 5-6) is realistic. The removal of GearNet pre-training, multi-task learning, and data augmentation from the core pipeline significantly reduces compute requirements.

### Major 5 (Unfair baselines): ADEQUATELY ADDRESSED
Section 6.2 specifies that all baselines use their published configurations, and the key comparison is ESM-GearNet vs. EnzymeForge (identical architecture except cofactor branch). The proposal explicitly states: "Any difference is attributable to cofactor features." Other baselines are contextualized as providing absolute performance references, not controlled comparisons. This is the correct experimental design.

### Major 6 (Training set specification): ADEQUATELY ADDRESSED
Section 3.5 specifies: "The MechSplit training set is the CLEAN ~220K training set minus all enzymes assigned to MechSplit test mechanism clusters." The training distribution is acknowledged as essentially unchanged, which is the correct framing (the experiment measures generalization to held-out mechanism clusters). Test set sizes at each threshold are committed to be reported.

### Major 7 (LoRA interaction): ADEQUATELY ADDRESSED
LoRA is deferred to ablation A4. The core model uses frozen ESM-C, eliminating the gradient balancing and convergence rate concerns entirely. Section 4.3 explicitly states: "Keeping the PLM frozen is a deliberate choice: it ensures that the only trainable difference between our baseline and EnzymeForge is the cofactor branch." The note that "if cofactor features only help with LoRA, the interaction must be understood" shows awareness of the issue.

## Remaining Strengths

1. **Exceptionally clean experimental design.** The controlled comparison (identical model, +/- cofactor features, +5K parameters) is as close to a single-variable experiment as one can achieve in deep learning. This is rare and commendable.

2. **Falsifiable hypotheses with failure interpretations.** H1-H4 each have specific numerical thresholds and explicit interpretations for both positive and negative outcomes. The proposal is designed to produce a publishable result regardless of outcome, including negative results. This reflects strong scientific maturity.

3. **Decision gate structure.** The pilot-then-full approach with decision gates (Section 6.1) means resources are not wasted on a full experimental campaign if the premises fail. The contingency plans for each failure mode (MechSplit redundant: pivot to standard splits; cofactor signal absent: investigate quality, consider Uni-Mol upgrade) are practical.

4. **Deferred innovations table.** Section 7 is unusually honest and well-organized. Each deferred innovation has a clear rationale for deferral, and the table serves as a roadmap for future work rather than a pile of unrealized ideas.

5. **Strong literature integration.** The references remain comprehensive (38 citations), and the positioning against SOTA is precise. The addition of OneProt, EasIFA, and EZSpecificity as evidence for the cofactor hypothesis is well-argued.

6. **AlphaFill characterization plan.** Section 5 goes beyond simple coverage statistics to include RMSD stratified by cofactor type and the insightful observation that feature utility despite positional noise would itself be an informative finding.

7. **Multi-threshold MechSplit reporting.** Reporting at 30/40/50/60% thresholds with frequency stratification (rare/medium/common EC classes) provides a rich characterization of benchmark difficulty rather than a single number.

## Remaining Weaknesses (Critical)

None.

## Remaining Weaknesses (Major)

1. **MechSplit composite similarity metric still underspecified.** Section 3.1 states: "For enzyme pairs covered by M-CSA, we use M-CSA bond-change similarity. For enzyme pairs where only Rhea reactions are available, we use DRFP cosine similarity." This is clearer than "maximum across databases" from v1, but introduces a discontinuity: two enzymes could be assigned different similarity scores depending on which database covers them. The M-CSA bond-change vector overlap and DRFP cosine similarity operate on different scales and may not be directly comparable. If M-CSA similarity of 0.4 and DRFP similarity of 0.4 represent different levels of mechanistic relatedness, the threshold-based splitting will be inconsistent across the dataset. The authors should describe how they will calibrate or normalize these two metrics to a common scale, or alternatively, restrict the MechSplit pilot to M-CSA-only (which they already plan) and only introduce DRFP in the expansion phase with a demonstrated calibration.

2. **Pilot decision gate lacks a combined-failure contingency.** Section 6.1 provides clear contingencies for P1 failure (MechSplit redundant) and P2 failure (no cofactor signal), but does not address the scenario where both pilots fail simultaneously. If MechSplit is redundant AND cofactor features show no signal, the project as currently scoped has no viable path forward. The authors should briefly address this scenario -- for instance, whether they would investigate alternative cofactor representations (e.g., Uni-Mol pocket embeddings instead of one-hot + distance), or whether the negative result itself (ESM-C already captures cofactor information implicitly) would be reported as a finding.

## Remaining Weaknesses (Minor)

1. **Rhea-DRFP validation is deferred but still claimed as core MechSplit.** The abstract states MechSplit uses "M-CSA bond-change vectors and Rhea differential reaction fingerprints (DRFP)," but the pilot (P1) correctly uses only M-CSA. If the DRFP expansion is deferred to Phase 2, the abstract should be softened to indicate this is a planned expansion, not a completed component. The current wording could mislead readers into thinking the full composite metric is already validated.

2. **Missing CATH/FunFam reference for MechSplit validation.** My Round 1 review noted that CATH functional families (FunFam) provide mechanism-aware enzyme family groupings that could validate or complement MechSplit clusters. This reference is still absent. A brief discussion of how MechSplit's mechanism clusters compare to existing functional family classifications (CATH FunFam, Pfam clans) would strengthen the benchmark's positioning and help readers assess its novelty.

3. **ECE and coverage metrics are mentioned but not justified.** Section 3.4 states that ECE and coverage (fraction of EC classes with F1 > 50%) will be reported, "following EC-Bench recommendations." A brief sentence explaining why these metrics matter for MechSplit specifically (e.g., calibration degrades under distribution shift, coverage reveals whether the model abandons rare classes) would help readers who are not familiar with EC-Bench.

4. **Ablation A6 (cofactor-dependent vs. all EC classes) requires careful definition.** Which EC classes are "cofactor-dependent"? This needs an operational definition. EC 1.x.x.x (oxidoreductases) are clearly cofactor-dependent, but many EC 2.x.x.x (transferases) use cofactors while others do not. Using EC digit-1 as a proxy for cofactor dependence is coarse. The authors could instead stratify by whether AlphaFill identifies any cofactor within 10 Angstroms for the majority of enzymes in each EC class, which would be a data-driven definition consistent with their feature extraction.

5. **No discussion of CATHe baseline.** Round 1 noted CATHe (Nallapareddy et al., 2023) as a relevant structure-based EC prediction baseline. It remains uncited. While not critical, its inclusion would strengthen the related work section given that CATHe explicitly uses CATH-based structural features for EC prediction.

6. **The 65 training runs estimate may be slightly optimistic.** The calculation (6 ablation variants x 5 seeds + 5 baselines x 5 seeds + pilots = ~65) does not account for hyperparameter tuning runs, failed runs that need restarting, or the MechSplit validation experiments (V1, V2). A more conservative estimate of 80-100 total runs would be more honest, though still feasible within the timeline.

## New Concerns

1. **Hypothesis H2 threshold (>=3% micro-F1) may be too low to be meaningful.** A 3% micro-F1 improvement on a benchmark where baselines already achieve >85% could be within noise, even with 5 seeds and paired bootstrap. Conversely, on MechSplit-40% where baselines may drop to 60-70% F1, a 3% improvement is more meaningful but also more expected (there is more room to improve). The authors should clarify whether the 3% threshold is absolute or relative, and briefly justify why this threshold represents a scientifically meaningful improvement rather than an arbitrary cutoff. One approach: set the threshold at 2x the standard deviation of baseline performance across seeds.

2. **Frozen ESM-C may limit the cofactor contribution ceiling.** By keeping ESM-C frozen, the sequence encoder cannot adapt its representations to incorporate cofactor information. This is the correct design choice for isolating the cofactor contribution, but it means that the model can only use cofactor features through the BridgeNet fusion layer, not through adapted sequence representations. If H2 fails (cofactor features show <3% improvement with frozen ESM-C), it may be because the fusion mechanism is too limited, not because cofactor information is useless. The authors acknowledge this partially by deferring LoRA to ablation A4, but should note this interpretation risk explicitly.

## Specific Revision Requests (for MINOR REVISION)

1. **Describe how M-CSA bond-change similarity and DRFP cosine similarity will be calibrated to a common scale** for the full MechSplit construction (Phase 2). A simple approach: calibrate both metrics so that a score of 0.5 corresponds to the same percentile of pairwise similarity within each database. Alternatively, restrict the full paper results to M-CSA-only MechSplit and present DRFP expansion as supplementary.

2. **Add a combined-failure contingency** to the decision gate (Section 6.1). One paragraph stating what the project will do if both P1 and P2 fail simultaneously -- whether the negative result is reported, and what follow-up investigations would be pursued.

3. **Soften the abstract's description of MechSplit** to indicate that Rhea-DRFP expansion is a planned extension validated in Phase 2, not a completed component at the time of the pilot. For example: "...constructed by clustering enzymes by catalytic mechanism similarity, primarily from M-CSA bond-change vectors, with planned expansion via Rhea differential reaction fingerprints (DRFP)."

4. **Add an operational definition of "cofactor-dependent EC classes"** for ablation A6 (Section 6.3). Recommend a data-driven definition based on AlphaFill coverage per EC class rather than EC digit-1 membership alone.

5. **Briefly justify the 3% micro-F1 threshold in H2.** Explain whether this is absolute or relative, and why it represents a meaningful improvement. Consider anchoring the threshold to a multiple of cross-seed standard deviation.

6. **Note the interpretation risk** of the frozen-ESM-C design choice: a negative H2 result could reflect fusion limitation rather than cofactor uninformativeness. This does not change the experimental design but should be stated as a caveat in Section 6.4.

## Verdict

The revised proposal has undergone a transformation that directly and substantively addresses every concern from Round 1. The most significant improvements are: (1) the radical architectural simplification from ~15 simultaneous innovations to a single controlled variable, (2) the falsifiable hypotheses with explicit failure interpretations replacing speculative gain extrapolations, (3) the MechSplit validation protocol against simpler splits, and (4) the realistic 6-month timeline replacing the implausible 10-week plan.

The proposal now tells the focused, testable story that Nature Communications requires. The core question -- "Does explicit cofactor encoding improve EC prediction, and does the improvement concentrate on mechanistically novel enzymes?" -- is clear, well-motivated, and answerable with the proposed experiments. The decision gate structure means the project will produce a publishable result regardless of outcome, including informative negative results.

Two major weaknesses remain (MechSplit composite metric calibration and combined-failure contingency), but both are addressable with minor additions that do not require restructuring the proposal. Six minor weaknesses require small clarifications or additions. No critical weaknesses remain.

The average score has improved from 5.7/10 to 7.7/10, reflecting genuine and comprehensive revisions. The proposal is close to the acceptance bar (average >= 8.0, all individual scores >= 7). The remaining gap is attributable primarily to the two major weaknesses, which pull Technical Soundness and Feasibility below their potential. Addressing the six specific revision requests above would likely bring the average to or above 8.0.

**Recommendation: Minor Revision.** Address the six specific revision requests above. No further structural changes are needed. The fundamental ideas are sound, the experimental design is rigorous, and the proposal is now focused enough to produce a clear, attributable result for Nature Communications.
