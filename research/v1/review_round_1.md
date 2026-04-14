# Review Round 1: EnzymeForge Research Proposal

## Overall Assessment
**Decision:** MAJOR REVISION
**Confidence:** 4/5

## Scores (1-10 scale)
- Novelty: 6/10
- Technical Soundness: 5/10
- Significance: 7/10
- Clarity: 7/10
- Experimental Design: 5/10
- Feasibility: 4/10
- **Average: 5.7/10**

## Summary

The proposal introduces EnzymeForge, a multi-modal architecture for EC number prediction that integrates cofactor features from AlphaFill alongside protein language model embeddings and geometric structure representations, plus MechSplit, a mechanism-grounded benchmark derived from M-CSA, Rhea, RetroRules, and KEGG. The core thesis -- that existing benchmarks permit shortcut learning and that cofactor information is an untapped modality -- is well-motivated and timely. However, the proposal suffers from a critical overloading of orthogonal innovations (LoRA, KAN heads, virtual nodes, Uni-Mol, BridgeNet cross-attention, PolyFocal + LDAM + DRW, multi-task learning, TTA, etc.) without a clear attribution framework, presents all quantitative performance claims as extrapolations from unrelated domains rather than preliminary results, and has not demonstrated the fundamental premise -- that MechSplit actually exposes the claimed 15-30% degradation -- with any pilot data.

## Strengths

1. **Timely and important problem framing.** The benchmark-shortcut critique is well-supported by analogies to drug discovery scaffold splits (Gorantla et al., ICANN 2024) and PPI cold-splits (Bernett et al., Brief Bioinform 2024). The observation that no EC predictor encodes cofactor information despite >50% of enzymes requiring cofactors is a genuine gap.

2. **Principled benchmark design.** The dual-filtering strategy for MechSplit (mechanism similarity + sequence identity thresholds) is methodologically sound and directly addresses the confounding between homology-based leakage and mechanism-specific generalization. Multi-threshold reporting (30/40/50/60%) and frequency-stratified evaluation add rigor.

3. **Comprehensive literature coverage.** The proposal cites 57 references spanning 2022-2026, with careful positioning against HIT-EC, ProtDETR, GraphEC, MAPred, CLEAN, and ESM-GearNet. The supporting research reports demonstrate deep familiarity with the landscape (80+ methods surveyed).

4. **Strong external validation for the cofactor hypothesis.** OneProt's finding that binding-site features are the most impactful modality in ablation studies (Flamant et al., PLOS Comp Bio 2025) and EasIFA's 9.68% F1 improvement through cross-attention conditioning on ligand features (Wang et al., Nature Comms 2024) provide credible external support for cofactor-aware encoding.

5. **Well-designed ablation matrix.** The eight ablation studies (A1-A8) are individually well-motivated and would, if executed, provide clear attribution of each component's contribution.

6. **Multi-database mechanism similarity.** Combining M-CSA bond-change vectors, Rhea-DRFP fingerprints, RetroRules templates, and KEGG RC numbers to construct composite mechanism similarity scores is a creative integration that substantially increases coverage beyond M-CSA's 734 entries.

7. **Clear downstream impact narrative.** Applications to ML-guided directed evolution (MODIFY), autonomous biofoundries, cell-free expression, and de novo enzyme design (RFdiffusion2) are concrete and relevant.

## Weaknesses (Critical)

1. **No preliminary results whatsoever.** This is the most serious deficiency. Every quantitative claim is extrapolated from unrelated work: the "15-30% MechSplit degradation" is extrapolated from ReactZyme and PPI cold-splits; the "halving of degradation" is extrapolated from OneProt; the "+15-34% macro-F1" from KAN-EC; the "+10-15% F1" from SeqProFT. Nature Communications requires empirical evidence, not a chain of analogies. At minimum, the authors must demonstrate: (a) that MechSplit actually produces the claimed degradation on at least two baselines, and (b) that cofactor features provide any measurable signal on a simplified model before proposing the full architecture.

2. **Kitchen-sink architecture problem.** The proposal simultaneously introduces: LoRA-adapted ESM-C 6B, GearNet with virtual cofactor nodes, Uni-Mol pocket embeddings, E3FP 3D fingerprints, BRENDA functional role weighting, bidirectional cross-attention BridgeNet, KAN classifier heads, PolyFocal + LDAM + DRW loss, multi-task learning with three objectives, IGS and RSA data augmentation, SWA, label diffusion, test-time augmentation, and 5-seed ensembling. This makes it impossible to attribute improvements to any single innovation. If the final model achieves +5% over baselines, which of the ~15 innovations contributed? The ablation matrix (A1-A8) helps but does not cover all combinations. A Nature Communications paper needs a clear, focused story: "cofactor features improve EC prediction on mechanistically novel enzymes." Everything else is engineering.

3. **MechSplit validity is unproven.** The central claim that mechanism-based splitting exposes 15-30% degradation is an assumption, not a result. Several counter-arguments must be addressed:
   - **Sequence identity already captures mechanism similarity.** If enzymes with similar mechanisms share >30% sequence identity (which is common within EC sub-subclasses), then a standard sequence-identity split at 30% may already separate mechanisms, rendering MechSplit redundant. The authors must show that MechSplit produces degradation *beyond* what a stringent sequence-identity split (e.g., 30%) already causes.
   - **M-CSA coverage is extremely narrow.** 734 enzymes from M-CSA is a tiny fraction of the ~8,698 EC classes in BRENDA. The expansion via Rhea-DRFP and RetroRules is described but not validated. Do DRFP similarity scores actually correlate with mechanistic similarity? What is the coverage overlap between M-CSA, Rhea, RetroRules, and KEGG?
   - **Composite similarity metric is undefined.** "Maximum across available databases" is a vague aggregation strategy. If M-CSA says two enzymes are mechanistically similar but DRFP says they are not, which prevails? The weighting and validation of the composite score is missing.

4. **AlphaFill cofactor quality is not addressed.** The authors acknowledge AlphaFill's warning that transplanted cofactors "should be interpreted qualitatively" but then propose using them as quantitative features (distances, 3D embeddings). This is a fundamental methodological concern:
   - What is the RMSD distribution of AlphaFill transplanted cofactors versus experimental crystal structures?
   - How many enzymes in the CLEAN/MechSplit datasets have experimental cofactor structures available, and how does feature quality differ between experimental and transplanted cofactors?
   - If AlphaFill transplantation quality varies by cofactor type (likely high for NAD+, lower for rare cofactors), this introduces systematic bias.

## Weaknesses (Major)

1. **Conflation of two independent contributions.** MechSplit (a benchmark) and EnzymeForge (an architecture) are distinct contributions that could and arguably should be separate papers. Bundling them creates a paper where neither receives adequate depth. The benchmark contribution requires validation showing that it reveals something CLEAN/EC-Bench/CARE do not. The architecture contribution requires controlled experiments showing cofactor features help. Combining them means the paper is evaluated on the weaker of the two, which currently is MechSplit.

2. **The "halving of degradation" claim is not substantiated.** The proposal states EnzymeForge will "halve the MechSplit degradation (7-15% residual drop)." This is derived from OneProt's binding-site ablation on GO prediction, not on EC prediction, and not on mechanism-based splits. The transferability of this finding to the specific MechSplit setting is speculative. OneProt's binding-site encoder captures binding pockets generally (including substrate pockets), which is broader than cofactor-specific encoding.

3. **KAN-EC gains are overstated and misleading.** The proposal cites "+15-34% macro-F1" from KAN-EC, but the original paper reports this on specific architectures and datasets. Macro-F1 is highly sensitive to rare classes; a +34% macro-F1 gain could come entirely from improving a handful of rare EC classes from 0% to 30% F1. The proposal should cite micro-F1 gains (which are more modest at +15.7%) and contextualize the macro-F1 claim. Furthermore, KAN-EC is an existing published method -- using it in EnzymeForge is an engineering choice, not a novel contribution.

4. **Computational feasibility concerns.** The proposed pipeline requires:
   - ESM-C 6B inference (or QLoRA fine-tuning) for all training proteins
   - GearNet pre-training on ~500K AlphaFold structures (50 epochs)
   - Uni-Mol pocket embedding pre-computation for all cofactor binding sites
   - AlphaFill parsing for all training proteins
   - BRENDA SPARQL queries for cofactor functional roles
   - E3FP fingerprint computation for all cofactor conformations
   - Multi-task training with three objectives over 100 epochs
   - 5-seed ensembling with 8 ablation variants = 40+ full training runs

   On 4x A100 40GB GPUs, this is extremely ambitious for a 10-week timeline. A single full EnzymeForge training run may take days given the model complexity. The 40 training runs for ablations and ensembles could take months.

5. **Unfair baseline comparison risk.** If EnzymeForge uses LoRA-adapted ESM-C 6B, KAN heads, virtual nodes, multi-task learning, TTA, label diffusion, and 5-seed ensembles, but baselines (CLEAN, GraphEC, etc.) are run in their default configurations without comparable enhancements, the comparison is confounded. The improvement may come from LoRA + ensembling, not cofactor features. The authors must either (a) apply comparable enhancements to baselines, or (b) ablate every enhancement individually, which is infeasible for all baselines.

6. **Missing training data specification for MechSplit.** MechSplit test set construction is described, but the training set composition is unclear. If the training set is CLEAN's ~220K enzymes minus MechSplit test enzymes, then the training distribution is essentially unchanged and the "degradation" measures generalization to held-out mechanism clusters. But if the training set is also restricted to mechanism clusters, it becomes much smaller, fundamentally changing the experiment. This must be specified.

7. **LoRA + GearNet interaction is unclear.** The proposal fine-tunes ESM-C with LoRA while simultaneously training GearNet from scratch (or from geometric pre-training). These operate at different learning rate scales and convergence rates. How are gradients balanced? Does GearNet pre-training conflict with ESM-C LoRA adaptation? The multi-phase training pipeline has potential instabilities that are not discussed.

## Weaknesses (Minor)

1. **Language support for enzyme nomenclature is irrelevant.** The proposal mentions multi-language extraction from the Chrome extension project (via CLAUDE.md context), which is unrelated to enzyme function prediction. This appears to be contextual bleed-through and should be ignored, but it suggests the proposal may not have been carefully proofread.

2. **"Expected results" section reads as wish-fulfillment.** Section 6.1 presents a stack of expected gains that sum to implausible totals. If LoRA gives +10-15%, KAN gives +15-34%, PolyFocal gives +3-5%, and cofactors halve degradation, the combined model would surpass all baselines by enormous margins. In practice, gains are subadditive and often interfere. The expected results should be more conservative and clearly state that gains are upper bounds from non-comparable settings.

3. **Missing error analysis plan.** What happens when EnzymeForge predicts incorrectly on MechSplit? The proposal discusses no plan for qualitative error analysis (e.g., case studies of failures, attention visualization, cofactor feature importance plots). For a Nature Communications paper, understanding *why* the model fails is as important as showing that it succeeds.

4. **AlphaFold3 ablation (A7) is impractical.** AlphaFold3 is server-only with rate limits. Running it for thousands of enzymes in the CLEAN dataset is infeasible within the timeline.

5. **Reference [57] (RFdiffusion2) has no formal citation.** It is referenced as "Institute for Protein Design, December 2025" without a DOI, journal, or preprint identifier. If unpublished, it should be cited cautiously.

6. **No discussion of multi-functional enzymes.** Enzymes with multiple EC numbers (moonlighting enzymes) are not addressed. How does EnzymeForge handle multi-label prediction? Is the problem formulated as multi-class or multi-label? This affects loss function choice and evaluation metrics.

7. **BRENDA SPARQL endpoint reliability.** The proposal depends on BRENDA's SPARQL knowledge graph for cofactor functional role weighting. This is described as a "prototype" in the BRENDA 2026 paper. Depending on an experimental API for a critical feature extraction step is risky.

## Questions for Authors

1. Can you provide *any* preliminary results showing that: (a) MechSplit degrades at least one baseline by >10% F1 relative to the standard CLEAN split, and (b) adding even the simplest cofactor features (the existing [L, 21] one-hot + distance encoding) improves EC prediction by a measurable amount on any dataset?

2. How does MechSplit degradation compare to a simple sequence-identity split at 30%? If a 30% sequence identity split produces comparable degradation, what does MechSplit add beyond what already exists (e.g., the CLEAN New-392/New-815 splits, which already enforce some sequence dissimilarity)?

3. What is the correlation between your composite mechanism similarity score and: (a) sequence identity, (b) structural TM-score, (c) EC number match at each digit level? Without this, MechSplit's added value over simpler splits is unclear.

4. For the ~5,000 enzymes claimed for MechSplit via Rhea-DRFP expansion: how many of these overlap with the CLEAN training set? If coverage is low, MechSplit becomes a very small test set, limiting statistical power.

5. How will you ensure fair baseline comparisons? Specifically, will you apply LoRA fine-tuning and KAN heads to ESM-GearNet (the closest baseline) to isolate the cofactor contribution?

6. What is your plan if the MechSplit degradation is <10% for all baselines? This is plausible if mechanism similarity correlates highly with sequence similarity.

7. Has any pilot experiment been conducted to verify that AlphaFill cofactor features are available and non-degenerate for the majority of CLEAN dataset enzymes? What fraction of CLEAN enzymes have no AlphaFill cofactor within 10 Angstroms of any residue?

8. The proposal mentions "per-residue cofactor features." For enzymes without cofactors (roughly 40-50% of characterized enzymes), how are these features handled? All zeros? This creates a massive class imbalance in the feature space itself.

9. Is EC prediction formulated as multi-class or multi-label? The loss functions described (PolyFocal, LDAM, Balanced Softmax) are all single-label classification losses. How do you handle enzymes with multiple EC annotations?

10. What is the expected MechSplit test set size at each threshold? If at threshold 30% only 200 enzymes remain in the test set, statistical power for multi-class evaluation is severely limited.

## Specific Revision Requests

1. **Provide pilot results (Critical).** Before submitting, conduct at minimum: (a) construct a preliminary MechSplit using M-CSA's 734 enzymes, (b) evaluate CLEAN and ESM-GearNet on standard vs. MechSplit splits, (c) train a simplified EnzymeForge (ESM-C frozen + GearNet + simple cofactor one-hot) and show that cofactor features provide measurable improvement. This can be done on a small scale in 2-3 weeks.

2. **Simplify the architecture to a focused narrative (Critical).** Choose ONE primary contribution: either MechSplit benchmark or cofactor-aware encoding. If choosing cofactor encoding, present the simplest version that works (one-hot + distance) before layering Uni-Mol/E3FP/BRENDA. If choosing MechSplit, the benchmark validation is the core contribution and the model can be simpler.

3. **Validate MechSplit against simpler splits (Critical).** Show that MechSplit causes degradation *beyond* what a sequence-identity split at 30% and a structure-similarity split (TM-score < 0.5) already produce. Without this, MechSplit's added value is unclear.

4. **Characterize AlphaFill coverage and quality (Major).** Report: (a) what fraction of CLEAN/MechSplit enzymes have AlphaFill cofactors, (b) the RMSD distribution of transplanted vs. experimental cofactor positions for the subset with crystal structures, (c) how the model handles enzymes without cofactors.

5. **Design a fair baseline comparison protocol (Major).** Either (a) apply comparable enhancements (LoRA, ensembling) to all baselines, or (b) define a "controlled comparison" where only cofactor features differ and everything else is held constant. The most convincing experiment is: ESM-GearNet-BridgeNet (no cofactor) vs. ESM-GearNet-BridgeNet (with cofactor), both with identical training procedures.

6. **Reduce the number of simultaneous innovations (Major).** Remove or defer to supplementary: E3FP fingerprints, BRENDA SPARQL weighting, bidirectional cross-attention BridgeNet, TTA, RSA augmentation, and progressive coarse-to-fine training. Present them as "future directions" or supplementary ablations, not core contributions.

7. **Revise expected results to be falsifiable (Major).** Replace speculative gain ranges with specific hypotheses: "We hypothesize that cofactor features will improve micro-F1 by at least X% on MechSplit-40% (the threshold at which mechanism clusters are separated at 40% similarity). If the improvement is < Y%, we will conclude that cofactor information provides insufficient signal beyond what sequence and structure encode."

8. **Add qualitative analysis plan (Minor).** Describe case studies you will present: e.g., CYP family enzymes where cofactor type (heme) varies, zinc metallohydrolases where metal identity determines EC sub-subclass, NAD+/NADP+-dependent oxidoreductases where cofactor specificity distinguishes sub-subclass.

9. **Specify the multi-class vs. multi-label formulation (Minor).** Clarify how multi-functional enzymes are handled and ensure loss functions are compatible.

10. **Provide a realistic timeline (Minor).** The current 10-week plan is extremely optimistic for the scope described. A more realistic timeline would allocate 4-6 weeks to pilot experiments (requests 1-4 above) before committing to the full architecture.

## Missing References

1. **EC-Bench extended analysis.** Saeedeh et al. (2026) provide detailed analysis of which metrics are most informative for different model types. The proposal cites EC-Bench but does not leverage its findings about metric selection.

2. **Enzyme function prediction via masked inverse folding.** The ESM-IF1 approach used in ProteinGPT could serve as a lightweight structure encoder alternative to GearNet, but is not discussed.

3. **FunFam / CATH-based function prediction.** The CATH functional family resource provides mechanism-aware enzyme family groupings that could validate or complement MechSplit clusters. Not cited.

4. **DeepEC (Moon et al., 2023).** An older but important EC prediction baseline with well-documented performance on multiple splits. Should be included for completeness.

5. **ProteInfer (Sanderson et al., 2023).** Google's EC prediction model trained on UniProt annotations with comprehensive calibration analysis. Relevant to the calibration metrics discussion.

6. **CATHe (Nallapareddy et al., 2023).** Uses CATH-based structural features for EC prediction, directly relevant to the structure-function relationship the paper explores.

## Verdict

The proposal addresses a genuinely important problem -- the absence of mechanism-grounded benchmarks and cofactor-aware encoding in enzyme function prediction -- and the two core ideas (MechSplit and cofactor features) are sound in principle. However, it does not meet the bar for Nature Communications in its current form for three interconnected reasons.

First, the complete absence of preliminary results makes it impossible to evaluate whether the core claims hold. The proposal is built entirely on extrapolations from adjacent domains (drug discovery scaffold splits, PPI cold-splits, OneProt binding-site ablations), but these analogies may not transfer to the specific EC prediction setting. MechSplit may produce only modest degradation if mechanism similarity correlates strongly with sequence similarity; cofactor features may provide negligible signal if ESM-C already implicitly captures cofactor-binding-site geometry through its pre-training.

Second, the architecture is overloaded to the point where attribution is impossible. A Nature Communications paper should tell a clean story: "We identified that cofactor information is missing from EC predictors, and adding it specifically improves generalization to mechanistically novel enzymes." Instead, the proposal adds ~15 orthogonal innovations and hopes the total improvement is large enough to impress. This strategy is fragile: if the improvement is modest (e.g., +3% micro-F1), reviewers cannot determine whether cofactor features helped or whether LoRA/KAN/ensembling drove the gain.

Third, feasibility is a serious concern. The 10-week timeline for constructing a multi-database benchmark, implementing a complex multi-modal architecture, reproducing 7 baselines, running 8 ablation variants with 5 seeds each (=200+ training runs), and writing a Nature Communications paper is unrealistic even for a well-resourced lab.

The path to acceptance requires: (a) pilot results demonstrating both MechSplit degradation and cofactor utility, (b) a dramatically simplified architecture where cofactor encoding is the clear differentiator, (c) a fair comparison protocol where the only variable is cofactor features, and (d) a realistic 6-month timeline. With these changes, the core contribution -- mechanism-grounded evaluation with cofactor-aware prediction -- could make a strong Nature Communications paper. Without them, the proposal is a well-researched wish list rather than a scientific study.

**Recommendation: Major Revision.** Address all critical and major weaknesses before resubmission. The fundamental ideas have merit, but rigorous validation and architectural focus are non-negotiable.
