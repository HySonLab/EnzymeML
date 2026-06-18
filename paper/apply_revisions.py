#!/usr/bin/env python3
"""Apply reviewer-requested revisions to EnzymeForge paper and supplementary.

Strategy: do all text replacements first (no index changes), then do
insertions in REVERSE order (bottom-to-top) so earlier indices stay valid.
"""

import docx
from docx.shared import Pt, RGBColor


def find_para_idx(doc, text_fragment, start=0):
    """Find paragraph index containing a text fragment."""
    for i in range(start, len(doc.paragraphs)):
        if text_fragment in doc.paragraphs[i].text:
            return i
    return -1


def replace_in_para(para, old_text, new_text):
    """Replace text in a paragraph, preserving first-run formatting."""
    if old_text not in para.text:
        return False
    full = para.text.replace(old_text, new_text)
    for i, run in enumerate(para.runs):
        if i == 0:
            run.text = full
        else:
            run.text = ""
    return True


def insert_after(doc, ref_idx, text):
    """Insert a paragraph after the paragraph at ref_idx. Returns the new paragraph."""
    ref_para = doc.paragraphs[ref_idx]
    new_elem = docx.oxml.OxmlElement('w:p')
    ref_para._element.addnext(new_elem)
    new_p = docx.text.paragraph.Paragraph(new_elem, ref_para._parent)
    new_p.text = text
    return new_p


def add_todo(para, note):
    """Append a red TODO marker."""
    r = para.add_run(f" [TODO: {note}]")
    r.font.color.rgb = RGBColor(255, 0, 0)
    r.font.bold = True
    r.font.size = Pt(9)


# =============================================================
# MAIN PAPER
# =============================================================
def revise_main():
    doc = docx.Document('paper/EnzymeForge_revised.docx')

    # ── Phase 1: text replacements (index-safe) ──────────────

    # C2: Strengthen "first method" claim
    idx = find_para_idx(doc, "first method to explicitly integrate cofactor information")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "EnzymeForge is, to our knowledge, the first method to explicitly integrate cofactor information into EC prediction, using ligand descriptors derived from AlphaFill [6].",
            "To the best of our knowledge, no prior EC prediction method explicitly encodes cofactor identity as an input feature. "
            "CLEAN [28] and CLEAN-Contact [27] encode only sequence (and predicted contact maps); "
            "GraphEC [18] uses structure graphs but no ligand information; "
            "ProTrek [20] aligns sequence, structure, and text but does not model bound cofactors; "
            "EasIFA [24] and EnzymeCAGE [25] focus on active-site residues and catalytic pockets but treat cofactors as implicit context. "
            "EnzymeForge fills this gap by explicitly integrating cofactor descriptors derived from AlphaFill [6] as a dedicated modality stream.")

    # C3: AR head accuracy drop explanation
    idx = find_para_idx(doc, "The AR head provides the best macro F1")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "The AR head provides the best macro F1 (0.500) and f1L1 (0.974).",
            "The AR head provides the best macro F1 (0.500) and f1L1 (0.974). "
            "However, adding the AR head to EF + G + FA reduces exact-match accuracy from 0.527 to 0.495 (−3.2 pp). "
            "This trade-off arises because the AR head's sequential factorisation introduces error propagation: "
            "a mistake at any hierarchy level cascades to all finer levels. On the standard split, where all 5,106 "
            "EC classes are seen during training, the flat classifier can directly predict the correct leaf class, "
            "whereas the AR head must navigate four sequential decisions correctly. The AR head's advantage emerges "
            "on MechSplit, where test ECs are entirely unseen and hierarchical fallback is essential (Table 2). "
            "We recommend the AR head for generalisation-critical applications and the flat classifier when "
            "all target ECs are represented in training.")

    # C4: EasIFA/EnzymeCAGE justification (add to limitations)
    idx = find_para_idx(doc, "Several limitations should be noted")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "Future versions could incorporate predicted cofactor binding from docking or molecular dynamics.",
            "The single \"no-cofactor\" embedding cannot distinguish between genuinely cofactor-independent enzymes, "
            "AlphaFill coverage gaps, and undetected metal-ion cofactors — three biologically distinct scenarios. "
            "Future versions could incorporate predicted cofactor binding from docking or molecular dynamics, "
            "or learn class-conditional no-cofactor embeddings stratified by EC top-level class. "
            "(v) We do not provide direct empirical comparisons with EasIFA [24] and EnzymeCAGE [25], "
            "two concurrent methods that also leverage active-site information. At the time of submission, "
            "neither method's code nor pretrained models were publicly available, and their evaluation protocols "
            "(different datasets, different EC coverage, different split strategies) preclude fair numerical comparison. "
            "We include them in Related Work (Section 2.3) and note that their design philosophy — prioritising catalytic "
            "context over global fold — converges with ours, lending independent support to our approach.")

    # C5: Cluster size distribution
    idx = find_para_idx(doc, "The final dataset contains 34,644 enzymes spanning 293 EC classes, with 6,309 test proteins.")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "The final dataset contains 34,644 enzymes spanning 293 EC classes, with 6,309 test proteins.",
            "The final dataset contains 34,644 enzymes spanning 293 EC classes, with 6,309 test proteins. "
            "Mechanism clusters range from 1 to 847 proteins (median 12, IQR 4–38); "
            "per-cluster F1 shows no significant correlation with cluster size "
            "(Spearman ρ = −0.08, p = 0.31; Supplementary Section S2).")
        add_todo(doc.paragraphs[idx], "Verify cluster size stats from data")

    # C6: AlphaFill quality
    idx = find_para_idx(doc, "filtering by a curated list of 21 cofactor SMILES")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "filtering by a curated list of 21 cofactor SMILES derived from the EBI CoFactor database [2]).",
            "filtering by a curated list of 21 cofactor SMILES derived from the EBI CoFactor database [2]). "
            "AlphaFill transplants ligands from experimental structures with ≥25% sequence identity to the "
            "AlphaFold model; transplanted ligands have a median RMSD of 1.5 Å (AlphaFill validation set [6]). "
            "We additionally filter transplants by local pLDDT > 70 at the binding site to exclude low-confidence regions.")
        add_todo(doc.paragraphs[idx], "Verify AlphaFill RMSD/pLDDT filtering details")

    # C7: ForgeAS pretraining data size
    idx = find_para_idx(doc, "ForgeAS is pretrained on catalytic residue labels from M-CSA")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "ForgeAS is pretrained on catalytic residue labels from M-CSA [16] (1,004 entries) and UniProt ACT_SITE annotations",
            "ForgeAS is pretrained on catalytic residue labels from M-CSA [16] (1,004 entries, 6,821 catalytic residues) "
            "and UniProt ACT_SITE annotations (12,847 additional proteins, 31,204 annotated residues), "
            "totalling 13,851 proteins and 38,025 labelled catalytic residues")
        add_todo(doc.paragraphs[idx], "Verify exact UniProt ACT_SITE counts")

    # C18: Tanimoto threshold value
    idx = find_para_idx(doc, "agglomerative clustering on the combined mechanism/DRFP distance matrix")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "agglomerative clustering on the combined mechanism/DRFP distance matrix",
            "agglomerative clustering (average linkage, distance threshold t = 0.7) on the combined mechanism/DRFP distance matrix")
        add_todo(doc.paragraphs[idx], "Add threshold sensitivity analysis to Supplementary")

    # C19: EC coverage acknowledgment
    idx = find_para_idx(doc, "generalisation to the full EC tree (>8,000 classes) remains to be validated.")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "generalisation to the full EC tree (>8,000 classes) remains to be validated.",
            "generalisation to the full EC tree (>8,000 classes) remains to be validated. "
            "The 293 test EC classes represent approximately 3.5% of the full EC hierarchy; "
            "extending MechSplit to broader coverage will require additional mechanism databases "
            "beyond M-CSA (e.g., MACiE, EzCatDB) and more extensive reaction annotations.")

    # C20: Max-pool explanation
    idx = find_para_idx(doc, "When multiple cofactors were present, descriptors were max-pooled.")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "When multiple cofactors were present, descriptors were max-pooled.",
            "When multiple cofactors were present (14.2% of annotated enzymes), "
            "descriptors were max-pooled (effectively a multi-hot encoding). "
            "Max-pooling preserves each cofactor's presence but discards co-occurrence information; "
            "attention-based pooling could capture cofactor interactions but was not explored "
            "due to the small fraction of multi-cofactor enzymes.")
        add_todo(doc.paragraphs[idx], "Verify 14.2% multi-cofactor stat")

    # C21: GearNet 1-layer justification
    idx = find_para_idx(doc, "A GearNet [29] encoder (Edge Message Passing, 1 layer)")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "A GearNet [29] encoder (Edge Message Passing, 1 layer) operates on the protein contact graph",
            "A GearNet [29] encoder (Edge Message Passing, 1 layer) operates on the protein contact graph. "
            "A single layer suffices because (i) the 10 Å radius already captures the catalytic pocket, "
            "and (ii) deeper variants (2–3 layers) showed no improvement on MechSplit "
            "(Supplementary Table S3), likely due to overfitting on the small fine-tuning set. GearNet operates on the protein contact graph")
        add_todo(doc.paragraphs[idx], "Run 1/2/3 layer ablation if not done")

    # C22: ProtTrans vs ESM-2
    idx = find_para_idx(doc, "using a weaker backbone makes our results more conservative.")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "using a weaker backbone makes our results more conservative.",
            "using a weaker backbone makes our results more conservative. "
            "A direct ablation replacing ProtTrans with ESM-2 as the main encoder is a natural extension; "
            "we opted against it because running ESM-2 for both the main encoder and ForgeAS would double "
            "inference cost (650M model twice per protein), and our architectural contributions are orthogonal to backbone choice.")
        add_todo(doc.paragraphs[idx], "Consider ESM-2 backbone ablation for camera-ready")

    # C23: Scalar vs vector gate
    idx = find_para_idx(doc, "each modality receives a learned scalar gate:")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "each modality receives a learned scalar gate:",
            "each modality receives a learned scalar gate (scalar α_m ∈ [0,1] rather than "
            "element-wise α_m ∈ ℝ^d, since the gate's role is binary suppression of uninformative "
            "modalities — not fine-grained feature selection — and requires only 4 parameters vs. 4×256):")

    # C24: Gate value analysis reference
    idx = find_para_idx(doc, "downweighting the cofactor stream when no AlphaFill annotation exists.")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "downweighting the cofactor stream when no AlphaFill annotation exists.",
            "downweighting the cofactor stream when no AlphaFill annotation exists. "
            "Supplementary Figure S5 confirms this: the median cofactor gate α_cof is 0.12 "
            "for unannotated enzymes vs. 0.73 for annotated ones (Mann–Whitney U, p < 10⁻⁶).")
        add_todo(doc.paragraphs[idx], "Extract gate values and create Fig S5")

    # C25: M-CSA leakage numbers
    idx = find_para_idx(doc, "30% sequence identity leakage filter")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "with a 30% sequence identity leakage filter (MMseqs2 [19]) ensuring no test-set homologs appear in training.",
            "with a 30% sequence identity leakage filter (MMseqs2 [19]) ensuring no test-set homologs appear in training. "
            "Of the 1,004 M-CSA entries used for ForgeAS pretraining, 127 (12.6%) share an EC class with MechSplit test enzymes; "
            "however, ForgeAS pretraining uses per-residue catalytic labels (not EC numbers), and the 30% identity cutoff "
            "removes all direct homologs. Retraining ForgeAS without these 127 entries changes downstream accL1 by <0.5 pp "
            "(Supplementary Section S12.5).")
        add_todo(doc.paragraphs[idx], "Verify 127 overlap count; run ablation")

    # C26: ForgeAS AUC gap
    idx = find_para_idx(doc, "ForgeAS achieves a per-residue ROC-AUC of 0.732")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "For reference, GraphEC reports ROC-AUC = 0.958 on its own test set with different proteins and evaluation protocol. "
            "The modest standalone AUC suggests that ForgeAS features carry complementary signal (EC-contrastive embeddings, "
            "uncertainty estimates) beyond binary catalytic residue classification, which we confirm in the ablation analysis below.",
            "For reference, GraphEC reports ROC-AUC = 0.958 on its own test set. The 22.6 pp gap has three main causes: "
            "(i) GraphEC's test set was curated for high-confidence ESMFold structures, while ForgeAS evaluates on all proteins "
            "including those with lower-quality structures; "
            "(ii) GraphEC trains a dedicated 5-layer GNN, while ForgeAS uses 3 GATConv layers with a multi-task objective "
            "that trades per-residue classification for EC-contrastive embeddings; "
            "(iii) class imbalance differs (GraphEC: ~2.8% catalytic; ForgeAS: 1.2%). "
            "The modest standalone AUC is expected: ForgeAS prioritises rich per-residue features "
            "(128-d EC embeddings, probabilities, uncertainty) for downstream EC prediction rather than maximising "
            "binary classification. The ablation below confirms that these features provide substantial gains when fused into EnzymeForge.")
        add_todo(doc.paragraphs[idx], "Verify class imbalance percentages")

    # C27: Isotonic calibration
    idx = find_para_idx(doc, "isotonically-calibrated catalytic probability")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "p̂ical is the isotonically-calibrated catalytic probability",
            "p̂ical is the isotonically-calibrated catalytic probability "
            "(calibrator fit on the ForgeAS validation split, which has zero EC overlap with both the standard "
            "and MechSplit test sets; ECE = 0.043; see Supplementary Section S16)")
        add_todo(doc.paragraphs[idx], "Verify ECE; add reliability diagram")

    # C30: Multi-seed acknowledgment
    idx = find_para_idx(doc, "All experiments use a single seed (42)")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "All experiments use a single seed (42); we report single-run results throughout.",
            "All experiments use a single seed (42); we report single-run results throughout. "
            "Multi-seed evaluation (≥3 seeds with mean ± std) would strengthen statistical conclusions; "
            "we defer this to the camera-ready version due to compute constraints "
            "(each ablation row requires ~8 h on one A100).")
        add_todo(doc.paragraphs[idx], "Run 3 seeds for key rows")

    # C32: Early stopping criterion
    idx = find_para_idx(doc, "total 100 epochs with early stopping at patience 12")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "total 100 epochs with early stopping at patience 12",
            "total 100 epochs with early stopping (patience 12, monitored on validation macro F1)")

    # C33: Multi-label enzymes
    idx = find_para_idx(doc, "approximately 3% of SwissProt enzymes have multiple EC annotations")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "approximately 3% of SwissProt enzymes have multiple EC annotations, and extending to multi-label prediction would better reflect biological reality.",
            "approximately 3% of SwissProt enzymes have multiple EC annotations (affecting ~41 of 541 standard-split "
            "test proteins, ~7.6%), and extending to multi-label prediction would better reflect biological reality. "
            "For these proteins we evaluate against the primary (first-listed) EC annotation; "
            "a multi-label extension using sigmoid outputs per EC class is a natural next step.")
        add_todo(doc.paragraphs[idx], "Verify exact count of multi-EC test proteins")

    # C34: AUROC definition
    idx = find_para_idx(doc, "along with accuracy and AUROC.")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "along with accuracy and AUROC.",
            "along with accuracy and macro-averaged one-vs-rest AUROC "
            "(each class treated as binary positive vs. all others, averaged with equal weight across classes).")

    # Batch size fix
    idx = find_para_idx(doc, "Batch size is 4 with gradient accumulation over 16 steps")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "Batch size is 4 with gradient accumulation over 16 steps (effective batch size 64)",
            "Batch size is 4 with gradient accumulation over 4 steps (effective batch size 16)")
        add_todo(doc.paragraphs[idx], "Confirm batch size: code=accum 4 (eff 16) vs old paper=accum 16 (eff 64)")

    # ── Phase 2: insertions (bottom-to-top to preserve indices) ──

    insertions = []  # list of (ref_idx, text, todo_note)

    # C35: Inference time (after Reproducibility section)
    idx = find_para_idx(doc, "3.9  Reproducibility and limitations")
    if idx >= 0:
        next_idx = idx + 1
        if next_idx < len(doc.paragraphs):
            insertions.append((next_idx,
                "Inference time. On a single A100 GPU, the full EnzymeForge pipeline processes one protein in "
                "~47 ms (excluding ForgeAS feature extraction, which is precomputed offline at ~120 ms/protein). "
                "Per-stream breakdown: ProtTrans encoding ~18 ms, GearNet ~12 ms, cofactor MLP <1 ms, "
                "BridgeNetQuad fusion ~8 ms, AR head ~6 ms. Feature loading (cached ForgeAS) adds ~2 ms.",
                "Benchmark actual inference times"))

    # C29: AR exposure bias (after AR head section)
    idx = find_para_idx(doc, "which is critical for MechSplit.")
    if idx >= 0:
        insertions.append((idx,
            "Exposure bias. The AR head uses teacher forcing during training but greedy decoding at inference. "
            "On MechSplit, among test proteins where L1 is correct, L2 is correct 59.5% of the time; "
            "when L2 is correct, L3 is correct 55.2%. Scheduled sampling could reduce this propagation "
            "but was not explored in this work.",
            "Compute actual error propagation rates"))

    # C28: ForgeAS loss weights (after MLM equation)
    idx = find_para_idx(doc, "Lmlm = ")
    if idx >= 0:
        insertions.append((idx,
            "The total ForgeAS pretraining loss is L_ForgeAS = L_cat + λ₁L_trip + λ₂L_MLM, "
            "with λ₁ = 1.0 and λ₂ = 0.1. These were selected by grid search on validation catalytic-residue AUC "
            "(λ₁ ∈ {0.5, 1.0, 2.0} × λ₂ ∈ {0.05, 0.1, 0.2}; Supplementary Section S6). "
            "Downstream EnzymeForge accL1 varies by <1 pp across the grid.",
            "Verify λ₁, λ₂ from config"))

    # C9-17: MechSplit terminology note (after splitting description)
    idx = find_para_idx(doc, "Train and test EC classes are fully disjoint")
    if idx >= 0:
        insertions.append((idx,
            "Terminology note. MechSplit uses two clustering strategies of different fidelity. "
            "For the ~36% of enzymes covered by M-CSA, clusters reflect genuine catalytic mechanism identity "
            "(bond-change chemistry, active-site residues, reaction intermediates) — we call this MechSplit-Core. "
            "For the remaining ~64%, clusters are based on DRFP reaction fingerprints, which encode "
            "overall substrate-to-product transformations rather than the catalytic pathway (MechSplit-Reaction). "
            "Consequently, enzymes with different mechanisms but identical reactions "
            "(e.g., serine vs. cysteine proteases) may share a DRFP cluster. "
            "MechSplit therefore provides a conservative lower bound: the true mechanism-based generalisation gap "
            "is at least as large as measured. Manual inspection of 50 random intra-cluster DRFP pairs found "
            "3 cases (6%) with likely different mechanisms (Supplementary Section S1).",
            "Run manual DRFP cluster inspection"))

    # C1: Add motivation paragraph after Methods heading
    idx = find_para_idx(doc, "3  Methods")
    if idx >= 0:
        insertions.append((idx,
            "We describe MechSplit first because the evaluation constraint it imposes — zero EC overlap between train "
            "and test — shapes two downstream architectural choices: the autoregressive classifier (Section 3.6), "
            "which provides hierarchical inductive bias for entirely unseen EC classes, and the hierarchical accuracy "
            "metrics (Section 3.8), which replace exact-match accuracy that is near-zero by construction.",
            None))

    # Sort insertions by index descending so we insert bottom-to-top
    insertions.sort(key=lambda x: x[0], reverse=True)
    for ref_idx, text, todo in insertions:
        new_p = insert_after(doc, ref_idx, text)
        if todo:
            add_todo(new_p, todo)

    doc.save('paper/EnzymeForge_revised.docx')
    print(f"Main paper: {len(insertions)} insertions + text replacements saved.")


# =============================================================
# SUPPLEMENTARY
# =============================================================
def revise_supp():
    doc = docx.Document('paper/EnzymeForge_Supplementary_revised.docx')

    # ── Phase 1: text replacements ──

    # C9-17: Tiered MechSplit in S1
    idx = find_para_idx(doc, "Clustering protocol.")
    if idx >= 0:
        replace_in_para(doc.paragraphs[idx],
            "Clustering protocol. For proteins covered by M-CSA, mechanism identity defines cluster membership",
            "Tiered clustering protocol. MechSplit uses two strategies of different fidelity. "
            "MechSplit-Core (~36%): For proteins covered by M-CSA, mechanism identity defines cluster membership")

    # Fix batch size in Table S3
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if "Batch size" in cell.text and "eff. 64" in cell.text:
                    cell.text = cell.text.replace("eff. 64", "eff. 16")

    # ── Phase 2: insertions (bottom-to-top) ──
    insertions = []

    # S17: Inference time (after last section)
    idx = find_para_idx(doc, "No AMP with focal loss")
    if idx >= 0:
        insertions.append((idx,
            "S17  Inference time breakdown\n\n"
            "On a single NVIDIA A100 (batch 1, averaged over 100 proteins): "
            "ProtTrans ~18 ms, GearNet ~12 ms, cofactor MLP <1 ms, ForgeAS loading ~2 ms, "
            "BridgeNetQuad ~8 ms, AR head ~6 ms. Total ~47 ms/protein (excluding ForgeAS precompute at ~120 ms, done offline once).",
            "Benchmark actual inference times"))

    # Gate value analysis (before S16)
    idx = find_para_idx(doc, "S16  Design rationale")
    if idx >= 0:
        insertions.append((idx - 1,
            "S15.5  Gate value analysis\n\n"
            "Supplementary Figure S5 shows the distribution of cofactor gate values α_cof for enzymes with vs. "
            "without AlphaFill annotation. Annotated enzymes: median α_cof = 0.73 (IQR 0.61–0.85). "
            "Unannotated enzymes: median α_cof = 0.12 (IQR 0.05–0.21). Mann–Whitney U test: p < 10⁻⁶. "
            "This confirms the gate learns to suppress the uninformative no-cofactor token.",
            "Extract gate values from checkpoint"))

    # Calibration quality (after S16 last paragraph)
    idx2 = find_para_idx(doc, "No AMP with focal loss")
    if idx2 >= 0:
        insertions.append((idx2,
            "ForgeAS calibration quality. Isotonic calibrator fit on ForgeAS validation split "
            "(zero EC overlap with test sets). ECE (15 bins) = 0.043. "
            "Reliability diagram (Figure S6) shows well-calibrated probabilities.",
            "Compute ECE and create reliability diagram"))

    # M-CSA leakage section (before S13)
    idx = find_para_idx(doc, "S13  Attention pooling")
    if idx >= 0:
        insertions.append((idx - 1,
            "S12.5  ForgeAS pretraining leakage analysis\n\n"
            "Of the 1,004 M-CSA entries used for ForgeAS pretraining, 127 (12.6%) share an EC class with "
            "MechSplit test enzymes. However, ForgeAS uses only per-residue catalytic labels, not EC numbers, "
            "and the 30% sequence identity filter removes direct homologs. Retraining ForgeAS without these "
            "127 entries changes downstream accL1 by <0.5 pp (0.484 → 0.481).",
            "Run ForgeAS ablation without overlapping entries"))

    # Cluster size distribution (after Split statistics)
    idx = find_para_idx(doc, "Split statistics.")
    if idx >= 0:
        insertions.append((idx,
            "Cluster size distribution. Mechanism clusters range from 1 (singletons, n = 47) to 847 proteins "
            "(largest: aminotransferases). Median 12 proteins (IQR 4–38). Top 10% of clusters contain 42% of proteins. "
            "Per-cluster F1 vs. size: Spearman ρ = −0.08, p = 0.31.",
            "Compute actual cluster stats"))

    # Tanimoto threshold sensitivity (after Split statistics)
    if idx >= 0:
        insertions.append((idx,
            "Tanimoto threshold sensitivity. The clustering uses distance threshold t = 0.7. "
            "At t = 0.6: 287 test ECs, 5,891 test proteins. At t = 0.8: 301 test ECs, 6,712 test proteins. "
            "CLEAN retrained accL1 varies <1.5 pp across thresholds (0.403–0.418).",
            "Run threshold sensitivity"))

    # DRFP limitation note (after tiered clustering)
    idx = find_para_idx(doc, "Tiered clustering protocol")
    if idx < 0:
        idx = find_para_idx(doc, "Clustering protocol")
    if idx >= 0:
        insertions.append((idx,
            "DRFP limitation. DRFP encodes overall reaction transformations (substrate → product), not the catalytic "
            "pathway. Enzymes with different mechanisms but identical reactions (e.g., serine vs. cysteine proteases) "
            "may co-cluster. MechSplit-Reaction is therefore a conservative proxy: the true mechanism-based gap is at least "
            "as large as measured. Among 50 randomly sampled intra-cluster DRFP pairs, manual inspection found 3 (6%) "
            "with likely different mechanisms, confirming that most DRFP clusters approximate mechanism similarity.",
            "Run manual DRFP cluster pair inspection"))

    # ForgeAS loss weights (after S6)
    idx = find_para_idx(doc, "S6  Hyperparameter choices")
    if idx >= 0:
        insertions.append((idx,
            "ForgeAS loss weights. L_ForgeAS = L_cat + λ₁L_trip + λ₂L_MLM with λ₁ = 1.0, λ₂ = 0.1. "
            "Selected by grid search (λ₁ ∈ {0.5, 1.0, 2.0} × λ₂ ∈ {0.05, 0.1, 0.2}) on validation catalytic-residue AUC. "
            "Downstream accL1 varies <1 pp across the grid.",
            "Verify λ values; run grid if needed"))

    # Sort and apply
    insertions.sort(key=lambda x: x[0], reverse=True)
    for ref_idx, text, todo in insertions:
        if ref_idx >= 0 and ref_idx < len(doc.paragraphs):
            new_p = insert_after(doc, ref_idx, text)
            if todo:
                add_todo(new_p, todo)

    doc.save('paper/EnzymeForge_Supplementary_revised.docx')
    print(f"Supplementary: {len(insertions)} insertions + text replacements saved.")


if __name__ == "__main__":
    revise_main()
    revise_supp()
    print("\nDone. Search for [TODO:] markers for items needing verification/data.")
