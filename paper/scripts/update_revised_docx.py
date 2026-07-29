"""Update the hand-revised DOCX files IN PLACE: refresh the multi-seed headline
tables and swap figure placeholders / stale images for the current 2026-06-16
figures. Preserves all reviewer-revision prose and TODO markers.

Run from the paper/ directory:  python3 scripts/update_revised_docx.py
"""
import os
import docx
from docx.shared import Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")

PM = "±"   # ±
MN = "−"   # − (matches the minus glyph already in the docx tables)


def set_cell(cell, text):
    """Set a cell's text, preserving the first run's formatting."""
    p = cell.paragraphs[0]
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r.text = ""
    else:
        p.add_run(text)


def update_row(table, key, values):
    """Find the row whose first cell == key and overwrite the remaining cells."""
    for row in table.rows:
        if row.cells[0].text.strip() == key:
            for ci, v in enumerate(values, start=1):
                set_cell(row.cells[ci], v)
            return True
    raise KeyError(f"row {key!r} not found")


def fill_placeholder(table, png, width_cm):
    """Replace a 1x1 placeholder table's bracket text with the image only.
    Each placeholder is already followed by a real 'Figure N.' caption
    paragraph, so we must NOT add another caption here."""
    cell = table.rows[0].cells[0]
    cell.text = ""                       # drop the "[Figure N — ... Insert PNG]" text
    p_img = cell.paragraphs[0]
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(png, width=Cm(width_cm))


# ════════════════════════════════════════════════════════════════════
# MAIN PAPER
# ════════════════════════════════════════════════════════════════════
d = docx.Document("EnzymeForge_revised.docx")

# --- Table 1 (index 1): Standard split, EF rows -> 3-seed mean±std ---
t1 = d.tables[1]
update_row(t1, "EF baseline",      [f"0.466{PM}0.012", f"0.453{PM}0.023", f"0.942{PM}0.006", f"0.930{PM}0.010", f"0.921{PM}0.020"])
update_row(t1, "EF + G + FA",      [f"0.503{PM}0.024", f"0.488{PM}0.009", f"0.944{PM}0.005", f"0.948{PM}0.019", f"0.927{PM}0.040"])
update_row(t1, "EF + G + AR",      [f"0.504{PM}0.015", f"0.492{PM}0.009", f"0.933{PM}0.002", f"0.965{PM}0.006", f"0.969{PM}0.012"])
update_row(t1, "EF + G + AR + FA", [f"0.511{PM}0.015", f"0.496{PM}0.016", f"0.933{PM}0.006", f"0.972{PM}0.007", f"0.974{PM}0.011"])

# --- Table 2 (index 2): MechSplit, EF rows -> 3-seed mean±std ---
t2 = d.tables[2]
update_row(t2, "EF baseline",       [f"0.395{PM}0.013", f"0.194{PM}0.024", f"0.121{PM}0.014", f"0.346{PM}0.011", f"0.098{PM}0.004", f"0.073{PM}0.002"])
update_row(t2, "EF + AR",           [f"0.453{PM}0.029", f"0.260{PM}0.019", f"0.140{PM}0.012", f"0.428{PM}0.015", f"0.139{PM}0.006", f"0.078{PM}0.008"])
update_row(t2, "EF + AR + FA(sc)",  [f"0.481{PM}0.021", f"0.274{PM}0.015", f"0.135{PM}0.021", f"0.428{PM}0.034", f"0.130{PM}0.015", f"0.074{PM}0.011"])
update_row(t2, "EF + G + FA",       [f"0.412{PM}0.019", f"0.229{PM}0.033", f"0.135{PM}0.029", f"0.376{PM}0.057", f"0.114{PM}0.025", f"0.076{PM}0.014"])

# --- Table 3 (index 3): Component ablation, Δ -> 3-seed means ---
t3 = d.tables[3]
update_row(t3, "+ AR vs. base",      ["AR head",       "+5.8", "+6.6",      "+1.8"])
update_row(t3, "+ AR + FA vs. + AR", ["ForgeAS (sc)",  "+2.8", "+1.3",      f"{MN}0.5"])
update_row(t3, "+ G + FA vs. + G",   ["ForgeAS (full)", f"{MN}2.5", f"{MN}0.3", "+1.0"])
update_row(t3, "+ G vs. base",       ["Gated fusion",  "+4.2", "+3.9",      "+0.4"])

# --- Table 1 caption: note the recovered seed-42 baseline AUROC (idempotent) ---
NOTE = (" The seed-42 EF baseline AUROC was recovered by re-evaluating the "
        "saved checkpoint (the metric postdates that run); the re-evaluation "
        "reproduces its logged accuracy and macro F1 exactly.")
for p in d.paragraphs:
    if p.text.startswith("Table 1. Standard split results"):
        if NOTE.strip() not in p.text:
            p.runs[-1].text = p.runs[-1].text.rstrip() + NOTE
        break
else:
    raise KeyError("Table 1 caption paragraph not found")

# --- Results prose: AUROC discussion, post tie-correction (idempotent) ---
# The AR-head rows dropped to 0.933 once AUROC was computed with tie-corrected
# ranks, so GraphEC (0.941, always sklearn) now edges them out; the old
# sentence claimed EF matched it at 0.944.
OLD_AUROC_SENTENCE = (
    "GraphEC achieves comparable AUROC (0.941 vs. 0.944), indicating similar "
    "ranking ability but substantially weaker calibration and accuracy."
)
NEW_AUROC_SENTENCE = (
    "On AUROC the picture is more even: GraphEC reaches 0.941, comparable to "
    "the best EF variant (0.944, EF + G + FA) and slightly above the two "
    "AR-head variants (0.933 each). The AR head factorises the prediction as "
    "a parent-conditioned cascade, so probability mass off the predicted "
    "hierarchy path is suppressed; this sharpens top-1 and coarse-level "
    "decisions but discards information that a full-ranking metric such as "
    "AUROC rewards."
)
for p in d.paragraphs:
    if OLD_AUROC_SENTENCE in p.text:
        for r in p.runs:
            if OLD_AUROC_SENTENCE in r.text:
                r.text = r.text.replace(OLD_AUROC_SENTENCE, NEW_AUROC_SENTENCE)
                break
        else:
            raise RuntimeError("AUROC sentence spans multiple runs; edit by hand")
        break

# --- Results prose: disclose the reduced-data comparison (idempotent) ---
DATA_NOTE = (
    " This comparison matches the test set but not the training set. When EF "
    "is retrained on the ~31K-protein subset for which GraphEC-style inputs "
    "can be generated, the margin largely disappears (+4.0 pp accuracy, "
    "\u22121.2 pp macro F1 against GraphEC; Supplementary Table S7), so most "
    "of the standard-split margin reflects training-set size rather than "
    "architecture. The mechanism-aware results below, where all methods are "
    "retrained on identical data, are the more informative comparison."
)
for p_ in d.paragraphs:
    if "EF is a single model while GraphEC averages 5 folds." in p_.text:
        if "reflects training-set size" not in p_.text:
            p_.runs[-1].text = p_.runs[-1].text.rstrip() + DATA_NOTE
        break
else:
    raise KeyError("results prose paragraph for the data note not found")

# --- Figures: placeholders -> current PNGs ---
fill_placeholder(d.tables[0], "figures/clean_collapse.png", 12)        # Figure 2
fill_placeholder(d.tables[4], "figures/improvement_waterfall.png", 12)  # Figure 3

# Figure 1 (the multi-panel (a)/(b)/(c) architecture image) is left UNTOUCHED:
# the clean original in the docx matches its caption, and the current
# architecture_panels.pdf clips interior text. The main paper PDF uses the
# inline TikZ version instead.

d.save("EnzymeForge_revised.docx")
print("main: tables 1-3 refreshed; Fig 2/3 embedded (Fig 1 preserved).")

# ════════════════════════════════════════════════════════════════════
# SUPPLEMENTARY
# ════════════════════════════════════════════════════════════════════
s = docx.Document("EnzymeForge_Supplementary_revised.docx")

# --- Table S4 (index 4): AUROC column ---
# Recomputed for every row with the tie-corrected estimator
# (scripts/recompute_auroc.py -> reports/auroc_tiecorrected.json); each
# re-evaluation reproduces its checkpoint's logged metrics exactly. AR-head
# rows drop 0.008-0.015 vs the pre-fix values; other rows are unchanged.
s4 = s.tables[4]
S4_AUROC = {
    "G + FA": "0.942",
    "G + AR": "0.932",
    "AR + FA (full)": "0.920",
    "G + AR + FA": "0.936",
    "stage2 + FA": "0.948",
    "G": "0.939",
    "FA (sc)": "0.943",
    "mechcon + FA": "0.954",
    "FA (full, frozen)": "0.937",
    "mechcon (low wt)": "0.948",
    "sigmoid + FA": "0.946",
    "sigmoid + AR + FA": "0.927",
    "baseline": "0.941",
    "AR": "0.923",
    "AR + FA (sc)": "0.921",
    "sigmoid": "0.943",
    "EDL + FA †": "0.589",
}
auroc_col = [c.text.strip() for c in s4.rows[0].cells].index("AUROC")
for key, val in S4_AUROC.items():
    for row in s4.rows:
        if row.cells[0].text.strip() == key:
            set_cell(row.cells[auroc_col], val)
            break
    else:
        raise KeyError(f"S4 row {key!r} not found")

# Caption promises "best per column in bold"; filling the five recovered
# AUROCs moves the column max to mechcon + FA (0.954), off the two 0.948 rows.
auroc_vals = []
for row in s4.rows[1:]:
    txt = row.cells[auroc_col].text.strip()
    auroc_vals.append(float(txt) if txt not in ("—", "") else None)
best = max(v for v in auroc_vals if v is not None)
for row, val in zip(s4.rows[1:], auroc_vals):
    want = val is not None and abs(val - best) < 1e-9
    for p in row.cells[auroc_col].paragraphs:
        for r in p.runs:
            r.bold = want

# --- Table S6 (index 6): NEW-392 subset ---
# Values from reports/fair_comparison/fair_comparison_new392.json. The DOCX
# copy had four stale cells (accL1 for the two gated+FA rows, and top-5 for
# EF + G + AR + FA and GraphEC).
# Same correction in the supplementary prose (idempotent).
OLD_SUPP = ("GraphEC’s AUROC (0.941) is comparable to EnzymeForge’s "
            "(0.944), indicating similar ranking ability but substantially "
            "weaker calibration.")
NEW_SUPP = ("GraphEC’s AUROC (0.941) is comparable to the best "
            "EnzymeForge variant (0.944, gated + ForgeAS) and slightly above "
            "the AR-head variants (0.933), which trade full-ranking quality "
            "for sharper hierarchical decisions.")
for p in s.paragraphs:
    if OLD_SUPP in p.text:
        for r in p.runs:
            if OLD_SUPP in r.text:
                r.text = r.text.replace(OLD_SUPP, NEW_SUPP)
                break
        else:
            raise RuntimeError("supp AUROC sentence spans runs; edit by hand")
        break

s6 = s.tables[6]
update_row(s6, "GraphEC (5-fold)",  ["0.370", "0.328", "0.951", "0.778", "0.503", "0.548"])
update_row(s6, "EF baseline",       ["0.531", "0.505", "0.953", "0.967", "0.640", "0.671"])
update_row(s6, "EF + G + FA",       ["0.577", "0.554", "0.949", "0.974", "0.630", "0.676"])
update_row(s6, "EF + G + AR + FA",  ["0.556", "0.554", "0.944", "0.982", "0.656", "0.671"])

fill_placeholder(s.tables[3],  "figures/detailed_architecture_for_docx.png", 17)  # S1
fill_placeholder(s.tables[8],  "figures/attn_P05105.png", 11)                     # S2a
fill_placeholder(s.tables[9],  "figures/attn_P50717.png", 11)                     # S2b
fill_placeholder(s.tables[10], "figures/mechsplit_l1_heatmap.png", 13)            # S3
fill_placeholder(s.tables[11], "figures/scatter_3_2_1_17.png", 11)                # S4
s.save("EnzymeForge_Supplementary_revised.docx")
print("supplementary: S4 AUROC column + S6 refreshed; S1-S4 figures embedded "
      "(sweep tables left single-seed by design).")
