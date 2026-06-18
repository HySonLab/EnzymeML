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
update_row(t1, "EF baseline",      [f"0.466{PM}0.011", f"0.453{PM}0.023", "—",          f"0.930{PM}0.010", f"0.921{PM}0.020"])
update_row(t1, "EF + G + FA",      [f"0.503{PM}0.024", f"0.488{PM}0.009", f"0.944{PM}0.005", f"0.948{PM}0.019", f"0.927{PM}0.040"])
update_row(t1, "EF + G + AR",      [f"0.504{PM}0.015", f"0.492{PM}0.009", f"0.942{PM}0.003", f"0.965{PM}0.005", f"0.969{PM}0.012"])
update_row(t1, "EF + G + AR + FA", [f"0.511{PM}0.015", f"0.496{PM}0.016", f"0.944{PM}0.002", f"0.972{PM}0.007", f"0.974{PM}0.011"])

# --- Table 2 (index 2): MechSplit, EF rows -> 3-seed mean±std ---
t2 = d.tables[2]
update_row(t2, "EF baseline",       [f"0.395{PM}0.013", f"0.194{PM}0.024", f"0.121{PM}0.015", f"0.346{PM}0.011", f"0.098{PM}0.004", f"0.073{PM}0.002"])
update_row(t2, "EF + AR",           [f"0.453{PM}0.029", f"0.260{PM}0.019", f"0.140{PM}0.012", f"0.428{PM}0.015", f"0.139{PM}0.006", f"0.078{PM}0.008"])
update_row(t2, "EF + AR + FA(sc)",  [f"0.481{PM}0.021", f"0.274{PM}0.015", f"0.135{PM}0.021", f"0.428{PM}0.034", f"0.130{PM}0.015", f"0.074{PM}0.011"])
update_row(t2, "EF + G + FA",       [f"0.412{PM}0.019", f"0.229{PM}0.033", f"0.135{PM}0.029", f"0.376{PM}0.057", f"0.114{PM}0.025", f"0.076{PM}0.014"])

# --- Table 3 (index 3): Component ablation, Δ -> 3-seed means ---
t3 = d.tables[3]
update_row(t3, "+ AR vs. base",      ["AR head",       "+5.8", "+6.6",      "+1.8"])
update_row(t3, "+ AR + FA vs. + AR", ["ForgeAS (sc)",  "+2.8", "+1.3",      f"{MN}0.5"])
update_row(t3, "+ G + FA vs. + G",   ["ForgeAS (full)", f"{MN}2.5", f"{MN}0.3", "+1.0"])
update_row(t3, "+ G vs. base",       ["Gated fusion",  "+4.2", "+3.9",      "+0.4"])

# --- Figures: placeholders -> current PNGs ---
fill_placeholder(d.tables[0], "figures/clean_collapse.png", 12)        # Figure 2
fill_placeholder(d.tables[4], "figures/improvement_waterfall.png", 12)  # Figure 3

# --- Figure 1: replace stale 3-panel matplotlib image with current TikZ ---
# the image lives in the empty paragraph just before the "Figure 1." caption
for i, p in enumerate(d.paragraphs):
    if p.text.startswith("Figure 1. EnzymeForge architecture"):
        img_p = d.paragraphs[i - 1]
        for r in list(img_p.runs):
            r._element.getparent().remove(r._element)
        img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        img_p.add_run().add_picture("figures/architecture_panels_for_docx.png", width=Cm(16))
        break

d.save("EnzymeForge_revised.docx")
print("main: tables 1-3 refreshed; Fig 1 (TikZ) + Fig 2/3 embedded.")

# ════════════════════════════════════════════════════════════════════
# SUPPLEMENTARY
# ════════════════════════════════════════════════════════════════════
s = docx.Document("EnzymeForge_Supplementary_revised.docx")
fill_placeholder(s.tables[3],  "figures/detailed_architecture_for_docx.png", 17)  # S1
fill_placeholder(s.tables[8],  "figures/attn_P05105.png", 11)                     # S2a
fill_placeholder(s.tables[9],  "figures/attn_P50717.png", 11)                     # S2b
fill_placeholder(s.tables[10], "figures/mechsplit_l1_heatmap.png", 13)            # S3
fill_placeholder(s.tables[11], "figures/scatter_3_2_1_17.png", 11)                # S4
s.save("EnzymeForge_Supplementary_revised.docx")
print("supplementary: S1-S4 figures embedded (sweep tables left single-seed by design).")
