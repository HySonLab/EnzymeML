"""Build editable DOCX with real text, embedded figure PNGs, and formatted tables."""
import re
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")

doc = Document()
for s in doc.sections:
    s.page_width = Cm(21.0)
    s.page_height = Cm(29.7)
    s.top_margin = Cm(2.54)
    s.bottom_margin = Cm(2.54)
    s.left_margin = Cm(2.54)
    s.right_margin = Cm(2.54)

sn = doc.styles["Normal"]
sn.font.name = "Times New Roman"
sn.font.size = Pt(11)
sn.paragraph_format.line_spacing = 1.5
sn.paragraph_format.space_after = Pt(6)


def h1(t):
    h = doc.add_heading(t, 1)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
        r.font.size = Pt(14)


def h2(t):
    h = doc.add_heading(t, 2)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
        r.font.size = Pt(12)


def add_para(t, bold=False, italic=False, size=11, color=None, align=None):
    pp = doc.add_paragraph()
    if align:
        pp.alignment = align
    r = pp.add_run(t)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    if color:
        r.font.color.rgb = color
    return pp


def add_fig(path, caption, w=14):
    pp = doc.add_paragraph()
    pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pp.add_run().add_picture(path, width=Cm(w))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cp.add_run(caption)
    cr.font.size = Pt(9)
    cr.italic = True


def add_tbl(hdrs, rows, caption=""):
    if caption:
        add_para(caption, bold=True, size=10)
    t = doc.add_table(rows=1 + len(rows), cols=len(hdrs))
    t.style = "Light Shading Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, hd in enumerate(hdrs):
        c = t.rows[0].cells[i]
        c.text = hd
        for pp in c.paragraphs:
            for r in pp.runs:
                r.bold = True
                r.font.size = Pt(9)
    for ri, row in enumerate(rows):
        for ci, v in enumerate(row):
            c = t.rows[ri + 1].cells[ci]
            c.text = str(v)
            for pp in c.paragraphs:
                for r in pp.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def strip_latex(t):
    t = re.sub(r"(?<!\\)%.*?$", "", t, flags=re.MULTILINE)
    for cmd in ["textbf", "textit", "emph", "texttt"]:
        t = re.sub(rf"\\{cmd}\{{([^}}]+)\}}", r"\1", t)
    t = re.sub(r"~?\\cite\{([^}]+)\}", r"[\1]", t)
    t = re.sub(r"\\ref\{([^}]+)\}", r"[\1]", t)
    t = re.sub(r"\\label\{[^}]+\}", "", t)
    t = re.sub(r"\\url\{([^}]+)\}", r"\1", t)
    t = t.replace("\\,", " ").replace("{,}", ",").replace("\\_", "_")
    t = t.replace("\\&", "&").replace("\\%", "%").replace("$", "")
    t = re.sub(r"\\[a-zA-Z]+\[[^\]]*\]\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\[a-zA-Z]+", "", t)
    t = t.replace("{", "").replace("}", "")
    t = re.sub(r" +", " ", t)
    return t.strip()


def add_section_text(filepath):
    with open(filepath) as f:
        tex = f.read()
    for env in ["figure\\*", "figure", "table", "equation", "align"]:
        tex = re.sub(
            rf"\\begin\{{{env}\}}.*?\\end\{{{env}\}}", "", tex, flags=re.DOTALL
        )
    tex = re.sub(
        r"\\begin\{itemize\}(.*?)\\end\{itemize\}", r"\1", tex, flags=re.DOTALL
    )
    tex = re.sub(r"\\item\s*", "  - ", tex)
    parts = re.split(r"\\subsection\*?\{([^}]+)\}", tex)
    i = 0
    while i < len(parts):
        pt = parts[i].strip()
        if not pt:
            i += 1
            continue
        if i + 1 < len(parts) and len(pt) < 100 and "\n" not in pt:
            h2(strip_latex(pt))
            i += 1
            continue
        cl = strip_latex(pt)
        if len(cl) < 5:
            i += 1
            continue
        for pp in cl.split("\n\n"):
            pp = pp.strip()
            if pp and len(pp) > 5:
                add_para(pp)
        i += 1


# ══════════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════════
tp = doc.add_paragraph()
tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
tr = tp.add_run(
    "EnzymeForge: Mechanism-grounded evaluation and active-site-aware "
    "multimodal fusion for enzyme function prediction"
)
tr.font.size = Pt(16)
tr.bold = True

ap = doc.add_paragraph()
ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
ap.add_run(
    "Han Le Hoang Ngoc\u00b9, Hieu Nguyen Van\u00b9, Son Hy Truong\u00b9*"
).font.size = Pt(11)
ap2 = doc.add_paragraph()
ap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
r2 = ap2.add_run("\u00b9HySonLab | *sonht@hcmiu.edu.vn")
r2.font.size = Pt(10)
r2.italic = True

# ══════════════════════════════════════════════════════════════
# ABSTRACT
# ══════════════════════════════════════════════════════════════
h1("Abstract")
with open("main.tex") as f:
    main = f.read()
for label, pat in [
    ("Motivation", r"Motivation:(.*?)Results:"),
    ("Results", r"Results:(.*?)Availability and Implementation:"),
    ("Availability", r"Availability and Implementation:(.*?)Contact:"),
]:
    m = re.search(pat, main, re.DOTALL)
    if m:
        pp = doc.add_paragraph()
        rb = pp.add_run(f"{label}: ")
        rb.bold = True
        rb.font.size = Pt(10)
        rt = pp.add_run(strip_latex(m.group(1)))
        rt.font.size = Pt(10)

# ══════════════════════════════════════════════════════════════
# SECTIONS
# ══════════════════════════════════════════════════════════════
h1("1  Introduction")
add_section_text("sections/introduction.tex")

h1("2  Related Work")
add_section_text("sections/related_work.tex")

h1("3  Methods")
add_section_text("sections/methods.tex")

h1("4  Results")

# Figures
add_fig(
    "figures/architecture_panels_for_docx.png",
    "Figure 1. EnzymeForge architecture. "
    "(a) Overall pipeline (b) BridgeNetQuad fusion & AR head (c) ForgeAS predictor.",
    16,
)

add_fig(
    "figures/clean_collapse.png",
    "Figure 2. CLEAN collapses under mechanism-aware evaluation. "
    "Retrained CLEAN acc_L1 drops from 0.950 to 0.411 on MechSplit.",
    10,
)

# Results text
add_section_text("sections/results.tex")

# Tables
add_tbl(
    ["Model", "Acc", "mF1", "AUROC", "acc_L1", "f1_L1"],
    [
        ["CLEAN", ".490", ".332", "\u2014", ".950", ".950"],
        ["GraphEC (5-fold)*", ".366", ".264", ".950", ".804", ".839"],
        ["", "", "", "", "", ""],
        ["EF baseline", ".466\u00b1.012", ".297\u00b1.011", ".942\u00b1.006", ".930\u00b1.010", ".921\u00b1.020"],
        ["EF + G + FA", ".503\u00b1.024", ".328\u00b1.014", ".944\u00b1.005", ".948\u00b1.019", ".927\u00b1.040"],
        ["EF + G + AR", ".504\u00b1.015", ".331\u00b1.009", ".933\u00b1.002", ".965\u00b1.006", ".969\u00b1.012"],
        ["EF + G + AR + FA", ".511\u00b1.015", ".329\u00b1.009", ".933\u00b1.006", ".972\u00b1.007", ".974\u00b1.011"],
    ],
    "Table 1. Standard split (541 test, 5,106 EC). G=gated, FA=ForgeAS, AR=autoregressive. "
    "EF rows are mean\u00b1std over 3 seeds (42, 43, 44); CLEAN and GraphEC are single runs. "
    "*GraphEC is run through its full pipeline including label diffusion at lambda=1; "
    "our reproduction underperforms the published model and is a lower bound. "
    "All methods use one metric implementation: macro F1 averaged over "
    "y_true \u222a y_pred (scikit-learn default), and tie-corrected macro "
    "one-vs-rest AUROC.",
)

add_tbl(
    ["Model", "acc_L1", "acc_L2", "acc_L3", "f1_L1", "f1_L2", "f1_L3"],
    [
        ["CLEAN", ".411", ".202", ".108", ".350", ".085", ".038"],
        ["", "", "", "", "", "", ""],
        ["EF baseline", ".395±.013", ".194±.024", ".121±.014", ".346±.011", ".079±.003", ".041±.001"],
        ["EF + AR", ".453±.029", ".260±.019", ".140±.012", ".428±.015", ".116±.003", ".045±.005"],
        ["EF + AR + FA(sc)", ".481±.021", ".274±.015", ".135±.021", ".428±.034", ".109±.014", ".042±.006"],
        ["EF + G + FA", ".412±.019", ".229±.033", ".135±.029", ".375±.057", ".096±.021", ".044±.008"],
    ],
    "Table 2. MechSplit (6,309 test, 0% EC overlap). FA(sc)=scalar ForgeAS. "
    "EF rows are mean±std over 3 seeds (42, 43, 44); CLEAN is a single run.",
)

add_tbl(
    ["Comparison", "Factor", "\u0394L1", "\u0394L2", "\u0394L3"],
    [
        ["+ AR vs. base", "AR head", "+5.8", "+6.6", "+1.8"],
        ["+ AR+FA vs. +AR", "ForgeAS(sc)", "+2.8", "+1.3", "-0.5"],
        ["+ G+FA vs. +G", "ForgeAS(full)", "-2.5", "-0.3", "+1.0"],
        ["+ G vs. base", "Gated fusion", "+4.2", "+3.9", "+0.4"],
    ],
    "Table 3. Component ablation on MechSplit. \u0394 in percentage points, "
    "computed from 3-seed (42, 43, 44) mean accuracies.",
)

add_fig(
    "figures/improvement_waterfall.png",
    "Figure 3. Component contribution waterfall on MechSplit acc_L1.",
    10,
)

# The former "Table 4. Convergent evolution pairs" has been WITHDRAWN and is
# deliberately not emitted here. Its identity statistic compared unaligned
# sequences position by position (~5% chance match rate for any pair); under
# Smith-Waterman all five pairs are homologues at 41-70% identity. The pairs
# were also chosen by maximising ForgeAS similarity, so the reported >0.98 was
# guaranteed by construction. The replacement analysis is prose in
# results.tex (Section "Per-EC breakdown and what the ForgeAS embedding
# encodes") and picked up automatically by add_section_text above; the
# realigned-pairs table now lives in the supplementary only.
# Do not reinstate this table.

h1("5  Discussion")
add_section_text("sections/discussion.tex")

h1("6  Data and Code Availability")
add_para(
    "All code, checkpoints, MechSplit splits, and ForgeAS features: "
    "https://github.com/HySonLab/EnzymeML"
)

h1("Author Contributions")
add_para(
    "H.L.H.N. conceived the project, designed MechSplit, implemented "
    "EnzymeForge and ForgeAS, ran all experiments, wrote the manuscript. "
    "H.N.V. and S.H.T. supervised and revised."
)

h1("Funding")
add_para("[FUNDING INFORMATION TO BE ADDED]", bold=True, color=RGBColor(200, 0, 0))

# Save
out = "../paper_for_googledocs.docx"
doc.save(out)
wc = sum(len(pp.text.split()) for pp in doc.paragraphs if pp.text.strip())
sz = os.path.getsize(out) / 1024
print(f"Saved: {out} ({sz:.0f} KB, ~{wc} words)")
