#!/usr/bin/env python3
"""Post-process a pandoc-generated DOCX to match the reference formatting.

Pandoc converts the paper's math to real Word equations but leaves the body
left-aligned in Calibri. This script matches the reference template
([WIP] EnzymeForge.docx) style:
  1. sets the body font to Cambria 11pt with 1.5 line spacing,
  2. justifies body paragraphs (reference style),
  3. styles headings like the reference (H1: Cambria 15pt bold #2A5D8C;
     H2: Cambria 13pt bold #1F1F1F) and numbers sections (1, 2, 2.1, ...),
  4. strips residual raw LaTeX from invisible accessibility metadata
     (image ``descr`` alt-text and table ``tblCaption`` descriptions).

Usage:  python format_docx.py EnzymeForge_latest.docx
Requires python-docx (installed in the anaconda env used for the DOCX build).
"""
import re
import sys
import zipfile
import os
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

BODY_STYLES = {"First Paragraph", "Body Text", "Bibliography", "Normal"}
# Pandoc leaves LaTeX \ref cross-references unresolved (esp. refs into the
# separate supplementary doc via xr). Resolve them to readable text.
REF_FIXES = {
    "[tab:supp_sweep_standard]": "S4",
    "[tab:supp_sweep_mechsplit]": "S5",
    "[sec:supp_lessons]": "(lessons learned)",
    "[eq:gated]": "(gated fusion)",
    "[eq:pool]": "(attention pooling)",
    "[eq:forgeas_proj]": "(split projection)",
}
# Heading-1 sections that carry a number in the reference (back matter does not).
NUMBERED_H1 = {"Introduction", "Related Work", "Methods", "Results",
               "Discussion", "Data and Code Availability"}


def _latex_to_unicode(s):
    s = re.sub(r"\\(mathbf|mathbb|mathrm|boldsymbol|text|hat|tilde|mathcal)\{([^}]*)\}", r"\2", s)
    for a, b in (("\\to", "→"), ("\\alpha", "α"), ("\\sigma", "σ"),
                 ("\\pi", "π"), ("\\in", "∈"), ("\\sum", "Σ"),
                 ("\\prod", "∏"), ("\\times", "×"), ("\\mid", "|"),
                 ("\\pm", "±"), ("\\Delta", "Δ"), ("\\smallsetminus", "∖"),
                 ("\\setminus", "∖"), ("{\\sim}", "~"), ("\\sim", "~"),
                 ("\\,", " "), ("{=}", "="), ("\\", ""), ("{", ""), ("}", "")):
        s = s.replace(a, b)
    return s


def set_font(style, name="Cambria"):
    try:
        style.font.name = name
        rpr = style.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = rpr.makeelement(qn("w:rFonts"), {})
            rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            rf.set(qn(a), name)
    except Exception:
        pass


def style_heading(style, size, color, name="Cambria"):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor.from_string(color)
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), name)


def number_sections(doc):
    """Prefix headings with reference-style numbers (1, 2, 2.1, ...)."""
    h1 = h2 = 0
    for p in doc.paragraphs:
        name, text = p.style.name, p.text.strip()
        if name == "Heading 1" and text in NUMBERED_H1 and p.runs:
            h1 += 1
            h2 = 0
            p.runs[0].text = f"{h1}  " + p.runs[0].text
        elif name == "Heading 2" and h1 > 0 and p.runs:
            h2 += 1
            p.runs[0].text = f"{h1}.{h2}  " + p.runs[0].text


def _set_runs(paragraph, parts):
    """Replace a paragraph's runs with (text, superscript) tuples."""
    for r in list(paragraph.runs):
        r._element.getparent().remove(r._element)
    for text, sup in parts:
        run = paragraph.add_run(text)
        run.font.superscript = sup


def reconstruct_author_block(doc):
    """Rebuild the 3 author lines into the reference layout: one author line
    with superscript affiliations, an affiliation line, and a contact line."""
    authors = [p for p in doc.paragraphs if p.style.name == "Author"]
    if len(authors) < 3:
        return
    _set_runs(authors[0], [
        ("Han Le Hoang Ngoc", False), ("1", True), (", Hieu Nguyen Van", False),
        ("1", True), (", and Son Hy Truong", False), ("1,*", True)])
    _set_runs(authors[1], [("1", True), ("HySonLab", False)])
    _set_runs(authors[2], [("*", True), ("Corresponding author: sonht@hcmiu.edu.vn", False)])


def format_docx(path):
    doc = Document(path)
    for st in doc.styles:
        if st.type is not None and st.name != "Default Paragraph Font":
            set_font(st)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.5
    # reference heading styling (blue H1, near-black H2) + section numbering
    by_name = {s.name: s for s in doc.styles}
    if "Heading 1" in by_name:
        style_heading(by_name["Heading 1"], 15, "2A5D8C")
    if "Heading 2" in by_name:
        style_heading(by_name["Heading 2"], 13, "1F1F1F")
    number_sections(doc)
    reconstruct_author_block(doc)
    math_para = "{http://schemas.openxmlformats.org/officeDocument/2006/math}oMathPara"
    for p in doc.paragraphs:
        if p._p.findall(f".//{math_para}"):
            # display equation: center it (Google Docs aligns math by paragraph)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif p.style.name in BODY_STYLES:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    doc.save(path)

    # clean raw LaTeX from invisible metadata attributes
    z = zipfile.ZipFile(path)
    data = {n: z.read(n) for n in z.namelist()}
    z.close()
    xml = data["word/document.xml"].decode("utf8")
    xml = re.sub(r'descr="([^"]*\\[^"]*)"',
                 lambda m: 'descr="' + _latex_to_unicode(m.group(1)) + '"', xml)
    xml = re.sub(r'(<w:tblCaption w:val=)"([^"]*\\[^"]*)"',
                 lambda m: m.group(1) + '"' + _latex_to_unicode(m.group(2)) + '"', xml)
    for marker, repl in REF_FIXES.items():
        xml = xml.replace(marker, repl)
    data["word/document.xml"] = xml.encode("utf8")
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for n, b in data.items():
            zo.writestr(n, b)
    os.replace(tmp, path)


if __name__ == "__main__":
    format_docx(sys.argv[1] if len(sys.argv) > 1 else "EnzymeForge_latest.docx")
    print("formatted", sys.argv[1] if len(sys.argv) > 1 else "EnzymeForge_latest.docx")
