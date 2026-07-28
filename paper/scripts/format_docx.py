#!/usr/bin/env python3
"""Post-process a pandoc-generated DOCX to match the reference formatting.

Pandoc converts the paper's math to real Word equations but leaves the body
left-aligned in Calibri. This script:
  1. sets the body font to Cambria 11pt with 1.5 line spacing,
  2. justifies body paragraphs (reference style),
  3. strips residual raw LaTeX from invisible accessibility metadata
     (image ``descr`` alt-text and table ``tblCaption`` descriptions).

Usage:  python format_docx.py EnzymeForge_latest.docx
Requires python-docx (installed in the anaconda env used for the DOCX build).
"""
import re
import sys
import zipfile
import os
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

BODY_STYLES = {"First Paragraph", "Body Text", "Bibliography", "Normal"}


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


def format_docx(path):
    doc = Document(path)
    for st in doc.styles:
        if st.type is not None and st.name != "Default Paragraph Font":
            set_font(st)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.5
    for p in doc.paragraphs:
        if p.style.name in BODY_STYLES:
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
    data["word/document.xml"] = xml.encode("utf8")
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for n, b in data.items():
            zo.writestr(n, b)
    os.replace(tmp, path)


if __name__ == "__main__":
    format_docx(sys.argv[1] if len(sys.argv) > 1 else "EnzymeForge_latest.docx")
    print("formatted", sys.argv[1] if len(sys.argv) > 1 else "EnzymeForge_latest.docx")
