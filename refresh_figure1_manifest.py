#!/usr/bin/env python3
"""Install a re-exported Figure 1 and bring FIGURE1_MANIFEST.json current.

Run from the repo root AFTER exporting from draw.io (PDF with Crop ticked, and
PNG with "Include a copy of my diagram"):

    python3 refresh_figure1_manifest.py --pdf ~/Downloads/<pdf> --png ~/Downloads/<png>

It refuses (changes nothing) unless the PDF's text layer contains the panel-(b.1)
note ("run ONCE") and the PNG has a PNG signature. Pass --skip-note-check only
if you have looked at the PDF yourself. It copies both files into place, sets
every blob with git's blob hash, sets exports_generated_from_source_blob to the
source blob, and sets exports_current to true, in one write.
"""
import argparse, hashlib, re, shutil, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pdf", required=True)
ap.add_argument("--png", required=True)
ap.add_argument("--skip-note-check", action="store_true")
a = ap.parse_args()
pdf, png = Path(a.pdf).expanduser(), Path(a.png).expanduser()
M = Path("paper/figures/FIGURE1_MANIFEST.json")
SRC = Path("paper/figures/architecture_panels_latest.drawio")
DST_PDF = Path("paper/figures/architecture_panels_latest.pdf")
DST_PNG = Path("paper/enzymeforge-architecture_panels_latest.png")
for p in (pdf, png, M, SRC):
    if not p.is_file():
        sys.exit(f"missing: {p}")

def blob(p):
    d = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()

if png.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
    sys.exit("the PNG argument is not a PNG file")
if pdf.read_bytes()[:5] != b"%PDF-":
    sys.exit("the PDF argument is not a PDF file")

if not a.skip_note_check:
    text = None
    try:
        import pypdfium2 as pdfium
        text = pdfium.PdfDocument(str(pdf))[0].get_textpage().get_text_range()
    except Exception:
        r = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True)
        text = r.stdout if r.returncode == 0 else None
    if text is None:
        sys.exit("cannot read the PDF text (no pypdfium2 or pdftotext); look at the "
                 "PDF yourself and re-run with --skip-note-check")
    flat = re.sub(r"\s+", " ", text)
    if "run ONCE" not in flat or "probapility" in flat:
        sys.exit("REFUSED: the PDF text lacks the panel-(b.1) note ('run ONCE') or "
                 "still contains 'probapility'. Nothing was changed.")

m = M.read_text()
sb, pb, nb = blob(SRC), blob(pdf), blob(png)
def sub1(pat, repl, s):
    out, n = re.subn(pat, repl, s, count=1, flags=re.S)
    assert n == 1, pat
    return out
m = sub1(r'("path": "paper/figures/architecture_panels_latest\.pdf",\s*"blob": ")[0-9a-f]{40}', r"\g<1>" + pb, m)
m = sub1(r'("path": "paper/enzymeforge-architecture_panels_latest\.png",\s*"blob": ")[0-9a-f]{40}', r"\g<1>" + nb, m)
m = sub1(r'("source": \{\s*"path": "[^"]+",\s*"blob": ")[0-9a-f]{40}', r"\g<1>" + sb, m)
m = sub1(r'("exports_generated_from_source_blob": ")[0-9a-f]{40}', r"\g<1>" + sb, m)
m = sub1(r'("exports_current": )(true|false)', r"\g<1>true", m)
m = sub1(r'"stale_reason": "[^"\n]*"',
         '"stale_reason": "Exports refreshed from the current source; both files show the panel-(b.1) note and the corrected label"', m)
import json; json.loads(m)
shutil.copyfile(pdf, DST_PDF); shutil.copyfile(png, DST_PNG)
M.write_text(m)
print("installed; source", sb[:12], "pdf", pb[:12], "png", nb[:12], "exports_current true")
