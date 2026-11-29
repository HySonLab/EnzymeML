"""Fail if paper_for_googledocs.docx disagrees with the LaTeX build it was made from.

Run from paper/ after compiling supplementary.tex and main.tex (it reads main.bbl,
main.aux and supplementary.aux). Exit status 1 lists every disagreement.

    python3 scripts/check_docx_parity.py [path/to/docx]
"""
import re
import sys
from pathlib import Path

from docx import Document

DOCX = Path(sys.argv[1] if len(sys.argv) > 1 else "../paper_for_googledocs.docx")
failures = []

bbl = Path("main.bbl").read_text()
bib_keys = re.findall(r"\\bibitem\[(?:[^\[\]]|\[[^\]]*\])*\]\{([^}]+)\}", bbl)
bib_bodies = re.split(r"\\bibitem\[", bbl)[1:]
number = {k: i for i, k in enumerate(bib_keys, 1)}

paras = [p.text for p in Document(DOCX).paragraphs]
if "References" not in paras:
    failures.append("no 'References' heading")
    body, refs = paras, []
else:
    cut = len(paras) - 1 - paras[::-1].index("References")
    body, refs = paras[:cut], [p for p in paras[cut + 1:] if p.strip()]
text = "\n".join(body)

for pattern, what in [
    (r"\[[A-Za-z][A-Za-z-]*\d{4}[a-z]*(?:,[^\]]*)?\]", "raw cite key"),
    (r"\b(?:sec|tab|fig|eq):[A-Za-z_]+", "raw \\ref label"),
    (r"\?\?", "unresolved ??"),
    (r"\\[A-Za-z]+|\\[ ;:!,]", "leftover LaTeX macro"),
]:
    for hit in sorted(set(re.findall(pattern, text))):
        failures.append(f"{what}: {hit!r}")

if len(refs) != len(bib_keys):
    failures.append(f"reference list has {len(refs)} entries, main.bbl has {len(bib_keys)}")
for i, (key, item, ref) in enumerate(zip(bib_keys, bib_bodies, refs), 1):
    if not ref.startswith(f"[{i}] "):
        failures.append(f"reference {i} ({key}) is not numbered [{i}]: {ref[:40]!r}")
    doi = re.search(r"\\doi\{([^}]+)\}", item)
    url = re.search(r"\\url\{([^}]+)\}", item)
    ident = doi.group(1) if doi else url.group(1) if url else None
    if ident and ident not in ref:
        failures.append(f"reference {i} ({key}) lacks its identifier {ident}")

sources = Path("main.tex").read_text()
for name in re.findall(r"\\input\{(sections/[^}]+)\}", sources):
    sources += Path(f"{name}.tex").read_text()
sources = re.sub(r"(?<!\\)%.*", "", sources)
prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", "", sources, flags=re.S)
expected = {number[k.strip()] for g in re.findall(r"\\cite\{([^}]+)\}", prose) for k in g.split(",")}
cited = set()
for group in re.findall(r"\[([1-9]\d*(?:\s*[,\u2013]\s*\d+)*)\]", text):
    for part in group.split(","):
        a, _, b = part.strip().partition("\u2013")
        cited.update(range(int(a), int(b or a) + 1))
if cited != expected:
    failures.append(f"citation numbers differ from sources: extra {sorted(cited - expected)}, missing {sorted(expected - cited)}")

labels = {}
for aux in ("main.aux", "supplementary.aux"):
    labels.update(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", Path(aux).read_text()))
for label in sorted(set(re.findall(r"\\ref\{([^}]+)\}", prose))):
    if label not in labels:
        failures.append(f"\\ref{{{label}}} has no .aux entry")

back = sources.split("\\input{sections/discussion}")[1].split("\\bibliographystyle")[0]
for star, title, sec in re.findall(r"\\section(\*?)\{([^}]+)\}(.*?)(?=\\section|\Z)", back, re.S):
    heads = [i for i, p in enumerate(paras) if p.strip().endswith(title)]
    if not heads:
        failures.append(f"back-matter heading missing: {title!r}")
        continue
    words = re.sub(r"\\[A-Za-z]+|[{}~\\]", " ", sec).split()[:8]
    if " ".join(words) not in " ".join(paras[heads[0] + 1].split()):
        failures.append(f"back-matter text under {title!r} does not match main.tex: {' '.join(words)!r}")

for f in failures:
    print("FAIL", f)
print(f"{DOCX}: {len(failures)} failure(s); {len(refs)} references, {len(cited)} cited numbers")
sys.exit(1 if failures else 0)
