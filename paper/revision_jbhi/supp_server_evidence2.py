#!/usr/bin/env python3
"""Read-only follow-up probe (run from the Cheaha repo root). Writes nothing.

A. Is enzymeforge/data/mechsplit.py (untracked) the builder of mechsplit.pkl?
   Prints where it writes pickles, the keys it stores, its split parameters,
   and re-runs ONLY its in-memory clustering on mcsa_entries.json to count
   clusters (1,002 vs 1,003 entries).
B. Structure provenance of the standard test set (S6: 387 AlphaFold models).
"""
import inspect, json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path.cwd(); sys.path.insert(0, str(ROOT))
PROC = ROOT / "data/enzymeforge/processed"
src = (ROOT / "enzymeforge/data/mechsplit.py").read_text()

print("== A1 mechsplit.py: lines mentioning outputs and split keys")
pat = re.compile(r"mechsplit\.pkl|num_clusters|mcsa_train_entries|train_entries|"
                 r"test_frac|test_size|test_ratio|random_state|seed|0\.2\b|0\.8\b|"
                 r"pickle\.dump|save_pickle|threshold|jaccard|similar", re.I)
for i, ln in enumerate(src.splitlines(), 1):
    if pat.search(ln):
        print(f"  {i:5d}: {ln.rstrip()[:150]}")
print("== A2 top-level functions")
for m in re.finditer(r"^def (\w+)\((.*?)\):", src, re.M | re.S):
    print(f"  def {m.group(1)}({' '.join(m.group(2).split())[:120]})")
print("== A3 git history of the file name (any branch)")
import subprocess
print(subprocess.run(["git", "log", "--all", "--oneline", "--", "enzymeforge/data/mechsplit.py"],
                     capture_output=True, text=True).stdout[:800] or "  (never committed)")
print("  mtime:", subprocess.run(["stat", "-c", "%y", "enzymeforge/data/mechsplit.py"],
                                 capture_output=True, text=True).stdout.strip(),
      "| mechsplit.pkl mtime:", subprocess.run(["stat", "-c", "%y", str(PROC / "mechsplit.pkl")],
                                               capture_output=True, text=True).stdout.strip())

print("== A4 in-memory clustering of the 1,003 M-CSA entries (no files written)")
try:
    import enzymeforge.data.mechsplit as ms
    ents = json.load(open(ROOT / "data/processed/mechsplit/mcsa_entries.json"))
    with_sigs = [(e, ms.extract_mechanism_signature(e, e["residues"])) for e in ents]
    print("  cluster_by_mechanism signature:", inspect.signature(ms.cluster_by_mechanism))
    cl = ms.cluster_by_mechanism(with_sigs)
    groups = list(cl.values()) if isinstance(cl, dict) else list(cl)
    def ids_of(g):
        out = []
        for x in (g if isinstance(g, (list, tuple, set)) else [g]):
            e = x[0] if isinstance(x, tuple) else x
            out.append(e["id"] if isinstance(e, dict) else e)
        return out
    sizes = Counter(len(ids_of(g)) for g in groups)
    print(f"  clusters: {len(groups)}  size histogram: {dict(sorted(sizes.items()))}")
    for g in groups:
        ids = ids_of(g)
        if len(ids) > 1:
            names = [next(e for e in ents if e["id"] == i)["enzyme_name"] if isinstance(i, int) else i
                     for i in ids][:4]
            print(f"  multi-entry cluster: ids={ids[:8]} names={names}")
except Exception as exc:
    print("  clustering not reproducible here:", type(exc).__name__, exc)

print("== B standard-test structure provenance")
std = [l.strip() for l in (ROOT / "enzymeforge_v2/ablation/ids/standard.txt").read_text().splitlines() if l.strip()]
import pickle
recs = pickle.loads((PROC / "clean_records.pkl").read_bytes())
split_of = {r["entry"]: r.get("split") for r in recs}
for sub in ("new392", "price149"):
    s = [u for u in std if split_of.get(u) == sub]
    tag = Counter()
    for u in s:
        f = PROC / "pdb_cache" / f"{u}.pdb"
        if not f.exists():
            hits = list(PROC.rglob(f"{u}*"))[:3]
            tag["no pdb_cache file; elsewhere: " + ",".join(str(h.relative_to(PROC).parent) for h in hits) if hits else "no file anywhere under processed/"] += 1
            continue
        head = f.read_text(errors="ignore")[:2000].upper()
        tag["ALPHAFOLD header" if "ALPHAFOLD" in head else "ESMFOLD header" if "ESMFOLD" in head
            else "other header: " + head.splitlines()[0][:40]] += 1
    print(f"  {sub} (n={len(s)}):")
    for k, v in tag.most_common(8):
        print(f"     {v:4d}  {k}")
print("done")
