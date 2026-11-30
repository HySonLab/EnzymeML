#!/usr/bin/env python3
"""Read-only probe 3 (Cheaha repo root). Writes nothing. Short output by design.

A. mechsplit.py: does it write mechsplit.pkl, with which split parameters, and
   how many clusters does its default clustering give on the 1,003 entries?
B. Standard-test structures: which proteins are in all_structures.pkl and
   which have an ESMFold PDB in data/generated/esmfold_pdbs (S6 claims:
   387 NEW-392 with AlphaFold models; all 149 Price are ESMFold).
"""
import inspect, json, pickle, re, subprocess, sys
from collections import Counter
from pathlib import Path

ROOT = Path.cwd(); sys.path.insert(0, str(ROOT))
PROC = ROOT / "data/enzymeforge/processed"
src = (ROOT / "enzymeforge/data/mechsplit.py").read_text()

print("== A1 output/split lines in mechsplit.py (max 40)")
pat = re.compile(r"mechsplit\.pkl|num_clusters|mcsa_train_entries|train_entries|test_frac|"
                 r"test_size|test_ratio|random_state|rng|seed|pickle\.dump|save_pickle|"
                 r"threshold|jaccard|def cluster_by_mechanism|def create|def build|def main", re.I)
hits = [(i, l.rstrip()) for i, l in enumerate(src.splitlines(), 1) if pat.search(l)]
for i, l in hits[:40]:
    print(f"  {i:5d}: {l[:140]}")
print(f"  ({len(hits)} matching lines in total)")
r = lambda *a: subprocess.run(list(a), capture_output=True, text=True).stdout.strip()
print("== A2 history/mtimes")
print("  git log --all:", r("git", "log", "--all", "--oneline", "--", "enzymeforge/data/mechsplit.py") or "(never committed)")
print("  mechsplit.py mtime:", r("stat", "-c", "%y", "enzymeforge/data/mechsplit.py"))
print("  mechsplit.pkl mtime:", r("stat", "-c", "%y", str(PROC / "mechsplit.pkl")))
print("== A3 default clustering on mcsa_entries.json (in memory)")
try:
    import enzymeforge.data.mechsplit as ms
    ents = json.load(open(ROOT / "data/processed/mechsplit/mcsa_entries.json"))
    print("  signature:", inspect.signature(ms.cluster_by_mechanism))
    cl = ms.cluster_by_mechanism([(e, ms.extract_mechanism_signature(e, e["residues"])) for e in ents])
    groups = list(cl.values()) if isinstance(cl, dict) else list(cl)
    sizes = Counter(len(g) for g in groups)
    print(f"  entries: {len(ents)}  clusters: {len(groups)}  singletons: {sizes.get(1, 0)}  "
          f"largest: {max(sizes)}  multi-entry clusters: {sum(v for k, v in sizes.items() if k > 1)}")
except Exception as exc:
    print("  failed:", type(exc).__name__, exc)

print("== B structure provenance, standard test set")
std = [l.strip() for l in (ROOT / "enzymeforge_v2/ablation/ids/standard.txt").read_text().splitlines() if l.strip()]
recs = pickle.loads((PROC / "clean_records.pkl").read_bytes())
split_of = {x["entry"]: x.get("split") for x in recs}
structs = pickle.load(open(PROC / "all_structures.pkl", "rb"))
esm_dir = ROOT / "data/generated/esmfold_pdbs"
esm = {p.stem for p in esm_dir.glob("*.pdb")} if esm_dir.exists() else set()
print(f"  esmfold_pdbs dir exists: {esm_dir.exists()}  files: {len(esm)}")
for sub in ("new392", "price149"):
    s = [u for u in std if split_of.get(u) == sub]
    c = Counter()
    for u in s:
        af = (PROC / "pdb_cache" / f"{u}.pdb").exists() and "ALPHAFOLD" in \
            (PROC / "pdb_cache" / f"{u}.pdb").read_text(errors="ignore")[:2000].upper()
        c[(("AF pdb" if af else "no AF pdb") + " | " + ("in all_structures" if u in structs else "NOT in all_structures")
           + " | " + ("esmfold pdb" if u in esm else "no esmfold pdb"))] += 1
    print(f"  {sub} (n={len(s)}):")
    for k, v in c.most_common():
        print(f"     {v:4d}  {k}")
    if sub == "price149":
        u = next((u for u in s if u in structs), None)
        if u is not None:
            t = structs[u][0] if isinstance(structs[u], (tuple, list)) else structs[u]
            print(f"     example {u}: coords shape {tuple(getattr(t, 'shape', ()))}, "
                  f"all-zero={bool((abs(t) < 1e-9).all()) if hasattr(t, 'shape') else 'n/a'}")
print("done")
