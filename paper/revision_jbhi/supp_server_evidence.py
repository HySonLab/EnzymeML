#!/usr/bin/env python3
"""Read-only evidence for the slim supplement (run from the Cheaha repo root).

Prints: MechSplit pickle structure and the M-CSA entry missing from the
partition (S1: 1,003 vs 1,002); AlphaFill descriptor coverage per partition
(S2); cofactor/structure provenance of the NEW-392 and Price-149 subsets (S6).
Writes nothing.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

ROOT = Path.cwd()
PROC = ROOT / "data/enzymeforge/processed"
IDS = ROOT / "enzymeforge_v2/ablation/ids"
ids = lambda f: [l.strip() for l in (IDS / f).read_text().splitlines() if l.strip()]

print("== S1 mechsplit.pkl structure")
sp = pickle.load(open(PROC / "mechsplit.pkl", "rb"))
for k, v in sp.items():
    desc = type(v).__name__ + (f" len={len(v)}" if hasattr(v, "__len__") else f" = {v}")
    print(f"  {k}: {desc}")
    if isinstance(v, dict) and k != "stats":
        for kk in list(v)[:3]:
            print(f"      e.g. {kk!r}: {str(v[kk])[:120]}")
print("  stats:", json.dumps(sp.get("stats", {}), default=str)[:600])

mcsa = json.load(open(ROOT / "data/processed/mechsplit/mcsa_entries.json"))
all_ids = {int(e["id"]) for e in mcsa}
assigned = set()
for k, v in sp.items():
    if k in ("train_entries", "test_entries", "stats"):
        continue
    vals = v.values() if isinstance(v, dict) else (v if isinstance(v, (list, set, tuple)) else [])
    for x in (list(v.keys()) if isinstance(v, dict) else []) + list(vals):
        for y in (x if isinstance(x, (list, set, tuple)) else [x]):
            try:
                if int(y) in all_ids:
                    assigned.add(int(y))
            except (TypeError, ValueError):
                pass
print(f"  M-CSA ids in json: {len(all_ids)}; ids found in pickle fields: {len(assigned)}")
for m in sorted(all_ids - assigned)[:10]:
    e = next(e for e in mcsa if int(e["id"]) == m)
    print(f"  NOT ASSIGNED: id={m} ec={e['ec_number']} name={e['enzyme_name']!r} "
          f"uniprot={e.get('uniprot_id')} pdb={e.get('pdb_id')}")

print("== S2 AlphaFill descriptor coverage (non-zero per-residue block)")
cof = pickle.load(open(PROC / "all_cofactors.pkl", "rb"))
nz = lambda a: bool(np.asarray(a, dtype=float).any())
def cov(name, keys):
    keys = list(keys); hit = [k for k in keys if k in cof]
    n = sum(nz(cof[k]) for k in hit)
    print(f"  {name}: {n}/{len(keys)} = {100*n/len(keys):.1f}%  (missing from pkl: {len(keys)-len(hit)})")
cov("all keys in all_cofactors.pkl", cof.keys())
cov("ids/all.txt", ids("all.txt"))
cov("MechSplit train (mechsplit.pkl, 28,335)", sp["train_entries"])
cov("MechSplit train filtered (train_mechsplit.txt)", ids("train_mechsplit.txt"))
cov("MechSplit test", sp["test_entries"])
cov("standard train (train_standard.txt)", ids("train_standard.txt"))
std = ids("standard.txt"); cov("standard test (541)", std)

print("== S6 subset provenance")
recs = pickle.loads((PROC / "clean_records.pkl").read_bytes())
split_of = {r["entry"]: r.get("split") for r in recs}
print("  record keys:", sorted(recs[0].keys()))
for sub in ("new392", "price149"):
    s = [u for u in std if split_of.get(u) == sub]
    n_nz = sum(1 for u in s if u in cof and nz(cof[u]))
    print(f"  {sub}: n={len(s)} nonzero_cofactor={n_nz}")
    for key in ("structure_source", "source", "struct_source", "pdb_source"):
        if key in recs[0]:
            from collections import Counter
            src = {r["entry"]: r.get(key) for r in recs}
            print(f"    {key}: {Counter(src.get(u) for u in s)}")
    for d in ("structures", "pdb_cache"):
        p = PROC / d
        if p.exists():
            ex = [f.name for u in s[:3] for f in p.glob(f"*{u}*")][:6]
            print(f"    {d} sample names: {ex}")
print("done")
