#!/usr/bin/env python3
"""AlphaFill template-EC leakage audit (J-BHI review point M6).

STATUS: UNTESTED. Written on the laptop checkout, where none of the required
data exist (no AlphaFill outputs, no clean_records.pkl, no SIFTS file). It is
meant to be run on the Cheaha cluster. Nothing here has been executed.

Question
--------
The 21-d AlphaFill cofactor descriptor is built from ligands transplanted out
of experimental PDB structures. If a transplant source is itself an enzyme with
the same EC number as the test protein, the descriptor can carry label
information (template leakage). This script measures how often a test
protein's transplant-source PDB entries share its EC, at each EC level.

What the repo does and does not contain (checked on the laptop checkout)
-----------------------------------------------------------------------
* data/enzymeforge/processed/all_cofactors.pkl stores only {uid: Tensor[L,21]}.
  The transplant source PDB ids are NOT stored in it, and no repo script
  downloads or parses AlphaFill output (README says only "downloaded by data
  pipeline"). The raw AlphaFill files must therefore exist elsewhere on the
  server. This script does not assume where: pass --alphafill-dir. If it finds
  nothing parseable it prints what it saw and stops (exit 2 or 3).
* Expected AlphaFill per-entry JSON layout (from memory of the public
  alphafill.eu API; NOT confirmed from this repo): a top-level object with a
  "hits" list; each hit has "pdb_id" and, usually, a "transplants" list. The
  script verifies this on the first files and stops if it differs.
* PDB -> EC uses the SIFTS flat file pdb_chain_enzyme.tsv(.gz) (columns
  PDB, CHAIN, ACCESSION, EC_NUMBER; '#' comment lines first). The column names
  are checked at run time. AlphaFill hits carry mmCIF asym ids, not author
  chain ids, so the mapping is done at PDB-entry level (union of ECs over all
  chains of the entry).

Definitions
-----------
Test EC: first EC of the 'ec' field of clean_records.pkl (the 'primary EC',
same convention as enzymeforge_v2/data_loader.py); all ECs are also kept.
Level-L match: the first L fields of two EC strings are equal and both strings
are specified to level L (a '-' or 'n' wildcard never matches).
A 'source' is a distinct PDB entry among the AlphaFill hits of the protein
(by default only hits with a non-empty 'transplants' list, --hits-scope).
Per-protein flags: any_L = at least one EC-annotated source matches at level L.
Reported denominators: proteins with >=1 EC-annotated source. Proteins without
an AlphaFill file, without sources, or with only non-enzyme sources are counted
separately and are never silently dropped.
A seeded shuffled-source null (each protein is paired with another protein's
source set) is reported alongside, as the chance level for any_L.

Usage
-----
python scripts/jbhi_leakage_alphafill.py --alphafill-dir DIR --pdb2ec FILE \
    --split mechsplit --out-prefix reports/jbhi_revision/alphafill_leakage_mechsplit
Add --probe-only to just list what files/keys were found.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import pickle
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IDS = {"standard": "enzymeforge_v2/ablation/ids/standard.txt",
       "mechsplit": "enzymeforge_v2/ablation/ids/mechsplit.txt"}
DEFAULT_RECORDS = "data/enzymeforge/processed/clean_records.pkl"
WILD = {"-", "n", ""}


def stop(code: int, msg: str) -> None:
    print(msg, file=sys.stderr)
    sys.exit(code)


def opener(p: Path):
    return gzip.open(p, "rt") if str(p).endswith(".gz") else open(p, "r")


def norm_ec(s: str) -> tuple:
    parts = [x.strip() for x in s.strip().split(".")]
    parts += ["-"] * (4 - len(parts))
    return tuple(parts[:4])


def match_level(a: tuple, b: tuple, level: int) -> bool:
    for i in range(level):
        if a[i] in WILD or b[i] in WILD or a[i] != b[i]:
            return False
    return True


def discover(adir: Path):
    suffixes = Counter()
    files = []
    for dp, _, fn in os.walk(adir):
        for f in fn:
            p = Path(dp) / f
            suf = "".join(p.suffixes[-2:]) if p.suffix == ".gz" else p.suffix
            suffixes[suf] += 1
            files.append(p)
    return files, suffixes


def load_json(p: Path):
    with opener(p) as fh:
        return json.load(fh)


def sources_from_json(obj, scope: str):
    """Return (set of lower-case PDB ids, diagnostic string)."""
    hits = obj.get("hits") if isinstance(obj, dict) else None
    if isinstance(obj, dict) and "hits" in obj and hits is None:
        # AlphaFill writes "hits": null when no template was found (116 of the
        # 1,997 cached files on Cheaha). That is a valid file with zero sources.
        return set(), ""
    if not isinstance(hits, list):
        return None, f"no 'hits' list; top-level keys={list(obj)[:12] if isinstance(obj, dict) else type(obj)}"
    out = set()
    for h in hits:
        if not isinstance(h, dict) or "pdb_id" not in h:
            return None, f"hit without 'pdb_id'; hit keys={list(h)[:12] if isinstance(h, dict) else type(h)}"
        if scope == "transplanted" and "transplants" in h and not h["transplants"]:
            continue
        out.add(str(h["pdb_id"]).lower())
    return out, ""


def read_sifts(p: Path) -> dict:
    with opener(p) as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    rd = csv.reader(lines, delimiter="\t")
    header = next(rd)
    print("SIFTS header:", header)
    need = {"PDB", "EC_NUMBER"}
    if not need <= set(header):
        stop(4, f"SIFTS file lacks columns {need}; found {header}. Stopping.")
    ip, ie = header.index("PDB"), header.index("EC_NUMBER")
    m = defaultdict(set)
    for row in rd:
        if len(row) <= max(ip, ie):
            continue
        ec = row[ie].strip()
        if ec in {"", "?"}:
            continue
        m[row[ip].strip().lower()].add(norm_ec(ec))
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alphafill-dir", required=True)
    ap.add_argument("--pdb2ec", required=True, help="SIFTS pdb_chain_enzyme.tsv[.gz]")
    ap.add_argument("--split", choices=list(IDS), default="mechsplit")
    ap.add_argument("--records", default=DEFAULT_RECORDS)
    ap.add_argument("--hits-scope", choices=["transplanted", "all"], default="transplanted")
    ap.add_argument("--out-prefix", default="reports/jbhi_revision/alphafill_leakage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-only", action="store_true")
    a = ap.parse_args()

    ids = [ln.strip() for ln in open(ROOT / IDS[a.split]) if ln.strip()]
    idset = set(ids)
    print(f"split={a.split} test ids={len(ids)}")

    adir = Path(a.alphafill_dir)
    if not adir.is_dir():
        stop(2, f"--alphafill-dir {adir} is not a directory")
    files, suf = discover(adir)
    print("files under alphafill-dir:", len(files), "suffix counts:", dict(suf.most_common(8)))
    if not files:
        stop(2, "No files found; AlphaFill outputs are not at this path. Stopping.")

    # map test id -> file by token match on file name (UniProt ids contain no '-', '_' or '.')
    by_id: dict[str, Path] = {}
    for p in files:
        for tok in re.split(r"[-_.]", p.name):
            if tok in idset and tok not in by_id and ".json" in p.name:
                by_id[tok] = p
    print(f"test ids with a .json file by name match: {len(by_id)} / {len(ids)}")
    print("example file names:", [p.name for p in files[:5]])
    if not by_id:
        stop(2, "No .json AlphaFill file matched any test id by file name. If the files are "
                "mmCIF only, this script cannot recover the source PDB ids; stopping.")

    # verify schema on first files
    sample = list(by_id.items())[:3]
    for uid, p in sample:
        obj = load_json(p)
        src, diag = sources_from_json(obj, a.hits_scope)
        print(f"schema probe {p.name}: " + (f"{len(src)} sources" if src is not None else diag))
        if src is None:
            stop(3, "AlphaFill JSON does not have the assumed schema. Stopping; send this output to the author.")
    if a.probe_only:
        print("probe-only: done")
        return 0

    pdb2ec = read_sifts(Path(a.pdb2ec))
    print("PDB entries with EC in SIFTS:", len(pdb2ec))

    recs = pickle.load(open(ROOT / a.records, "rb"))
    ec_of = {r["entry"]: r["ec"] for r in recs if "entry" in r and "ec" in r}
    missing_ec = [u for u in ids if u not in ec_of]
    if missing_ec:
        print(f"WARNING: {len(missing_ec)} test ids absent from records (excluded)")

    per = {}
    for uid in ids:
        if uid not in ec_of:
            continue
        allec = [norm_ec(x) for x in ec_of[uid].split(";") if x.strip()]
        primary = allec[0]
        row = dict(uid=uid, primary_ec=".".join(primary), has_file=int(uid in by_id))
        srcs = None
        if uid in by_id:
            srcs, diag = sources_from_json(load_json(by_id[uid]), a.hits_scope)
            if srcs is None:
                stop(3, f"schema changed at {by_id[uid]}: {diag}")
        per[uid] = (primary, allec, srcs, row)

    def flags(primary, allec, srcs):
        known = [pdb2ec[s] for s in srcs if s in pdb2ec]
        out = dict(n_sources=len(srcs), n_sources_ec=len(known))
        for L in (1, 2, 3, 4):
            out[f"frac_primary_L{L}"] = (sum(any(match_level(e, primary, L) for e in ecs) for ecs in known) / len(known)) if known else ""
            out[f"any_primary_L{L}"] = int(any(match_level(e, primary, L) for ecs in known for e in ecs)) if known else ""
            out[f"any_anyEC_L{L}"] = int(any(match_level(e, t, L) for ecs in known for e in ecs for t in allec)) if known else ""
        return out, known

    rows, pool = [], [u for u in per if per[u][2]]
    rng = random.Random(a.seed)
    for uid, (primary, allec, srcs, row) in per.items():
        if srcs is not None:
            f, _ = flags(primary, allec, srcs)
            row.update(f)
            if pool:
                other = rng.choice([u for u in rng.sample(pool, min(5, len(pool))) if u != uid] or pool)
                fn, _ = flags(primary, allec, per[other][2])
                for L in (1, 2, 3, 4):
                    row[f"null_any_primary_L{L}"] = fn[f"any_primary_L{L}"]
        rows.append(row)

    cols = ["uid", "primary_ec", "has_file", "n_sources", "n_sources_ec"] + \
           [f"{k}_L{L}" for k in ("frac_primary", "any_primary", "any_anyEC", "null_any_primary") for L in (1, 2, 3, 4)]
    out_csv = ROOT / (a.out_prefix + "_per_protein.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n_all = len(rows)
    n_file = sum(r["has_file"] for r in rows)
    n_src = sum(1 for r in rows if r.get("n_sources", 0) > 0)
    ev = [r for r in rows if r.get("n_sources_ec", 0) > 0]
    n_ev = len(ev)
    def rate(key, L, rr):
        vals = [r[f"{key}_L{L}"] for r in rr if r.get(f"{key}_L{L}", "") != ""]
        return (sum(vals) / len(vals)) if vals else float("nan")
    parts = []
    for L in (1, 2, 3, 4):
        parts.append(f"L{L}: any={100*rate('any_primary',L,ev):.1f}% null={100*rate('null_any_primary',L,ev):.1f}%")
    summary = (f"[{a.split}, hits-scope={a.hits_scope}] test proteins {n_all}; with AlphaFill file {n_file}; "
               f"with >=1 source {n_src}; with >=1 EC-annotated source {n_ev} (denominator). "
               f"Share with an EC-matching source at primary EC, " + "; ".join(parts) + ".")
    pair_tot = sum(r["n_sources_ec"] for r in ev)
    print(summary)
    (ROOT / (a.out_prefix + "_summary.txt")).write_text(summary + "\n")
    print(f"wrote {out_csv} and {a.out_prefix}_summary.txt  (EC-annotated source pairs: {pair_tot})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
