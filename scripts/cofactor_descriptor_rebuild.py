#!/usr/bin/env python3
"""Rebuild the 21-d AlphaFill cofactor descriptor, optionally without
transplants from PDB entries that carry a held-out EC (leakage control).

Why
---
Limitation (vi): AlphaFill transplants ligands from PDB homologues of the query.
For 95.3% of MechSplit test proteins with an EC-annotated source, a source
shares the protein's full EC, which MechSplit holds out of training. A cofactor
gain could therefore be label leakage rather than cofactor chemistry. The row
`ar_scalar_forgeas_cofnoleak` (rows.py, index 42) trains on a descriptor from
which every transplant whose source entry is annotated (SIFTS) with a MechSplit
test EC is removed, for training and test proteins alike.

The module that built data/enzymeforge/processed/all_cofactors.pkl
(enzymeforge/data/cofactor_extractor.py, cited by the supplement) was never
committed. UPDATE: the module was found and committed on jbhi-seq-only (31d36b2) and is
carried here unchanged. The default variant "extractor" calls it directly; the
re-implementation below is kept only to diagnose mismatches. Its behaviour:

  dim 0     distance from each residue's CA to the nearest transplanted ligand
            heavy atom, divided by 20 A and clipped to [0, 1]
  dims 1-20 one-hot type of that nearest ligand over CURATED (order below);
            zero when the nearest ligand is not curated
  proteins with no transplant: all-zero [L, 21]

Two choices are stated differently in the paper (Methods: only curated ligands
are kept; Supplement: any ligand counts for distance) or not at all (CA from
the AlphaFold model in the AlphaFill file, or from all_structures.pkl, which
the original pipeline passed to the extractor). A third (is the type block
kept for residues beyond the 20 A cutoff?) is not stated. All three are
exposed as variants,
and `verify` scores every variant against the shipped pickle. A leakage-
controlled pickle may only be built with a variant that reproduces it.

Steps (Cheaha, CPU):
  python scripts/cofactor_descriptor_rebuild.py verify --n 500 \
      --json-dir data/enzymeforge/processed/alphafill/json_cache \
      --cif-dir  data/enzymeforge/cofactors [--fetch-missing]
  python scripts/cofactor_descriptor_rebuild.py test-ecs \
      --out reports/cofactor_study/mechsplit_test_ecs.txt
  python scripts/cofactor_descriptor_rebuild.py build --variant <winner> \
      --exclude-ec-file reports/cofactor_study/mechsplit_test_ecs.txt \
      --pdb2ec <SIFTS pdb_chain_enzyme.tsv.gz> --fetch-missing \
      --out data/enzymeforge/processed/all_cofactors_noleak_mechsplit.pkl
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

CURATED = ("HEM", "FAD", "FMN", "NAD", "NAP", "PLP", "TPP", "COA", "SAM", "ATP",
           "MG", "ZN", "FE", "FE2", "MN", "CU", "CA", "MO", "NI", "CO")
TYPE_INDEX = {c: i for i, c in enumerate(CURATED)}
CUTOFF = 20.0
CA_ATOM_INDEX = 1
# "extractor" calls the committed original code (enzymeforge/data/cofactor_extractor.py):
# CA from all_structures.pkl, every HETATM atom of the AlphaFill file (hydrogens
# included) counts for distance, type block only for the 20 curated codes.
# The others are re-implementations kept as diagnostics.
# name -> (CA source, ligand scope, type block only within the cutoff)
VARIANTS = {"extractor": ("pkl", "extractor", False)} | {
    f"{ca}_{scope}{'_typecut' if cut else ''}": (ca, scope, cut)
    for ca in ("cif", "pkl") for scope in ("all", "curated") for cut in (False, True)
}
URL_CIF = "https://alphafill.eu/v1/aff/{}"
URL_JSON = "https://alphafill.eu/v1/aff/{}/json"
_TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|\S+")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _open_text(p: Path):
    return gzip.open(p, "rt") if p.suffix == ".gz" else open(p, "r")


def parse_atom_site(path: Path) -> dict[str, list]:
    """Minimal mmCIF reader for the _atom_site loop (no external dependency)."""
    cols: list[str] = []
    rows: list[list[str]] = []
    state = 0  # 0 search, 1 header, 2 body
    with _open_text(path) as fh:
        for line in fh:
            s = line.strip()
            if state == 0:
                if s == "loop_":
                    state = 0.5
                continue
            if state == 0.5:
                if s.startswith("_atom_site."):
                    cols.append(s.split()[0][len("_atom_site."):])
                    state = 1
                else:
                    state = 0
                continue
            if state == 1:
                if s.startswith("_atom_site."):
                    cols.append(s.split()[0][len("_atom_site."):])
                    continue
                state = 2
            if state == 2:
                if not s:
                    continue
                if s == "#" or s.startswith("loop_") or s.startswith("_"):
                    break
                toks = [t[1:-1] if t[:1] in "'\"" else t for t in _TOKEN.findall(s)]
                if len(toks) == len(cols):
                    rows.append(toks)
    if not cols:
        raise ValueError(f"{path}: no _atom_site loop")
    return {c: [r[i] for r in rows] for i, c in enumerate(cols)}


def model_ca(atoms: dict[str, list]) -> np.ndarray:
    """CA coordinates of the polymer, ordered by label_seq_id (first altloc)."""
    seen, out = set(), []
    for g, a, sid, alt, x, y, z in zip(atoms["group_PDB"], atoms["label_atom_id"],
                                       atoms["label_seq_id"], atoms.get("label_alt_id", []) or
                                       ["."] * len(atoms["group_PDB"]),
                                       atoms["Cartn_x"], atoms["Cartn_y"], atoms["Cartn_z"]):
        if g == "ATOM" and a == "CA" and sid.lstrip("-").isdigit() and sid not in seen:
            seen.add(sid)
            out.append((int(sid), float(x), float(y), float(z)))
    out.sort()
    return np.array([[x, y, z] for _, x, y, z in out], dtype=np.float64).reshape(-1, 3)


def ligand_atoms(atoms: dict[str, list], keep_asym: set[str]) -> list[tuple[str, np.ndarray]]:
    """[(comp_id, heavy-atom xyz [n,3])] for HETATM groups whose label_asym_id is kept."""
    by: dict[str, list] = {}
    comp: dict[str, str] = {}
    for g, el, c, asym, x, y, z in zip(atoms["group_PDB"], atoms["type_symbol"],
                                       atoms["label_comp_id"], atoms["label_asym_id"],
                                       atoms["Cartn_x"], atoms["Cartn_y"], atoms["Cartn_z"]):
        if g != "HETATM" or asym not in keep_asym or el in ("H", "D") or c == "HOH":
            continue
        by.setdefault(asym, []).append((float(x), float(y), float(z)))
        comp[asym] = c
    return [(comp[a], np.array(v, dtype=np.float64)) for a, v in by.items()]


def transplant_asyms(obj: dict, exclude_pdb: Optional[set[str]] = None) -> tuple[set[str], int, int]:
    """label_asym_ids of transplants, dropping hits whose pdb_id is excluded.
    Returns (asyms kept, n hits with transplants, n hits dropped)."""
    hits = obj.get("hits") or []
    keep, n_hits, n_drop = set(), 0, 0
    for h in hits:
        tr = h.get("transplants") or []
        if not tr:
            continue
        n_hits += 1
        if exclude_pdb and str(h.get("pdb_id", "")).lower() in exclude_pdb:
            n_drop += 1
            continue
        for t in tr:
            keep.add(str(t["asym_id"]))
    return keep, n_hits, n_drop


# ---------------------------------------------------------------------------
# Descriptor
# ---------------------------------------------------------------------------

def descriptor(ca: np.ndarray, ligands: list[tuple[str, np.ndarray]], scope: str,
               type_cut: bool = False) -> np.ndarray:
    L = ca.shape[0]
    out = np.zeros((L, 1 + len(CURATED)), dtype=np.float32)
    ligs = [(c, x) for c, x in ligands if scope == "all" or c in TYPE_INDEX]
    if not ligs or L == 0:
        return out
    best = np.full(L, np.inf)
    best_type = np.full(L, -1)
    for c, xyz in ligs:
        d = np.sqrt(((ca[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)).min(1)
        upd = d < best
        best[upd] = d[upd]
        best_type[upd] = TYPE_INDEX.get(c, -1)
    ok = np.isfinite(best)                 # NaN CA rows keep a zero row
    out[ok, 0] = np.clip(best[ok] / CUTOFF, 0.0, 1.0)
    typed = ok & (best_type >= 0)
    if type_cut:
        typed &= best < CUTOFF
    rows = np.where(typed)[0]
    out[rows, 1 + best_type[rows]] = 1.0
    return out


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def find_file(d: Path, uid: str, kind: str) -> Optional[Path]:
    exts = (".json", ".json.gz") if kind == "json" else (".cif", ".cif.gz", ".mmcif")
    for e in exts:
        for name in (f"{uid}{e}", f"AF-{uid}-F1-model_v4{e}", f"AF-{uid}-F1{e}"):
            p = d / name
            if p.is_file():
                return p
    hits = [p for p in d.glob(f"*{uid}*") if any(str(p).endswith(e) for e in exts)]
    return hits[0] if len(hits) == 1 else None


def fetch(uid: str, kind: str, dst_dir: Path, delay: float) -> Optional[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    url = (URL_JSON if kind == "json" else URL_CIF).format(uid)
    dst = dst_dir / f"{uid}.{'json' if kind == 'json' else 'cif'}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                dst.write_bytes(r.read())
            time.sleep(delay)
            return dst
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(5 * (attempt + 1))
        except Exception:  # noqa: BLE001
            time.sleep(5 * (attempt + 1))
    return None


def protein_inputs(uid, a, fetched_log):
    jp = find_file(Path(a.json_dir), uid, "json")
    cp = find_file(Path(a.cif_dir), uid, "cif")
    if a.fetch_missing:
        fd = Path(a.fetch_dir)
        if jp is None:
            jp = find_file(fd, uid, "json") or fetch(uid, "json", fd, a.delay)
            fetched_log["json"] += jp is not None
        if cp is None:
            cp = find_file(fd, uid, "cif") or fetch(uid, "cif", fd, a.delay)
            fetched_log["cif"] += cp is not None
    return jp, cp


def dropped_asyms(obj: dict, exclude_pdb: Optional[set[str]]) -> set[str]:
    """label_asym_ids of transplants whose source pdb_id is excluded."""
    out = set()
    for h in obj.get("hits") or []:
        if exclude_pdb and str(h.get("pdb_id", "")).lower() in exclude_pdb:
            out |= {str(t["asym_id"]) for t in (h.get("transplants") or [])}
    return out


def _build_extractor(cp, struct, drop: set[str]):
    from enzymeforge.data.cofactor_extractor import (
        compute_residue_cofactor_features, parse_transplanted_ligands)
    if struct is None or cp is None:
        return None
    coords = struct[0] if isinstance(struct, (tuple, list)) else struct
    coords = coords.numpy() if hasattr(coords, "numpy") else np.asarray(coords)
    ca = coords[:, CA_ATOM_INDEX, :]
    text = _open_text(cp).read()
    if drop:
        # HETATM id element atom alt comp asym ...: field 6 is label_asym_id
        def _asym(ln):
            t = _TOKEN.findall(ln)
            return t[6] if len(t) > 6 else None
        text = "\n".join(ln for ln in text.splitlines()
                         if not (ln.startswith("HETATM") and _asym(ln) in drop))
    return compute_residue_cofactor_features(ca, parse_transplanted_ligands(text)).numpy()


def build_one(uid, jp, cp, variant, struct, exclude_pdb=None):
    ca_src, scope, type_cut = VARIANTS[variant]
    obj = json.loads(_open_text(jp).read()) if jp else {"hits": None}
    keep, n_hits, n_drop = transplant_asyms(obj, exclude_pdb)
    if scope == "extractor":
        if exclude_pdb and jp is None:
            return None, n_hits, n_drop     # cannot tell which ligands to drop
        return _build_extractor(cp, struct, dropped_asyms(obj, exclude_pdb)), n_hits, n_drop
    atoms = parse_atom_site(cp) if (cp and (keep or ca_src == "cif")) else None
    if ca_src == "cif":
        if atoms is None:
            return None, n_hits, n_drop
        ca = model_ca(atoms)
    else:
        if struct is None:
            return None, n_hits, n_drop
        coords = struct[0] if isinstance(struct, tuple) else struct
        ca = np.asarray(coords, dtype=np.float64)[:, CA_ATOM_INDEX, :]
    ligs = ligand_atoms(atoms, keep) if (atoms is not None and keep) else []
    return descriptor(ca, ligs, scope, type_cut), n_hits, n_drop


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _ids(a) -> list[str]:
    out = []
    for p in a.ids:
        out += [ln.strip() for ln in Path(p).read_text().splitlines() if ln.strip()]
    return list(dict.fromkeys(out))


def compare(ref: np.ndarray, got: np.ndarray, tol: float) -> dict:
    ref = np.asarray(ref, dtype=np.float32)
    if ref.shape != got.shape:
        n = min(ref.shape[0], got.shape[0])
        return {"shape_ok": False, "ok": False, "len_ref": ref.shape[0], "len_got": got.shape[0],
                "dist_maxdiff": float(np.abs(ref[:n, 0] - got[:n, 0]).max()) if n else np.nan,
                "type_agree": float((ref[:n, 1:].argmax(1) == got[:n, 1:].argmax(1)).mean()) if n else np.nan}
    dd = float(np.abs(ref[:, 0] - got[:, 0]).max()) if ref.size else 0.0
    ta = bool(np.array_equal(ref[:, 1:] > 0.5, got[:, 1:] > 0.5))
    return {"shape_ok": True, "ok": dd <= tol and ta, "dist_maxdiff": dd, "type_agree": float(ta)}


def cmd_verify(a) -> int:
    ref = pickle.loads(Path(a.cofactors_pkl).read_bytes())
    structs = pickle.loads(Path(a.structures_pkl).read_bytes())
    ids = [u for u in _ids(a) if u in ref and u in structs]
    rng = random.Random(a.seed)
    nz = [u for u in ids if float(np.abs(np.asarray(ref[u])).sum()) > 0]
    z = [u for u in ids if u not in set(nz)]
    # mostly descriptor-bearing proteins, plus some all-zero ones
    sample = rng.sample(nz, min(len(nz), int(a.n * 0.9))) + rng.sample(z, min(len(z), a.n // 10))
    fetched = Counter()
    res = {v: Counter() for v in VARIANTS}
    worst = {v: [] for v in VARIANTS}
    for i, uid in enumerate(sample):
        jp, cp = protein_inputs(uid, a, fetched)
        for v in VARIANTS:
            try:
                got, _, _ = build_one(uid, jp, cp, v, structs[uid])
            except Exception as e:  # noqa: BLE001  one bad file must not end the run
                res[v]["error"] += 1
                worst[v].append((uid, {"error": f"{type(e).__name__}: {e}"[:200]}))
                continue
            if got is None:
                # No AlphaFill file: the original extractor returns all zeros
                # (fetch failure / 404), and build zero-fills, so score that.
                res[v]["no_input"] += 1
                got = np.zeros(np.asarray(ref[uid]).shape, dtype=np.float32)
            c = compare(ref[uid], got, a.tol)
            res[v]["n"] += 1
            res[v]["ok"] += c["ok"]
            res[v]["shape_ok"] += c["shape_ok"]
            if not c["ok"]:
                worst[v].append((uid, c))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(sample)}", flush=True)
    summary = {}
    for v in VARIANTS:
        n = max(res[v]["n"] + res[v]["error"], 1)
        summary[v] = {"n": res[v]["n"], "no_input": res[v]["no_input"],
                      "exact_frac": res[v]["ok"] / n, "shape_ok_frac": res[v]["shape_ok"] / n,
                      "errors": res[v]["error"],
                      "passes": res[v]["ok"] / n >= a.gate,
                      "examples_failing": worst[v][:5]}
    top = max(summary[v]["exact_frac"] for v in VARIANTS)
    tied = [v for v in VARIANTS if summary[v]["exact_frac"] == top]
    best = tied[0]
    summary["_best"] = best
    summary["_tied_best"] = tied   # indistinguishable on this sample
    summary["_gate"] = a.gate
    summary["_passes"] = summary[best]["exact_frac"] >= a.gate
    summary["_passing"] = [v for v in VARIANTS if summary[v]["passes"]]
    summary["_fetched"] = dict(fetched)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(summary, indent=1, default=str))
    for v in VARIANTS:
        s = summary[v]
        print(f"{v:12s} n={s['n']:4d} reproduces={s['exact_frac']:.3f} "
              f"shape_ok={s['shape_ok_frac']:.3f} no_input={s['no_input']} errors={s['errors']}")
    print(f"best={tied} passing={summary['_passing']} gate={a.gate} report={a.report}")
    return 0 if summary["_passes"] else 1


def cmd_test_ecs(a) -> int:
    from jbhi_leakage_alphafill import norm_ec
    recs = pickle.loads(Path(a.records).read_bytes())
    ec_of = {r["entry"]: r["ec"] for r in recs if "entry" in r and "ec" in r}
    test = [ln.strip() for ln in Path(a.test_ids).read_text().splitlines() if ln.strip()]
    ecs = set()
    for u in test:
        for e in str(ec_of.get(u, "")).split(";"):
            if e.strip():
                t = norm_ec(e)
                if all(x not in ("-", "n", "") for x in t):
                    ecs.add(".".join(t))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(sorted(ecs)) + "\n")
    print(f"{len(ecs)} full ECs from {len(test)} test proteins -> {a.out}")
    return 0


def cmd_build(a) -> int:
    from jbhi_leakage_alphafill import read_sifts
    verify_report = json.loads(Path(a.verify_report).read_text())
    # Protocol: the chosen variant must itself clear the gate (not merely be top).
    if not (verify_report.get(a.variant) or {}).get("passes"):
        print(f"refusing: variant {a.variant} does not pass the gate in {a.verify_report} "
              f"(passing={verify_report.get('_passing')})")
        return 3
    excl_ecs = {tuple(ln.strip().split(".")) for ln in Path(a.exclude_ec_file).read_text().splitlines()
                if ln.strip()}
    pdb2ec = read_sifts(Path(a.pdb2ec))
    exclude_pdb = {p for p, ecs in pdb2ec.items() if any(tuple(e) in excl_ecs for e in ecs)}
    print(f"{len(excl_ecs)} excluded ECs -> {len(exclude_pdb)} excluded PDB entries")
    ref = pickle.loads(Path(a.cofactors_pkl).read_bytes())
    structs = pickle.loads(Path(a.structures_pkl).read_bytes())
    ids = [u for u in _ids(a) if u in ref]
    out, stats_rows = {}, []
    fetched = Counter()
    n_fallback = 0
    for i, uid in enumerate(ids):
        jp, cp = protein_inputs(uid, a, fetched)
        try:
            got, n_hits, n_drop = build_one(uid, jp, cp, a.variant, structs.get(uid), exclude_pdb)
        except Exception as e:  # noqa: BLE001  counted below as a zero-filled protein
            print(f"error {uid}: {type(e).__name__}: {e}"[:200], flush=True)
            got, n_hits, n_drop = None, 0, 0
        if got is None or got.shape != np.asarray(ref[uid]).shape:
            # No AlphaFill input reachable: the protein keeps no descriptor at all
            # (zeros), never the leaky original. Counted and reported.
            got = np.zeros(np.asarray(ref[uid]).shape, dtype=np.float32)
            n_fallback += 1
        out[uid] = got
        stats_rows.append((uid, n_hits, n_drop, int(np.abs(got).sum() > 0),
                           int(float(np.abs(np.asarray(ref[uid])).sum()) > 0)))
        if (i + 1) % 2000 == 0:
            print(f"{i + 1}/{len(ids)}", flush=True)
    import torch
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as fh:
        pickle.dump({u: torch.from_numpy(v) for u, v in out.items()}, fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    st = Path(str(a.out) + ".stats.tsv")
    with open(st, "w") as fh:
        fh.write("uid\tn_hits_with_transplants\tn_hits_dropped\tnonzero_new\tnonzero_orig\n")
        for r in stats_rows:
            fh.write("\t".join(map(str, r)) + "\n")
    nz_new = sum(r[3] for r in stats_rows)
    nz_old = sum(r[4] for r in stats_rows)
    print(json.dumps({"proteins": len(ids), "nonzero_orig": nz_old, "nonzero_new": nz_new,
                      "hits_dropped": sum(r[2] for r in stats_rows),
                      "hits_total": sum(r[1] for r in stats_rows),
                      "no_input_zeroed": n_fallback, "fetched": dict(fetched),
                      "out": a.out, "stats": str(st)}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--ids", action="append",
                       default=None, help="id files (default: MechSplit train + test)")
        p.add_argument("--json-dir", default="data/enzymeforge/processed/alphafill/json_cache")
        p.add_argument("--cif-dir", default="data/enzymeforge/cofactors")
        p.add_argument("--fetch-missing", action="store_true")
        p.add_argument("--fetch-dir", default="data/enzymeforge/processed/alphafill/fetched")
        p.add_argument("--delay", type=float, default=0.5)
        p.add_argument("--cofactors-pkl", default="data/enzymeforge/processed/all_cofactors.pkl")
        p.add_argument("--structures-pkl", default="data/enzymeforge/processed/all_structures.pkl")

    v = sub.add_parser("verify")
    common(v)
    v.add_argument("--n", type=int, default=500)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--tol", type=float, default=1e-4)
    v.add_argument("--gate", type=float, default=0.95)
    v.add_argument("--report", default="reports/cofactor_study/descriptor_verify.json")
    t = sub.add_parser("test-ecs")
    t.add_argument("--records", default="data/enzymeforge/processed/clean_records.pkl")
    t.add_argument("--test-ids", default="enzymeforge_v2/ablation/ids/mechsplit.txt")
    t.add_argument("--out", required=True)
    b = sub.add_parser("build")
    common(b)
    b.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    b.add_argument("--verify-report", default="reports/cofactor_study/descriptor_verify.json")
    b.add_argument("--exclude-ec-file", required=True)
    b.add_argument("--pdb2ec", required=True)
    b.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if getattr(a, "ids", "x") is None:
        a.ids = ["enzymeforge_v2/ablation/ids/train_mechsplit.txt",
                 "enzymeforge_v2/ablation/ids/mechsplit.txt"]
    return {"verify": cmd_verify, "test-ecs": cmd_test_ecs, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
