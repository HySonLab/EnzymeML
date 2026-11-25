#!/usr/bin/env python3
"""Homology-matched control for the MechSplit vs standard-split gap (J-BHI M1c).

STATUS: UNTESTED. Written on the laptop checkout, where clean_records.pkl, the
per-protein prediction files (reports/ground_truth/*/*_pred.npz) and BLAST+ are
absent. Meant to run on Cheaha (module BLAST+/2.12.0-gompi-2020b). Nothing here
has been executed and no result is claimed.

Confound addressed
------------------
MechSplit is both EC-novel and (per reports/split_homology) lower-homology than
the standard split. A lower accuracy could therefore reflect sequence
dissimilarity rather than EC novelty. This script holds the *best training-hit
identity* distribution constant.

Exact definition (no retraining required)
-----------------------------------------
1. For each split, BLASTp (BLOSUM62, e-value 1e-3, up to 50 targets, defaults
   otherwise) of every test protein against that split's own training list:
     standard : ids/standard.txt        vs ids/train_standard.txt
     mechsplit: ids/mechsplit.txt       vs ids/train_mechsplit.txt (--mech-train)
   -outfmt "6 qseqid sseqid bitscore evalue pident", written without header to
   hits.tsv (the column order of reports/jbhi_revision/homology hits.tsv).
   Sequences come from clean_records.pkl ('entry', 'sequence').
2. Per query, best hit = highest bitscore (ties: higher pident). Its pident
   (HSP-level local identity, percent) is the homology score. No coverage
   filter is applied because the 5-column format carries no coverage; this
   differs from the MMseqs2 full-length regime in reports/split_homology.
   Queries with no hit at e<=1e-3 form their own stratum 'no_hit'.
3. Strata: no_hit, <30, 30-40, 40-50, 50-60, 60-70, 70-90, >=90 (percent).
4. Standard-split bin shares s_k are computed over all its test proteins.
5. Outputs
   (a) per-protein CSV (best hit, identity, stratum) for both splits;
   (b) matched MechSplit test subset: seeded draw without replacement of
       n_k = round(s_k * N) proteins per stratum, with N the largest size the
       scarcest stratum allows (id list written; strata with s_k>0 and no
       MechSplit proteins are reported as uncovered);
   (c) accuracy at L1-L4 per stratum, on the matched subset, and
       reweighted to the standard-split shares (post-stratification over all
       MechSplit test proteins, renormalised over covered strata), for every
       model row with saved predictions, from EXISTING per-protein predictions
       (seed-averaged correctness, rows discovered from *_seed42_pred.npz plus
       clean_pred.npz). Same strata are reported for the standard split, so the
       comparison is stratum by stratum.
   Intervals: cluster bootstrap over target-EC (L4) clusters, as in
   scripts/cluster_bootstrap.py. They exclude run-to-run (seed) variance, are
   not corrected for multiplicity, and per-stratum cells can be small (n shown).

Does it need retraining? No for the reweighting and the matched subset: both
re-read predictions already produced by models trained on the original
MechSplit/standard training sets. Caveat: the two splits' models were trained
on different training sets, so this controls the test-side homology
distribution, not the train-side. A split rebuilt to equal homology with
retraining is not built here.

Unverified assumptions (the script checks what it can and stops otherwise)
- the MechSplit training list is ids/train_mechsplit.txt (train_mechsplit_expanded.txt
  also exists; choose with --mech-train);
- pred.npz row order equals the order in the ids file / clean_pred.npz 'ids'
  (stopped if counts or order disagree);
- clean_records.pkl is a list of dicts with keys entry, ec, sequence.

Usage
-----
python scripts/jbhi_homology_matched_split.py blast   --out-dir reports/jbhi_revision/homology_matched --threads 8
python scripts/jbhi_homology_matched_split.py analyze --out-dir reports/jbhi_revision/homology_matched
"""
from __future__ import annotations

import argparse
import csv
import pickle
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
IDD = ROOT / "enzymeforge_v2/ablation/ids"
RECORDS = ROOT / "data/enzymeforge/processed/clean_records.pkl"
GT = ROOT / "reports/ground_truth"
EDGES = [30, 40, 50, 60, 70, 90]
STRATA = ["no_hit", "<30", "30-40", "40-50", "50-60", "60-70", "70-90", ">=90"]
LEVELS = ["acc_L1", "acc_L2", "acc_L3", "acc_L4"]


def stop(code, msg):
    print(msg, file=sys.stderr)
    sys.exit(code)


def read_ids(p: Path):
    if not p.is_file():
        stop(2, f"missing id list {p}")
    return [ln.strip() for ln in open(p) if ln.strip()]


def split_lists(a):
    return {"standard": (read_ids(IDD / "standard.txt"), read_ids(IDD / "train_standard.txt")),
            "mechsplit": (read_ids(IDD / "mechsplit.txt"), read_ids(IDD / a.mech_train))}


def load_records():
    if not RECORDS.is_file():
        stop(2, f"missing {RECORDS}")
    recs = pickle.load(open(RECORDS, "rb"))
    if not (isinstance(recs, list) and recs and isinstance(recs[0], dict)
            and {"entry", "sequence", "ec"} <= set(recs[0])):
        stop(3, f"unexpected clean_records schema: {type(recs)} "
                f"{list(recs[0]) if isinstance(recs, list) and recs and isinstance(recs[0], dict) else ''}")
    return {r["entry"]: r for r in recs}


def stratum(pident):
    if pident is None:
        return "no_hit"
    for e, name in zip(EDGES, STRATA[1:]):
        if pident < e:
            return name
    return STRATA[-1]


def cmd_blast(a):
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    by = load_records()
    for name, (test, train) in split_lists(a).items():
        tr = [u for u in train if u in by]
        te = [u for u in test if u in by]
        print(f"{name}: test {len(te)}/{len(test)} with sequence; train {len(tr)}/{len(train)}; "
              f"test∩train overlap {len(set(te) & set(tr))}")
        if len(te) != len(test):
            stop(3, f"{name}: test ids missing from clean_records; stopping.")
        for tag, ids in (("test", te), ("train", tr)):
            with open(out / f"{name}_{tag}.fasta", "w") as fh:
                for u in ids:
                    fh.write(f">{u}\n{by[u]['sequence']}\n")
        subprocess.run(["makeblastdb", "-in", str(out / f"{name}_train.fasta"), "-dbtype", "prot",
                        "-out", str(out / f"{name}_traindb")], check=True)
        subprocess.run(["blastp", "-query", str(out / f"{name}_test.fasta"), "-db", str(out / f"{name}_traindb"),
                        "-evalue", "1e-3", "-max_target_seqs", "50", "-num_threads", str(a.threads),
                        "-outfmt", "6 qseqid sseqid bitscore evalue pident",
                        "-out", str(out / f"{name}_hits.tsv")], check=True)
        print(f"wrote {out / (name + '_hits.tsv')}")
    return 0


def best_hits(path: Path):
    if not path.is_file():
        stop(2, f"missing {path}; run the blast step first")
    best = {}
    with open(path) as fh:
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if len(f) != 5:
                stop(3, f"{path}: expected 5 columns, got {len(f)}: {ln[:120]!r}")
            q, s, bits, ev, pid = f[0], f[1], float(f[2]), float(f[3]), float(f[4])
            if q == s:
                continue
            cur = best.get(q)
            if cur is None or (bits, pid) > (cur[1], cur[2]):
                best[q] = (s, bits, pid)
    return best


def aligned_ids(split, ids):
    """Row order of the saved predictions; stop if it cannot be confirmed."""
    import numpy as np
    cf = GT / split / "clean_pred.npz"
    if cf.exists():
        cid = [str(x) for x in np.load(cf, allow_pickle=True)["ids"]]
        if cid != ids:
            stop(3, f"{split}: clean_pred.npz ids differ in order/content from the ids file "
                    f"({len(cid)} vs {len(ids)}); order cannot be confirmed. Stopping.")
    return ids


def cmd_analyze(a):
    import numpy as np
    out = ROOT / a.out_dir
    by = load_records()
    lists = split_lists(a)
    info = {}
    for name, (test, _) in lists.items():
        bh = best_hits(out / f"{name}_hits.tsv")
        info[name] = {u: (stratum(bh[u][2]) if u in bh else "no_hit", bh.get(u)) for u in test}
        with open(out / f"{name}_best_hit_per_protein.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["uid", "best_hit", "bitscore", "pident", "stratum"])
            for u in test:
                s, h = info[name][u]
                w.writerow([u, h[0] if h else "", h[1] if h else "", h[2] if h else "", s])
    # shares and matched subset
    std_cnt = {k: 0 for k in STRATA}
    for u, (s, _) in info["standard"].items():
        std_cnt[s] += 1
    n_std = sum(std_cnt.values())
    share = {k: std_cnt[k] / n_std for k in STRATA}
    mech_by = defaultdict(list)
    for u, (s, _) in info["mechsplit"].items():
        mech_by[s].append(u)
    print("stratum: standard share (n) | mechsplit n")
    for k in STRATA:
        print(f"{k:>7}: {share[k]:.3f} ({std_cnt[k]}) | {len(mech_by[k])}")
    uncovered = sum(share[k] for k in STRATA if share[k] > 0 and not mech_by[k])
    ok = [k for k in STRATA if share[k] > 0 and mech_by[k]]
    N = int(min(len(mech_by[k]) / share[k] for k in ok))
    rng = random.Random(a.seed)
    subset = []
    for k in ok:
        subset += rng.sample(sorted(mech_by[k]), min(len(mech_by[k]), round(share[k] * N)))
    (out / "mechsplit_homology_matched_test_ids.txt").write_text("\n".join(sorted(subset)) + "\n")
    print(f"matched subset: N_target={N}, written={len(subset)}, uncovered standard mass={uncovered:.3f}")

    import significance_tests as st  # needs data/enzymeforge/processed/ec_mapping.pkl
    rows_out = []
    for split in ("standard", "mechsplit"):
        ids = aligned_ids(split, lists[split][0])
        rowsets = sorted({p.name.split("_seed")[0] for p in (GT / split).glob("*_seed42_pred.npz")})
        names = rowsets + (["clean"] if (GT / split / "clean_pred.npz").exists() else [])
        if not names:
            print(f"{split}: no prediction files found under {GT / split}; skipping accuracy")
            continue
        strat = np.array([info[split][u][0] for u in ids])
        primary = np.array([by[u]["ec"].split(";")[0].strip() for u in ids])
        _, cl = np.unique(primary, return_inverse=True)
        ncl = cl.max() + 1
        rng_b = np.random.default_rng(a.seed)
        draws = rng_b.integers(0, ncl, size=(a.n_boot, ncl))
        mult = np.stack([np.bincount(d, minlength=ncl) for d in draws]).astype(np.float32)
        W = mult[:, cl]                                    # n_boot x n_protein
        groups = {k: strat == k for k in STRATA}
        groups["ALL"] = np.ones(len(ids), bool)
        if split == "mechsplit":
            groups["MATCHED_SUBSET"] = np.isin(np.array(ids), list(subset))
        for row in names:
            for lvl in LEVELS:
                vs = [st.correct_vector(split, row, s, lvl) for s in (st.SEEDS if row != "clean" else (0,))]
                vs = [v for v in vs if v is not None]
                if not vs:
                    continue
                c = np.mean(vs, axis=0).astype(np.float32)
                if len(c) != len(ids):
                    stop(3, f"{split}/{row}/{lvl}: {len(c)} predictions vs {len(ids)} ids; order unconfirmed. Stopping.")
                num_k, den_k = {}, {}
                for g, m in groups.items():
                    num_k[g] = W[:, m] @ c[m]
                    den_k[g] = W[:, m].sum(1)
                    est = c[m].mean() if m.any() else float("nan")
                    with np.errstate(invalid="ignore", divide="ignore"):
                        bs = num_k[g] / den_k[g]
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if m.any() else (float("nan"),) * 2
                    rows_out.append([split, row, lvl, g, int(m.sum()), len(vs), round(float(est), 4),
                                     round(float(lo), 4), round(float(hi), 4)])
                if split == "mechsplit":
                    ks = [k for k in ok]
                    wt = np.array([share[k] for k in ks]); wt = wt / wt.sum()
                    est = sum(w * c[groups[k]].mean() for w, k in zip(wt, ks))
                    with np.errstate(invalid="ignore", divide="ignore"):
                        bs = sum(w * (num_k[k] / den_k[k]) for w, k in zip(wt, ks))
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                    rows_out.append([split, row, lvl, "REWEIGHTED_TO_STANDARD_SHARES", int(len(ids)), len(vs),
                                     round(float(est), 4), round(float(lo), 4), round(float(hi), 4)])
    with open(out / "accuracy_by_homology_stratum.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "row", "level", "group", "n_proteins", "n_seeds", "accuracy", "ci95_lo", "ci95_hi"])
        w.writerows(rows_out)
    print(f"wrote {len(rows_out)} rows to {out / 'accuracy_by_homology_stratum.csv'}")
    rw = [r for r in rows_out if r[3] == "REWEIGHTED_TO_STANDARD_SHARES" and r[2] == "acc_L1"]
    for r in rw:
        print("mechsplit reweighted acc_L1", r[1], r[6], f"[{r[7]}, {r[8]}]")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["blast", "analyze"])
    ap.add_argument("--out-dir", default="reports/jbhi_revision/homology_matched")
    ap.add_argument("--mech-train", default="train_mechsplit.txt")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    return cmd_blast(a) if a.step == "blast" else cmd_analyze(a)


if __name__ == "__main__":
    sys.exit(main())
