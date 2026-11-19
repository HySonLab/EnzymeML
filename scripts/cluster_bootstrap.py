#!/usr/bin/env python3
"""Cluster bootstrap for paired accuracy margins (J-BHI review M3).

Proteins are attached to M-CSA entries by EC, so test proteins that share a
target EC share labels and largely share errors. Resampling proteins (or
McNemar over proteins) overstates the effective n. Here whole clusters --
defined by the target EC class (L4 string, equal to the M-CSA entry for 78% of
entries) -- are resampled with replacement. Seeds are averaged inside each
resample so that the interval reflects cluster sampling; seed variance is
reported separately by the sweep aggregator.

Requires reports/ground_truth/<split>/*_pred.npz and ec_mapping.pkl (server
side; not present in the laptop checkout).

Usage: python scripts/cluster_bootstrap.py --split mechsplit --level acc_L1 \
         --a ar_scalar_forgeas --b clean --n-boot 10000 --out reports/cluster_bootstrap.csv
"""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import significance_tests as st  # reuses correct_vector / LEVELS


def seed_mean(split, row, level):
    vs = [st.correct_vector(split, row, s, level) for s in st.SEEDS] if row not in ("clean", "graphec") \
        else [st.correct_vector(split, row, 0, level)]
    vs = [v for v in vs if v is not None]
    return np.mean(vs, axis=0) if vs else None


def clusters_from_targets(split, row="baseline_no_forgeas", seed=42):
    d = np.load(st.GT / split / f"{row}_seed{seed}_pred.npz")
    return d["targets"]


def boot(a, b, cl, n_boot, rng):
    ids, inv = np.unique(cl, return_inverse=True)
    k = len(ids)
    sa = np.bincount(inv, weights=a, minlength=k); sb = np.bincount(inv, weights=b, minlength=k)
    cnt = np.bincount(inv, minlength=k).astype(float)
    out = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, k, k)
        out[i] = (sa[j].sum() - sb[j].sum()) / cnt[j].sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="mechsplit"); ap.add_argument("--level", default="acc_L1")
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--n-boot", type=int, default=10000); ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--out", default="reports/cluster_bootstrap.csv")
    g = ap.parse_args()
    a = seed_mean(g.split, g.a, g.level); b = seed_mean(g.split, g.b, g.level)
    if a is None or b is None:
        sys.exit("missing predictions for a or b")
    cl = clusters_from_targets(g.split)
    d = boot(a, b, cl, g.n_boot, np.random.default_rng(g.rng))
    lo, hi = np.percentile(d, [2.5, 97.5])
    row = dict(split=g.split, level=g.level, a=g.a, b=g.b, n_clusters=len(np.unique(cl)),
               delta_pp=100 * (a.mean() - b.mean()), ci_lo_pp=100 * lo, ci_hi_pp=100 * hi,
               p_two_sided=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / g.n_boot))
    p = Path(g.out); new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row); new and w.writeheader(); w.writerow(row)
    print(row)

if __name__ == "__main__":
    main()
