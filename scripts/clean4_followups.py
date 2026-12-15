#!/usr/bin/env python3
"""Two follow-ups that put CLEAN's four training runs into analyses that used one.

  knn       ESM-2 kNN (k=10) minus CLEAN on MechSplit, per level, with the same
            interval as combined_interval.py. kNN is deterministic (one run);
            CLEAN is the published run plus retrain seeds 1-3.
  homology  Reruns `jbhi_homology_matched_split.py analyze` unchanged, except
            that CLEAN's per-protein correctness is the mean over its four runs
            instead of the published run alone. It runs in a COPY of the
            analysis folder, so the existing outputs are not touched.

Needs reports/ground_truth/<split>/clean_seed{1,2,3}_pred.npz, which
clean_retrain_intervals.py writes. Refuses to overwrite anything.

  python scripts/clean4_followups.py knn
  python scripts/clean4_followups.py homology
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import significance_tests as st          # noqa: E402
import combined_interval as ci           # noqa: E402
import clean_retrain_intervals as cri    # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "reports/clean_baseline/retrains"
RETRAIN_SEEDS = (1, 2, 3)
KNN = ROOT / "reports/jbhi_revision/knn_esm2_perprotein.csv"
HOMOLOGY_DIR = ROOT / "reports/jbhi_revision/homology_matched"


def need_retrain_files(splits):
    for split in splits:
        for s in RETRAIN_SEEDS:
            p = st.GT / split / f"clean_seed{s}_pred.npz"
            if not p.exists():
                sys.exit(f"{p.relative_to(ROOT)} missing: run clean_retrain_intervals.py --split {split} first")


def cmd_knn(g):
    out = OUT / "knn_vs_clean4_mechsplit.csv"
    if out.exists():
        sys.exit(f"{out.relative_to(ROOT)} exists; refusing to overwrite it")
    need_retrain_files(["mechsplit"])
    base = np.load(st.GT / "mechsplit" / "clean_pred.npz", allow_pickle=True)
    ids = [str(x) for x in base["ids"]]
    rows = list(csv.DictReader(KNN.open()))
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != set(ids):
        sys.exit(f"{KNN.name}: {len(rows)} rows, {len(by_id)} distinct ids, "
                 f"{len(set(ids) - set(by_id))} test proteins missing; nothing written")
    clusters = np.load(st.GT / "mechsplit" / "baseline_no_forgeas_seed42_pred.npz")["targets"]
    written = []
    for lvl in (1, 2, 3):
        Ya = np.array([[float(by_id[i][f"primary_L{lvl}"]) for i in ids]])
        Yb = np.stack([cri.clean_vector("mechsplit", s, f"acc_L{lvl}").astype(float)
                       for s in (0,) + RETRAIN_SEEDS])
        res = ci.combined_ci(Ya, Yb, clusters, g.n_boot)
        df, tlo, thi = cri.t_interval(Ya, Yb, res)
        written.append(dict(split="mechsplit", level=f"acc_L{lvl}", a="knn_esm2_k10", b="clean",
                            acc_a=float(Ya.mean()), acc_b=float(Yb.mean()), **res,
                            df_eff=df, ci_t_lo_pp=tlo, ci_t_hi_pp=thi))
        print(f"  L{lvl}: kNN {100 * Ya.mean():.2f}  CLEAN(4 runs) {100 * Yb.mean():.2f}  "
              f"delta {res['delta_pp']:+.2f}  sampling only [{res['ci_cluster_lo_pp']:+.2f},{res['ci_cluster_hi_pp']:+.2f}]  "
              f"with CLEAN run variance [{res['ci_normal_lo_pp']:+.2f},{res['ci_normal_hi_pp']:+.2f}]  "
              f"t [{tlo:+.2f},{thi:+.2f}]  clusters {res['n_clusters']}", flush=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(written[0]))
        w.writeheader()
        w.writerows(written)
    print(f"wrote {out.relative_to(ROOT)}")


def cmd_homology(g):
    work = OUT / "homology_matched_clean4"
    if work.exists():
        sys.exit(f"{work.relative_to(ROOT)} exists; refusing to overwrite it")
    if not HOMOLOGY_DIR.is_dir():
        sys.exit(f"{HOMOLOGY_DIR.relative_to(ROOT)} missing: the BLAST step's outputs are needed")
    size_mb = sum(p.stat().st_size for p in HOMOLOGY_DIR.rglob("*") if p.is_file()) / 1e6
    if size_mb > g.max_copy_mb:
        sys.exit(f"{HOMOLOGY_DIR.relative_to(ROOT)} is {size_mb:.0f} MB (> {g.max_copy_mb}); not copying. "
                 f"Pass --max-copy-mb to allow it.")
    need_retrain_files(["standard", "mechsplit"])
    shutil.copytree(HOMOLOGY_DIR, work)
    print(f"copied {size_mb:.1f} MB to {work.relative_to(ROOT)}")

    original = st.correct_vector

    def with_four_clean_runs(split, row, seed, level):
        v = original(split, row, seed, level)
        if row != "clean" or v is None:
            return v
        runs = [np.asarray(v, dtype=float)] + [cri.clean_vector(split, s, level).astype(float)
                                               for s in RETRAIN_SEEDS]
        return np.mean(runs, axis=0)

    st.correct_vector = with_four_clean_runs
    import jbhi_homology_matched_split as hm
    sys.argv = ["jbhi_homology_matched_split.py", "analyze", "--out-dir", str(work.relative_to(ROOT))]
    try:
        hm.main()
    finally:
        st.correct_vector = original
    res = work / "accuracy_by_homology_stratum.csv"
    rows = [r for r in csv.DictReader(res.open()) if r["level"] == "acc_L1"
            and r["group"] in ("ALL", "REWEIGHTED_TO_STANDARD_SHARES")]
    acc = {(r["row"], r["split"], r["group"]): float(r["accuracy"]) for r in rows}
    print("\nacc_L1 gap to the standard split, raw -> re-weighted (pp)")
    for row in sorted({k[0] for k in acc}):
        try:
            std, raw, rw = (acc[(row, "standard", "ALL")], acc[(row, "mechsplit", "ALL")],
                            acc[(row, "mechsplit", "REWEIGHTED_TO_STANDARD_SHARES")])
        except KeyError:
            continue
        note = "  <- CLEAN, mean of four runs" if row == "clean" else ""
        print(f"  {row:24s} std {100 * std:.2f}  mech {100 * raw:.2f}  reweighted {100 * rw:.2f}  "
              f"gap {100 * (std - raw):.1f} -> {100 * (std - rw):.1f}{note}")
    print(f"results in {res.relative_to(ROOT)}; CLEAN rows there are four-run means "
          f"(the n_seeds column still says 1 for CLEAN)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["knn", "homology"])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--max-copy-mb", type=float, default=2000)
    g = ap.parse_args()
    (cmd_knn if g.step == "knn" else cmd_homology)(g)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
