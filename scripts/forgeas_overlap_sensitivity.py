#!/usr/bin/env python3
"""Does ForgeAS's pretraining overlap with MechSplit's unseen EC classes move any margin?

ForgeAS was pretrained with an EC-level-3 triplet loss on a pool filtered against
the test sets by sequence identity only. reports/forgeas_pretraining_ec_overlap.json
lists the EC classes that MechSplit training never sees but that pool contains, and
the test proteins in them. This script repeats the paper's paired intervals with
those test proteins removed, and tabulates accuracy inside and outside them.

Reads reports/ground_truth/mechsplit/*_pred.npz (Cheaha). Changes no existing file;
writes reports/forgeas_overlap/sensitivity.csv and refuses to overwrite it.

Usage (repo root):  python scripts/forgeas_overlap_sensitivity.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import significance_tests as st          # noqa: E402
import combined_interval as ci           # noqa: E402
import clean_retrain_intervals as cri    # noqa: E402

ROOT = HERE.parent
OVERLAP = ROOT / "reports/forgeas_pretraining_ec_overlap.json"
OUT = ROOT / "reports/forgeas_overlap/sensitivity.csv"
SPLIT = "mechsplit"
LEVELS = ["acc_L1", "acc_L2", "acc_L3"]
CLEAN_RUNS = (0, 1, 2, 3)                # 0 is the default-seed run
SEEDS = {"seq_only_ar": (42, 43, 44, 45)}
ROWS = ["clean", "baseline_no_forgeas", "ar_baseline", "ar_scalar_forgeas", "gated_baseline",
        "gated_forgeas", "gated_ar_baseline", "gated_ar_forgeas", "seq_only_ar"]
PAIRS = [("ar_scalar_forgeas", "clean"), ("ar_baseline", "clean"), ("gated_ar_baseline", "clean"),
         ("gated_ar_forgeas", "clean"), ("gated_forgeas", "clean"),
         ("ar_baseline", "baseline_no_forgeas"), ("ar_scalar_forgeas", "ar_baseline"),
         ("gated_forgeas", "gated_baseline"), ("seq_only_ar", "ar_scalar_forgeas")]


def stack(row: str, level: str):
    if row == "clean":
        return np.stack([cri.clean_vector(SPLIT, s, level).astype(float) for s in CLEAN_RUNS])
    vs = [st.correct_vector(SPLIT, row, s, level) for s in SEEDS.get(row, tuple(st.SEEDS))]
    if any(v is None for v in vs):
        return None
    return np.stack([np.asarray(v, dtype=float) for v in vs])


def main() -> int:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite it")
    ov = json.loads(OVERLAP.read_text())
    ids = np.array([str(x) for x in np.load(st.GT / SPLIT / "clean_pred.npz", allow_pickle=True)["ids"]])
    base = np.load(st.GT / SPLIT / "baseline_no_forgeas_seed42_pred.npz", allow_pickle=True)
    clusters = base["targets"]
    if "ids" in base.files:
        assert [str(x) for x in base["ids"]] == list(ids), "EnzymeForge and CLEAN files differ in test order"
    l3 = set(ov["level3"]["test_ids_in_leaked_classes"])
    l4 = set(ov["level4"]["test_ids_in_leaked_classes"])
    missing = (l3 | l4) - set(ids)
    assert not missing, f"{len(missing)} overlap IDs are not test proteins"
    in3 = np.array([u in l3 for u in ids])
    in34 = np.array([u in (l3 | l4) for u in ids])
    masks = {"all": np.ones(len(ids), bool), "minus_L3": ~in3, "minus_L3_L4": ~in34}
    print(f"{len(ids)} test proteins | in a level-3 class seen only by ForgeAS: {in3.sum()} | "
          f"level 3 or 4: {in34.sum()} | kept: {masks['minus_L3'].sum()}, {masks['minus_L3_L4'].sum()}")

    Y = {(r, l): stack(r, l) for r in ROWS for l in LEVELS}
    absent = sorted({r for (r, l), v in Y.items() if v is None})
    if absent:
        print("no prediction files for:", absent)

    print("\n1. accuracy (percent, mean over runs) inside and outside the overlap classes")
    print(f"{'row':22s} {'level':7s} {'overlap L3':>11s} {'overlap L3|4':>13s} {'rest':>8s} {'all':>8s}")
    for r in ROWS:
        for l in LEVELS:
            y = Y[(r, l)]
            if y is None:
                continue
            f = lambda m: 100 * y[:, m].mean()
            print(f"{r:22s} {l:7s} {f(in3):11.2f} {f(in34):13.2f} {f(~in34):8.2f} {100 * y.mean():8.2f}")

    print("\n2. paired intervals with the overlap proteins removed (percentage points)")
    rows = []
    for name, m in masks.items():
        for a, b in PAIRS:
            for l in LEVELS:
                Ya, Yb = Y[(a, l)], Y[(b, l)]
                if Ya is None or Yb is None:
                    continue
                res = ci.combined_ci(Ya[:, m], Yb[:, m], clusters[m], 10000)
                df, tlo, thi = cri.t_interval(Ya[:, m], Yb[:, m], res)
                rows.append(dict(subset=name, n_proteins=int(m.sum()), level=l, a=a, b=b, **res,
                                 df_eff=df, ci_t_lo_pp=tlo, ci_t_hi_pp=thi))
                print(f"{name:12s} {l:7s} {a:19s} vs {b:19s} {res['delta_pp']:+6.2f} "
                      f"combined [{res['ci_normal_lo_pp']:+6.2f},{res['ci_normal_hi_pp']:+6.2f}] "
                      f"two-stage [{res['ci_boot2_lo_pp']:+6.2f},{res['ci_boot2_hi_pp']:+6.2f}]", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT.relative_to(ROOT)} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
