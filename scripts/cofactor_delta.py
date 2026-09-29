#!/usr/bin/env python3
"""Compute the controlled cofactor delta from a cofactor_delta_* run directory.

Pairs each cofactor-ON row against its `_nocofactor` twin, which differ only in
`use_cofactor` (enzymeforge_v2/ablation/rows.py rows 21/38 and 22/37), and
reports the per-seed and 3-seed-mean change in hierarchical accuracy.

Conventions match scripts/verify_paper_tables.py and the Table 3 deltas:
sample standard deviation over seeds, pooled SD = sqrt((s1^2 + s2^2)/2), and
deltas in percentage points. A run whose metrics.json is absent is reported as
MISSING and excluded; no value is ever interpolated or estimated.

Two noise scales are reported, and they answer different questions:

  * pooled SD  = sqrt((s_on^2 + s_off^2)/2), the Table 3 convention. It treats
    the two arms as independent samples and therefore carries the full
    seed-to-seed spread of each arm.
  * paired SD  = sample SD of the three per-seed differences. This design runs
    both arms at the SAME seed, so whatever a seed does to both arms (chiefly
    which epoch early stopping picks) cancels in the difference. When the seed
    effect is shared, the paired SD is the smaller and the correct scale for
    this experiment; when it is not, the two agree and nothing is gained.

The paired mean is algebraically identical to `delta_pp` (the mean of the
differences is the difference of the means), so the point estimate never
changes -- only the uncertainty attached to it. The paper number stays the
pooled reading for consistency with Table 3; the paired reading is reported
alongside it, never instead of it.

Usage:
    python scripts/cofactor_delta.py reports/cofactor_delta_20260927
    python scripts/cofactor_delta.py <dir> --csv reports/cofactor_delta.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

# split -> (cofactor-ON row, cofactor-OFF row)
PAIRS = {
    "mechsplit": ("ar_scalar_forgeas", "ar_scalar_forgeas_nocofactor"),
    "standard": ("gated_ar_forgeas", "gated_ar_forgeas_nocofactor"),
}
SEEDS = (42, 43, 44)
LEVELS = ("acc_L1", "acc_L2", "acc_L3")


def read_metric(root: Path, split: str, seed: int, row: str, key: str) -> float | None:
    """Return one metric, or None when the run has not produced metrics.json."""
    p = root / f"{split}_seed{seed}" / row / "metrics.json"
    if not p.is_file():
        return None
    ev = json.loads(p.read_text()).get("eval", {})
    # run_sweep nests the eval under the split name it was given.
    block = ev.get(split) or (next(iter(ev.values())) if len(ev) == 1 else None)
    if not block or key not in block:
        return None
    return float(block[key])


def collect(root: Path) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    missing: list[str] = []
    for split, (on_row, off_row) in PAIRS.items():
        for key in LEVELS:
            on_vals, off_vals, per_seed = [], [], {}
            for seed in SEEDS:
                on = read_metric(root, split, seed, on_row, key)
                off = read_metric(root, split, seed, off_row, key)
                for row_name, val in ((on_row, on), (off_row, off)):
                    if val is None and key == LEVELS[0]:
                        missing.append(f"{split}_seed{seed}/{row_name}")
                if on is None or off is None:
                    per_seed[seed] = None
                    continue
                on_vals.append(on)
                off_vals.append(off)
                per_seed[seed] = (on - off) * 100
            rec = {
                "split": split, "metric": key,
                "n_paired_seeds": len(on_vals),
                "on_mean": None, "off_mean": None,
                "delta_pp": None, "pooled_sd_pp": None, "delta_over_pooled_sd": None,
                "paired_sd_pp": None, "delta_over_paired_sd": None,
                **{f"delta_seed{s}_pp": per_seed.get(s) for s in SEEDS},
            }
            if len(on_vals) == len(SEEDS):
                on_m, off_m = st.mean(on_vals), st.mean(off_vals)
                pooled = ((st.stdev(on_vals) ** 2 + st.stdev(off_vals) ** 2) / 2) ** 0.5 * 100
                delta = (on_m - off_m) * 100
                # Paired scale: SD of the per-seed differences. Both arms share
                # the seed, so a seed effect common to both cancels here.
                diffs = [(o - f) * 100 for o, f in zip(on_vals, off_vals)]
                paired = st.stdev(diffs)
                rec.update(on_mean=on_m, off_mean=off_m, delta_pp=delta,
                           pooled_sd_pp=pooled,
                           delta_over_pooled_sd=(delta / pooled) if pooled > 0 else None,
                           paired_sd_pp=paired,
                           delta_over_paired_sd=(delta / paired) if paired > 0 else None)
            rows.append(rec)
    return rows, sorted(set(missing))


def fmt(v, spec: str) -> str:
    return "MISSING" if v is None else format(v, spec)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--per-seed", action="store_true",
                    help="also print each seed's ON-OFF delta as it lands. A single "
                         "seed is a preliminary reading, not a result: the paper "
                         "number stays the 3-seed mean in the table above.")
    args = ap.parse_args(argv)

    if not args.run_dir.is_dir():
        print(f"run_dir not found: {args.run_dir}", file=sys.stderr)
        return 2

    rows, missing = collect(args.run_dir)

    hdr = (f"{'split':10s} {'metric':7s} {'ON':>7s} {'OFF':>7s} {'delta_pp':>9s} "
           f"{'pooledSD':>9s} {'d/pSD':>6s} {'pairSD':>7s} {'d/rSD':>6s}  seeds")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['split']:10s} {r['metric']:7s} "
              f"{fmt(r['on_mean'], '.4f'):>7s} {fmt(r['off_mean'], '.4f'):>7s} "
              f"{fmt(r['delta_pp'], '+.2f'):>9s} {fmt(r['pooled_sd_pp'], '.2f'):>9s} "
              f"{fmt(r['delta_over_pooled_sd'], '+.2f'):>6s} "
              f"{fmt(r['paired_sd_pp'], '.2f'):>7s} "
              f"{fmt(r['delta_over_paired_sd'], '+.2f'):>6s}  "
              f"{r['n_paired_seeds']}/{len(SEEDS)}")
    print("d/pSD is the Table 3 convention (pooled SD). d/rSD uses the SD of "
          "the three per-seed differences, which is the matched-design scale; "
          "the point estimate delta_pp is identical under both.")

    if args.per_seed:
        print()
        sh = f"{'split':10s} {'metric':7s} " + " ".join(f"{'seed'+str(s):>11s}" for s in SEEDS)
        print(sh)
        print("-" * len(sh))
        for r in rows:
            cells = " ".join(f"{fmt(r[f'delta_seed{s}_pp'], '+.2f'):>11s}" for s in SEEDS)
            print(f"{r['split']:10s} {r['metric']:7s} {cells}")
        print("per-seed values are single runs, reported in pp; the 3-seed mean "
              "above is the number that goes in the paper.")

    if missing:
        print(f"\n{len(missing)} run(s) with no metrics.json:")
        for m in missing:
            print(f"  MISSING {m}")
        print("Deltas above are reported only where all three seeds paired.")
    else:
        print("\nall 12 runs present")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
