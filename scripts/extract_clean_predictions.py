#!/usr/bin/env python3
"""Recover CLEAN's per-sample predictions and verify they are the retrained run.

CLEAN is the baseline the paper's headline claims are measured against, but only
its aggregate metrics were ever saved, so no paired significance test against it
was possible. Its maxsep inference output survives in the CLEAN checkout, so the
predictions can be recovered without re-running inference --- provided they are
from the *retrained* model whose numbers the paper cites, not the pretrained
split100 model.

This script does not assume that. It recomputes accuracy, macro F1 and
acc_L1--L3 from the CSV and requires them to match
reports/clean_baseline/clean_{split}_trained_results.json before writing
anything. If they disagree, the CSV is from a different run and CLEAN must
actually be re-run; the script says so and writes nothing.

Output: reports/ground_truth/<split>/clean_pred.npz, keyed to the same protein
order as the EnzymeForge prediction dumps so McNemar can pair them.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
CLEAN_RESULTS = ROOT.parent / "CLEAN" / "app" / "results"
# Copies of the first run's maxsep output, committed so the predictions can be
# rebuilt without a CLEAN checkout. Used when the checkout has no such file.
COMMITTED_RESULTS = ROOT / "reports" / "clean_baseline" / "first_run"
IDS = {"standard": "enzymeforge_v2/ablation/ids/standard.txt",
       "mechsplit": "enzymeforge_v2/ablation/ids/mechsplit.txt"}
TOL = 5e-4          # the reference json is rounded to 4 dp


def parse_maxsep(path: Path) -> dict[str, str]:
    """``uniprot,EC:a.b.c.d/score[,EC:.../score...]`` -> first predicted EC."""
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        uid = parts[0].strip()
        first = next((p for p in parts[1:] if p.strip().startswith("EC:")), None)
        if first is None:
            continue
        out[uid] = first.strip().split("/")[0].replace("EC:", "").strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both", choices=["standard", "mechsplit", "both"])
    args = ap.parse_args()

    recs = pickle.load(open(ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb"))
    true_ec = {r["entry"]: r["ec"].split(";")[0].strip() for r in recs}

    splits = ["standard", "mechsplit"] if args.split == "both" else [args.split]
    ok_all = True
    for split in splits:
        csv = CLEAN_RESULTS / f"enzymeforge_{split}_maxsep.csv"
        if not csv.exists():
            csv = COMMITTED_RESULTS / csv.name
        ref_path = ROOT / f"reports/clean_baseline/clean_{split}_trained_results.json"
        if not csv.exists():
            print(f"[{split}] enzymeforge_{split}_maxsep.csv not found in {CLEAN_RESULTS} or "
                  f"{COMMITTED_RESULTS} - CLEAN must be re-run")
            ok_all = False
            continue
        if not ref_path.exists():
            print(f"[{split}] {ref_path.name} missing - cannot verify provenance")
            ok_all = False
            continue

        pred_map = parse_maxsep(csv)
        # Order by our canonical test-ID list so rows align with the EF dumps.
        ids = [i.strip() for i in open(ROOT / IDS[split]) if i.strip()]
        ids = [i for i in ids if i in pred_map and i in true_ec]
        pred = np.array([pred_map[i] for i in ids])
        true = np.array([true_ec[i] for i in ids])

        def trunc(a, lvl):
            return np.array([".".join(x.split(".")[:lvl]) for x in a])

        got = {
            "num_samples": len(ids),
            "accuracy": float((pred == true).mean()),
            "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        }
        for lvl in (1, 2, 3):
            got[f"acc_L{lvl}"] = float((trunc(pred, lvl) == trunc(true, lvl)).mean())

        ref = json.loads(ref_path.read_text())
        print(f"\n[{split}] recomputed from {csv.name} vs {ref_path.name}")
        print(f"  {'metric':12s} {'csv':>10s} {'reference':>10s} {'diff':>10s}")
        mismatch = []
        for k in ("num_samples", "accuracy", "macro_f1", "acc_L1", "acc_L2", "acc_L3"):
            if k not in ref:
                continue
            d = got[k] - ref[k]
            flag = "" if abs(d) <= (0 if k == "num_samples" else TOL) else "  <-- MISMATCH"
            if flag:
                mismatch.append(k)
            print(f"  {k:12s} {got[k]:10.4f} {ref[k]:10.4f} {d:+10.4f}{flag}")

        if mismatch:
            print(f"  [{split}] PROVENANCE CHECK FAILED on {mismatch}. This CSV is not "
                  f"the retrained run the paper cites; nothing written.")
            ok_all = False
            continue

        outdir = ROOT / "reports/ground_truth" / split
        outdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(outdir / "clean_pred.npz",
                            ids=np.array(ids), preds=pred, targets=true)
        print(f"  [{split}] verified; wrote {outdir.relative_to(ROOT)}/clean_pred.npz "
              f"({len(ids)} proteins)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
