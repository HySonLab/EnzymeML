#!/usr/bin/env python3
"""Aggregate reports/ground_truth/*/ into the consolidated results tables.

Emits both macro-F1 conventions side by side so the choice is explicit, and
writes reports/ground_truth/SUMMARY.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GT = ROOT / "reports/ground_truth"
SEEDS = [42, 43, 44]

DISPLAY = {
    "baseline_no_forgeas": "EF baseline",
    "gated_forgeas": "EF + G + FA",
    "gated_ar_baseline": "EF + G + AR",
    "gated_ar_forgeas": "EF + G + AR + FA",
    "ar_baseline": "EF + AR",
    "ar_scalar_forgeas": "EF + AR + FA(sc)",
}
ORDER = {
    "standard": ["baseline_no_forgeas", "gated_forgeas", "gated_ar_baseline", "gated_ar_forgeas"],
    "mechsplit": ["baseline_no_forgeas", "ar_baseline", "ar_scalar_forgeas", "gated_forgeas"],
}
COLS = {
    "standard": [("accuracy", "Acc"), ("macro_f1_sklearn", "mF1"),
                 ("macro_f1_lenient", "mF1 lenient"), ("auroc_sklearn", "AUROC"),
                 ("acc_L1", "acc_L1"), ("f1_L1_sklearn", "f1_L1")],
    "mechsplit": [("acc_L1", "acc_L1"), ("acc_L2", "acc_L2"), ("acc_L3", "acc_L3"),
                  ("f1_L1_sklearn", "f1_L1"), ("f1_L2_sklearn", "f1_L2"),
                  ("f1_L3_sklearn", "f1_L3"), ("f1_L3_lenient", "f1_L3 lenient")],
}
# baselines, already on sklearn conventions in their own eval scripts
REF = {
    "standard": {"CLEAN (retrained)": {"accuracy": .490, "macro_f1_sklearn": .332,
                                       "acc_L1": .950, "f1_L1_sklearn": .950},
                 "GraphEC (5-fold)": {"accuracy": .320, "macro_f1_sklearn": .213,
                                      "macro_f1_lenient": .285, "auroc_sklearn": .941,
                                      "acc_L1": .749, "f1_L1_sklearn": .797}},
    "mechsplit": {"CLEAN (retrained)": {"acc_L1": .411, "acc_L2": .202, "acc_L3": .108,
                                        "f1_L1_sklearn": .350, "f1_L2_sklearn": .085,
                                        "f1_L3_sklearn": .038}},
}
TRIVIAL = {"standard": {"acc_L1": .266, "acc_L3": .118},
           "mechsplit": {"acc_L1": .328, "acc_L3": .147}}

lines: list[str] = ["# Ground-truth results", "",
                    "Recomputed from the saved checkpoints by "
                    "`scripts/recompute_ground_truth.py`, all methods scored with "
                    "scikit-learn. Every run reproduces the accuracy logged by its "
                    "original training run.", ""]

for split in ("standard", "mechsplit"):
    d = GT / split
    if not d.exists():
        continue
    cols = COLS[split]
    lines += [f"## {split}", "",
              "| Model | " + " | ".join(c[1] for c in cols) + " |",
              "|" + "---|" * (len(cols) + 1)]
    for name, vals in REF[split].items():
        lines.append(f"| {name} | " + " | ".join(
            (f"{vals[k]:.3f}".lstrip("0") if k in vals else "—") for k, _ in cols) + " |")
    lines.append("| | " + " | ".join("" for _ in cols) + " |")

    means: dict[str, dict[str, float]] = {}
    for row in ORDER[split]:
        fs = [d / f"{row}_seed{s}.json" for s in SEEDS]
        recs = [json.load(open(f)) for f in fs if f.exists()]
        if not recs:
            continue
        means[DISPLAY[row]] = {}
        cells = []
        for k, _ in cols:
            v = np.array([r[k] for r in recs if k in r], dtype=float)
            if v.size == 0:
                cells.append("—")
                continue
            m, s = v.mean(), (v.std(ddof=1) if v.size > 1 else 0.0)
            means[DISPLAY[row]][k] = m
            cells.append(f"{m:.3f}".lstrip("0") + "±" + f"{s:.3f}".lstrip("0"))
        lines.append(f"| {DISPLAY[row]} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Best EF variant per column: " + "; ".join(
        f"**{c[1]}** {max(means, key=lambda r: means[r].get(c[0], -1))}"
        for c in cols if any(c[0] in v for v in means.values())))
    lines += ["", f"Constant-predictor floor (largest class in test): "
                  f"acc_L1 {TRIVIAL[split]['acc_L1']:.3f}, "
                  f"acc_L3 {TRIVIAL[split]['acc_L3']:.3f}", ""]

out = "\n".join(lines)
(GT / "SUMMARY.md").write_text(out)
print(out)
