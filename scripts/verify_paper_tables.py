#!/usr/bin/env python3
"""Verify every numeric cell in the paper's tables against the report artifacts.

Checks, all of them re-derived from JSON under ``reports/``:

1. Main Table 1 (standard) and Table 2 (MechSplit) — 3-seed mean±std from
   ``collect_all_multiseed.py``.
2. Main Table 3 — component-isolation deltas recomputed from the Table 2
   means plus ``gated_baseline``.
3. Supplementary Table S4 (full standard sweep) — seed-42 point estimates,
   including "best per column in bold".
4. Supplementary Table S6 (NEW-392 subset) — EF from
   ``reports/seed42_new392_price149.json``, GraphEC from the
   fair-comparison artifact.
5. Supplementary Table S7 (reduced-training-data comparison) — from
   ``reports/fair_comparison_sweep/*/metrics.json``, including the
   printed training-record counts.

Exit status is non-zero if any cell drifts, so this can gate a submission.

Usage:
    python scripts/verify_paper_tables.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from collect_all_multiseed import (  # noqa: E402
    MECHSPLIT_KEYS,
    STANDARD_KEYS,
    compute_stats,
    load_split_metrics,
)

SEEDS = (42, 43, 44)
RESULTS_TEX = PROJECT_ROOT / "paper/sections/results.tex"
SUPP_TEX = PROJECT_ROOT / "paper/supplementary.tex"
SWEEP_STD = PROJECT_ROOT / "reports/ablation_sweep_standard"

failures: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  DRIFT  {msg}")


def fmt3(x: float) -> str:
    """Format as the paper does: three decimals, leading zero stripped."""
    return f"{x:.3f}".lstrip("0")


def table_block(tex: str, label: str) -> str:
    return tex.split(label)[1].split(r"\end{tabular}")[0]


def cells(line: str) -> list[str]:
    raw = line.split(r"\\")[0].split("&")
    out = []
    for c in raw:
        c = c.replace(r"\textbf", "").replace(r"$^\dagger$", "")
        c = c.replace(r"$\pm$", "±").replace(r"\rotatebox{70}", "")
        out.append(re.sub(r"[{}\\$]", "", c).strip())
    return out


def seed_stats(row: str, split: str):
    by = {s: load_split_metrics(row, s, split) for s in SEEDS}
    by = {k: v for k, v in by.items() if v}
    keys = MECHSPLIT_KEYS if split == "mechsplit" else STANDARD_KEYS
    return compute_stats(by, keys), len(by)


# --------------------------------------------------------------------------
# 1. Main Tables 1 and 2 (mean±std)
# --------------------------------------------------------------------------
MAIN_TABLES = {
    "tab:standard": {
        "split": "standard",
        "cols": ["accuracy", "macro_f1", "auroc", "acc_L1", "f1_L1"],
        "rows": {
            "EF baseline": "baseline_no_forgeas",
            "EF + G + FA": "gated_forgeas",
            "EF + G + AR": "gated_ar_baseline",
            "EF + G + AR + FA": "gated_ar_forgeas",
        },
    },
    "tab:mechsplit": {
        "split": "mechsplit",
        "cols": ["acc_L1", "acc_L2", "acc_L3", "f1_L1", "f1_L2", "f1_L3"],
        "rows": {
            "EF baseline": "baseline_no_forgeas",
            "EF + AR": "ar_baseline",
            "EF + AR + FA(sc)": "ar_scalar_forgeas",
            "EF + G + FA": "gated_forgeas",
        },
    },
}

tex = RESULTS_TEX.read_text()
for label, spec in MAIN_TABLES.items():
    print(f"\n{label} (3-seed mean±std)")
    block = table_block(tex, rf"\label{{{label}}}")
    checked = 0
    for line in block.splitlines():
        if "&" not in line:
            continue
        c = cells(line)
        row_name = spec["rows"].get(c[0].replace("EF + AR + FA(sc)", "EF + AR + FA(sc)"))
        if row_name is None:
            continue
        stats, n = seed_stats(row_name, spec["split"])
        if n != 3:
            fail(f"{label} {c[0]}: only {n}/3 seeds available")
        for col, printed in zip(spec["cols"], c[1:]):
            s = stats.get(col)
            if s is None:
                fail(f"{label} {c[0]} {col}: no source value")
                continue
            # Format from the per-seed values, not from compute_stats' 4-dp
            # rounded mean/std -- double rounding flips 3-dp boundary cases
            # (e.g. std 0.002476 -> 0.0025 -> ".003" instead of ".002").
            vals = list(s["per_seed"].values())
            expect = f"{fmt3(float(np.mean(vals)))}±{fmt3(float(np.std(vals, ddof=1)))}"
            if printed.replace(" ", "") != expect:
                fail(f"{label} {c[0]} {col}: printed {printed}, source {expect}")
            checked += 1
    print(f"  checked {checked} cells")

# --------------------------------------------------------------------------
# 2. Main Table 3 (component-isolation deltas)
# --------------------------------------------------------------------------
print("\ntab:ablation (component deltas)")
DELTA_ROWS = {
    "+ AR vs. base": ("ar_baseline", "baseline_no_forgeas"),
    "+ AR+FA vs. +AR": ("ar_scalar_forgeas", "ar_baseline"),
    "+ G+FA vs. +G": ("gated_forgeas", "gated_baseline"),
    "+ G vs. base": ("gated_baseline", "baseline_no_forgeas"),
}
mech_means = {}
for row in {r for pair in DELTA_ROWS.values() for r in pair}:
    stats, n = seed_stats(row, "mechsplit")
    if n != 3:
        fail(f"tab:ablation: {row} has only {n}/3 MechSplit seeds")
    mech_means[row] = {k: v["mean"] for k, v in stats.items()}

block = table_block(tex, r"\label{tab:ablation}")
checked = 0
for line in block.splitlines():
    if "&" not in line:
        continue
    c = cells(line)
    key = c[0].replace(r"\ ", " ").replace("  ", " ").strip()
    if key not in DELTA_ROWS:
        continue
    a, b = DELTA_ROWS[key]
    for col, printed in zip(("acc_L1", "acc_L2", "acc_L3"), c[2:]):
        computed = (mech_means[a][col] - mech_means[b][col]) * 100
        want = f"{'+' if computed >= 0 else '-'}{abs(computed):.1f}"
        got = printed.replace("+", "+").replace("−", "-")
        if got != want:
            fail(f"tab:ablation {key} Δ{col}: printed {got}, source {want}")
        checked += 1
print(f"  checked {checked} cells")

# --------------------------------------------------------------------------
# 3. Supplementary Table S4 (full standard sweep, seed 42) + bolding
# --------------------------------------------------------------------------
print("\ntab:supp_sweep_standard (seed-42 point estimates)")
SUPP_LABEL_TO_ROW = {
    "G + FA": "gated_forgeas",
    "G + AR": "gated_ar_baseline",
    "AR + FA (full)": "ar_forgeas",
    "G + AR + FA": "gated_ar_forgeas",
    "stage2 + FA": "stage2_forgeas",
    "G": "gated_baseline",
    "FA (sc)": "forgeas_scalar_only",
    "mechcon + FA": "mechcon_forgeas",
    "FA (full, frozen)": "forgeas_full_frozen",
    "mechcon (low wt)": "mechcon_low_weight",
    "sigmoid + FA": "sigmoid_forgeas",
    "sigmoid + AR + FA": "sigmoid_ar_forgeas",
    "baseline": "baseline_no_forgeas",
    "AR": "ar_baseline",
    "AR + FA (sc)": "ar_scalar_forgeas",
    "sigmoid": "sigmoid_baseline",
    "EDL + FA": "edl_forgeas",
}
SUPP_COLS = ["accuracy", "macro_f1", "auroc", "acc_L1", "f1_L1"]
# AUROC comes from the tie-corrected recomputation, not from metrics.json.
tiecorrected = json.loads(
    (PROJECT_ROOT / "reports/auroc_tiecorrected.json").read_text()
)["rows"]

supp = SUPP_TEX.read_text()
block = table_block(supp, r"\label{tab:supp_sweep_standard}")
parsed: list[tuple[str, list[tuple[float | None, bool]]]] = []
checked = 0
for line in block.splitlines():
    if "&" not in line or "Row &" in line:
        continue
    c = cells(line)
    if c[0] not in SUPP_LABEL_TO_ROW:
        continue
    row = SUPP_LABEL_TO_ROW[c[0]]
    logged = json.loads((SWEEP_STD / row / "metrics.json").read_text())["eval"]["standard"]
    entry = tiecorrected.get(row, {}).get("seeds", {}).get("42")
    if entry and entry.get("reproduced") and entry.get("auroc") is not None:
        logged = dict(logged, auroc=entry["auroc"])
    else:
        fail(f"S4 {c[0]}: no verified tie-corrected AUROC for seed 42")
    vals = []
    for col, printed in zip(SUPP_COLS, c[1:]):
        truth = logged.get(col)
        bold = r"\textbf" in line.split("&")[SUPP_COLS.index(col) + 1]
        vals.append((truth, bold))
        if truth is None:
            if printed != "---":
                fail(f"S4 {c[0]} {col}: printed {printed} with no source")
            continue
        if printed != fmt3(truth):
            fail(f"S4 {c[0]} {col}: printed {printed}, source {fmt3(truth)}")
        checked += 1
    parsed.append((c[0], vals))
print(f"  checked {checked} cells")

for i, col in enumerate(SUPP_COLS):
    present = [(lab, v[i][0], v[i][1]) for lab, v in parsed if v[i][0] is not None]
    mx = max(v for _, v, _ in present)
    should = {lab for lab, v, _ in present if abs(v - mx) < 1e-9}
    bolded = {lab for lab, _, b in present if b}
    if should != bolded:
        fail(f"S4 bolding {col}: max is {sorted(should)}, bolded {sorted(bolded)}")
print(f"  checked bolding on {len(SUPP_COLS)} columns")

# --------------------------------------------------------------------------
# 4. Supplementary Table S6 (NEW-392 subset)
# --------------------------------------------------------------------------
print("\ntab:supp_new392 (NEW-392 subset, seed 42)")
S6_ROWS = {
    "EF baseline": "baseline_no_forgeas",
    "EF + G + FA": "gated_forgeas",
    "EF + G + AR + FA": "gated_ar_forgeas",
}
S6_COLS = ["accuracy", "macro_f1", "auroc", "acc_L1", "top_3", "top_5"]
# GraphEC comes from the fair-comparison run (sklearn AUROC). The EF rows in
# that same file got their AUROC from the pre-fix evaluator, so EF values come
# from the tie-corrected recomputation instead; every non-AUROC column is
# identical between the two sources.
fair = json.loads(
    (PROJECT_ROOT / "reports/fair_comparison/fair_comparison_new392.json").read_text()
)["models"]
ef_subsets = json.loads(
    (PROJECT_ROOT / "reports/seed42_new392_price149.json").read_text()
)
block = table_block(supp, r"\label{tab:supp_new392}")
checked = 0
for line in block.splitlines():
    if "&" not in line:
        continue
    c = cells(line)
    if c[0] == "GraphEC (5-fold)":
        src = fair["GraphEC_pretrained"]
    elif c[0] in S6_ROWS:
        src = ef_subsets[S6_ROWS[c[0]]]["subsets"]["new392"]
    else:
        continue
    for col, printed in zip(S6_COLS, c[1:]):
        if printed != fmt3(src[col]):
            fail(f"S6 {c[0]} {col}: printed {printed}, source {fmt3(src[col])}")
        checked += 1
print(f"  checked {checked} cells")

# --------------------------------------------------------------------------
# 5. Supplementary Table S7 (reduced-training-data comparison)
# --------------------------------------------------------------------------
print("\ntab:supp_matched (reduced-data GraphEC comparison)")
MATCHED_ROWS = {
    "EF baseline": "baseline_no_forgeas",
    "EF + G + AR": "gated_ar_baseline",
    "EF + G + AR + FA": "gated_ar_forgeas",
    "EF + G + FA": "gated_forgeas",
}
SWEEP_MATCHED = PROJECT_ROOT / "reports/fair_comparison_sweep"
# S7 is the 276-protein comparison, so GraphEC comes from the standard
# fair-comparison file -- NOT the 392-protein NEW-392 one used for S6.
fair_276 = json.loads(
    (PROJECT_ROOT / "reports/fair_comparison/fair_comparison_standard.json").read_text()
)["models"]
block = table_block(supp, r"\label{tab:supp_matched}")
checked = 0
for line in block.splitlines():
    if "&" not in line:
        continue
    c = cells(line)
    if c[0] == "GraphEC (5-fold)":
        src = fair_276["GraphEC_pretrained"]
    elif c[0] in MATCHED_ROWS:
        m = json.loads(
            (SWEEP_MATCHED / MATCHED_ROWS[c[0]] / "metrics.json").read_text()
        )
        src = m["eval"]["standard"]
        printed_n = c[1].replace("{,}", "").replace(",", "")
        if printed_n != str(m["num_train_records"]):
            fail(f"S7 {c[0]} train records: printed {printed_n}, "
                 f"source {m['num_train_records']}")
        checked += 1
    else:
        continue
    for col, printed in zip(["accuracy", "macro_f1"], c[2:]):
        if printed != fmt3(src[col]):
            fail(f"S7 {c[0]} {col}: printed {printed}, source {fmt3(src[col])}")
        checked += 1
print(f"  checked {checked} cells")

print()
if failures:
    print(f"FAILED — {len(failures)} cell(s) drifted from the artifacts")
    raise SystemExit(1)
print("OK — every checked cell matches the report artifacts")
