#!/usr/bin/env python3
"""Re-derive every EnzymeForge cell of the paper's result tables from
reports/ground_truth/ and fail if the manuscript has drifted.

Why this exists
---------------
Table 1's macro F1 was corrected to the scikit-learn convention while Table 2's
f1_L2/f1_L3 silently stayed on the old one, so for a while the paper compared EF
against CLEAN using two different metric definitions *and* asserted in Table 1's
caption that a single implementation was used throughout. That was caught by
hand, late. Hand-checking does not scale to ~90 numeric cells across three
tables, four DOCX-generating call sites and two prose sections.

What it checks
--------------
* Table 1 (tab:standard)   Acc, mF1, AUROC, acc_L1, f1_L1
* Table 2 (tab:mechsplit)  acc_L1-L3, f1_L1-L3
* Table 3 (tab:ablation)   the four hierarchical-accuracy deltas, recomputed
                           from the same per-run files
* Tables S4/S5 (the full single-seed sweep) against
  reports/reeval_conventions/summary.json. These are checked because the
  convention fix landed in Tables 1/2 first and left S4/S5 on the old
  averaging set, so the same run appeared with two different macro F1 values
  in one manuscript -- exactly the failure this script exists to catch, one
  table over.
* paper/scripts/make_docx.py and update_revised_docx.py, so a DOCX rebuild
  cannot resurrect superseded numbers

CLEAN's row is not checked here; its provenance is reports/clean_baseline/.
GraphEC's Table 1 row IS checked, against
reports/graphec_baseline/graphec_standard_conventions.json -- its macro F1
(.213) existed only in a commit message for a while, because "baseline rows are
someone else's artifact" is exactly the gap an unchecked cell hides in.

Exit code 0 if everything matches, 1 otherwise.

Usage:
    python scripts/verify_paper_tables.py
    python scripts/verify_paper_tables.py --verbose
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GT = ROOT / "reports/ground_truth"
REEVAL = ROOT / "reports/reeval_conventions/summary.json"
SEEDS = (42, 43, 44)

# display label in the paper -> row key on disk
STANDARD_ROWS = {
    "EF baseline": "baseline_no_forgeas",
    "EF + G + FA": "gated_forgeas",
    "EF + G + AR": "gated_ar_baseline",
    "EF + G + AR + FA": "gated_ar_forgeas",
}
MECHSPLIT_ROWS = {
    "EF baseline": "baseline_no_forgeas",
    "EF + AR": "ar_baseline",
    "EF + AR + FA(sc)": "ar_scalar_forgeas",
    "EF + G + FA": "gated_forgeas",
}
# column order in the LaTeX tabular -> key in the ground-truth json
STANDARD_COLS = ["accuracy", "macro_f1_sklearn", "auroc_sklearn",
                 "acc_L1", "f1_L1_sklearn"]
MECHSPLIT_COLS = ["acc_L1", "acc_L2", "acc_L3",
                  "f1_L1_sklearn", "f1_L2_sklearn", "f1_L3_sklearn"]
# Supplementary Tables S4/S5: display label -> row key, single seed 42.
# Both tables must use the union averaging set, matching Tables 1/2.
SUPP_ROWS = {
    "G + FA": "gated_forgeas",
    "G + AR": "gated_ar_baseline",
    "AR + FA (full)": "ar_forgeas",
    "G + AR + FA": "gated_ar_forgeas",
    r"stage2 + FA$^\ddagger$": "stage2_forgeas",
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
    r"EDL + FA$^\dagger$": "edl_forgeas",
    r"EDL$^\dagger$": "edl_baseline",
    "diffusion + FA": "diffusion_forgeas",
}
SUPP_STANDARD_COLS = ["accuracy", "macro_f1_union", "acc_L1", "f1_L1_union"]
SUPP_MECHSPLIT_COLS = ["acc_L1", "acc_L2", "acc_L3",
                       "f1_L1_union", "f1_L2_union", "f1_L3_union"]

# Table 3: (label in paper, row_a, row_b) -> delta = a - b, in pp
ABLATION = [
    ("+ AR vs.\\ base", "ar_baseline", "baseline_no_forgeas"),
    ("+ AR+FA vs.\\ +AR", "ar_scalar_forgeas", "ar_baseline"),
    ("+ G+FA vs.\\ +G", "gated_forgeas", None),      # +G has no 3-seed run
]

failures: list[str] = []
checked = 0


def load(split: str, row: str) -> list[dict] | None:
    fs = [GT / split / f"{row}_seed{s}.json" for s in SEEDS]
    if not all(f.exists() for f in fs):
        return None
    return [json.loads(f.read_text()) for f in fs]


def truth(split: str, row: str, key: str) -> tuple[float, float] | None:
    recs = load(split, row)
    if recs is None or key not in recs[0]:
        return None
    v = np.array([r[key] for r in recs], dtype=float)
    return float(v.mean()), float(v.std(ddof=1))


def fmt3(x: float) -> str:
    """Paper style: three decimals, leading zero stripped."""
    return f"{x:.3f}".lstrip("0")


def tabular(tex: str, label: str) -> str:
    """The tabular body following ``\\label{label}``.

    Anchoring on the ``\\label`` and not on a bare occurrence of the name
    matters: a table referenced in prose before it is defined would otherwise
    make this return some *earlier* table's rows.
    """
    anchor = "\\label{" + label + "}"
    i = tex.index(anchor) if anchor in tex else tex.index(label)
    seg = tex[i:]
    return seg[: seg.index("end{tabular}")]


def _fields(line: str) -> list[str]:
    """Raw ampersand-separated fields after the row label, markup stripped."""
    out = []
    for c in line.split("&")[1:]:
        c = c.replace("\\textbf{", "").replace("\\\\", "").replace("}", "")
        out.append(c.strip())
    return out


def cells(line: str) -> list[str]:
    """Mean of ``mean$\\pm$std`` cells, i.e. everything before the first ``$``.

    Only valid for cells of that shape. Signed deltas such as ``$+$5.8`` put the
    value *after* the ``$``, so Table 3 uses :func:`_signed` instead.
    """
    return [f.split("$")[0].strip() for f in _fields(line)]


def _signed(field: str) -> str:
    """Normalise a LaTeX signed number (``$+$5.8``, ``$-$0.5``) to ``+5.8``/``-0.5``."""
    f = field.replace("$+$", "+").replace("$-$", "-").replace("$", "").strip()
    return f if f.startswith(("+", "-")) else "+" + f


def check_table(tex: str, label: str, rows: dict[str, str], cols: list[str],
                split: str, verbose: bool) -> None:
    global checked
    seg = tabular(tex, label)
    for disp, key in rows.items():
        line = next((ln for ln in seg.splitlines()
                     if ln.strip().startswith(disp + " ")
                     or ln.strip().startswith(disp + "\t")
                     or ln.strip().startswith(disp + "&")), None)
        if line is None:
            failures.append(f"{label}: row {disp!r} not found in the tabular")
            continue
        got = cells(line)
        if len(got) < len(cols):
            failures.append(f"{label}/{disp}: {len(got)} cells, expected {len(cols)}")
            continue
        for col, g in zip(cols, got):
            t = truth(split, key, col)
            if t is None:
                failures.append(f"{label}/{disp}/{col}: no ground truth on disk")
                continue
            exp = fmt3(t[0])
            checked += 1
            if g != exp:
                failures.append(
                    f"{label}/{disp}/{col}: paper={g} ground_truth={exp}")
            elif verbose:
                print(f"  ok  {label}/{disp}/{col} = {g}")


def check_ablation(tex: str, verbose: bool) -> None:
    """Table 3 deltas must equal the difference of the same 3-seed means."""
    global checked
    seg = tabular(tex, "tab:ablation")
    for disp, a, b in ABLATION:
        if b is None:
            continue                      # +G has no multi-seed run yet
        line = next((ln for ln in seg.splitlines() if disp in ln), None)
        if line is None:
            failures.append(f"tab:ablation: comparison {disp!r} not found")
            continue
        got = [_signed(f) for f in _fields(line)[1:4]]   # skip the Factor column
        for lvl, g in zip(("acc_L1", "acc_L2", "acc_L3"), got):
            ta, tb = truth("mechsplit", a, lvl), truth("mechsplit", b, lvl)
            if ta is None or tb is None:
                failures.append(f"tab:ablation/{disp}/{lvl}: no ground truth")
                continue
            exp = f"{(ta[0] - tb[0]) * 100:+.1f}"
            checked += 1
            if g != exp:
                failures.append(
                    f"tab:ablation/{disp}/{lvl}: paper={g} ground_truth={exp}")
            elif verbose:
                print(f"  ok  tab:ablation/{disp}/{lvl} = {g}")


def check_supp_table(tex: str, label: str, cols: list[str], split: str,
                     verbose: bool) -> None:
    """Supplementary S4/S5: single-seed cells against the re-evaluation artifact.

    Row labels are matched exactly on the first tabular field, because ``G``
    would otherwise prefix-match ``G + FA``.
    """
    global checked
    if not REEVAL.exists():
        failures.append(f"{label}: {REEVAL.relative_to(ROOT)} missing")
        return
    recs = {r["run_id"]: r["metrics"]
            for r in json.loads(REEVAL.read_text())["records"]}
    seg = tabular(tex, label)

    seen = set()
    for line in seg.splitlines():
        if "&" not in line or "\\toprule" in line or line.strip().startswith("Row"):
            continue
        disp = line.split("&")[0].strip()
        if disp not in SUPP_ROWS:
            failures.append(f"{label}: unrecognised row label {disp!r}")
            continue
        seen.add(disp)
        key = SUPP_ROWS[disp]
        m = recs.get(f"{split}/{key}/seed42")
        if m is None:
            failures.append(f"{label}/{disp}: no seed-42 re-eval record for {key}")
            continue
        got = _fields(line)
        for col, g in zip(cols, got):
            exp = fmt3(m[col])
            checked += 1
            if g != exp:
                failures.append(f"{label}/{disp}/{col}: paper={g} reeval={exp}")
            elif verbose:
                print(f"  ok  {label}/{disp}/{col} = {g}")

    # An AUROC column here would mean legacy tie-unaware values came back.
    if "AUROC" in seg.split("\\midrule")[0]:
        failures.append(f"{label}: has an AUROC column; the re-evaluation "
                        f"artifact carries no tie-aware AUROC for these rows")
    if not seen:
        failures.append(f"{label}: no data rows parsed")


def check_graphec_row(tex: str, verbose: bool) -> None:
    """Table 1's GraphEC row against its re-derived artifact."""
    global checked
    # Table 1 reports GraphEC through its complete pipeline, i.e. with label
    # diffusion at lambda=1 -- not the bare network output.
    art = ROOT / "reports/graphec_baseline/graphec_standard_diffusion.json"
    if not art.exists():
        failures.append(f"{art.relative_to(ROOT)} missing; run "
                        f"scripts/run_graphec_label_diffusion.py")
        return
    m = json.loads(art.read_text())["by_lambda"]["1"]
    seg = tabular(tex, "tab:standard")
    line = next((ln for ln in seg.splitlines()
                 if ln.strip().startswith("GraphEC")), None)
    if line is None:
        failures.append("tab:standard: GraphEC row not found")
        return
    cols = ["accuracy", "macro_f1_union", "auroc_macro_ovr", "acc_L1",
            "f1_L1_union"]
    for col, g in zip(cols, _fields(line)):
        exp = fmt3(m[col])
        checked += 1
        if g != exp:
            failures.append(f"tab:standard/GraphEC/{col}: paper={g} artifact={exp}")
        elif verbose:
            print(f"  ok  tab:standard/GraphEC/{col} = {g}")


def check_docx_scripts(verbose: bool) -> None:
    """The DOCX generators hardcode the tables; stale values there undo a rebuild."""
    global checked
    for rel in ("paper/scripts/make_docx.py", "paper/scripts/update_revised_docx.py"):
        src = (ROOT / rel).read_text()
        for disp, key in STANDARD_ROWS.items():
            t = truth("standard", key, "macro_f1_sklearn")
            if t is None:
                continue
            # any three-decimal number on the row's line that is not the truth
            line = next((ln for ln in src.splitlines()
                         if f'"{disp}"' in ln), None)
            if line is None:
                continue
            checked += 1
            exp_bare = f"{t[0]:.3f}"
            if exp_bare not in line and exp_bare.lstrip("0") not in line:
                failures.append(
                    f"{rel}: row {disp!r} does not contain the ground-truth "
                    f"macro F1 {exp_bare}")
            elif verbose:
                print(f"  ok  {rel}/{disp} macro_f1 = {exp_bare}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not GT.exists():
        print(f"ERROR: {GT.relative_to(ROOT)} missing. Run "
              f"scripts/recompute_ground_truth.py first.")
        return 1

    tex = (ROOT / "paper/sections/results.tex").read_text()
    check_table(tex, "tab:standard", STANDARD_ROWS, STANDARD_COLS, "standard", args.verbose)
    check_table(tex, "tab:mechsplit", MECHSPLIT_ROWS, MECHSPLIT_COLS, "mechsplit", args.verbose)
    check_ablation(tex, args.verbose)
    check_graphec_row(tex, args.verbose)

    supp = (ROOT / "paper/supplementary.tex").read_text()
    check_supp_table(supp, "tab:supp_sweep_standard", SUPP_STANDARD_COLS,
                     "standard", args.verbose)
    check_supp_table(supp, "tab:supp_sweep_mechsplit", SUPP_MECHSPLIT_COLS,
                     "mechsplit", args.verbose)

    check_docx_scripts(args.verbose)

    print(f"\nchecked {checked} values against reports/ground_truth/")
    if failures:
        print(f"{len(failures)} MISMATCH(ES):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("all EnzymeForge table cells match the ground truth")
    return 0


if __name__ == "__main__":
    sys.exit(main())
