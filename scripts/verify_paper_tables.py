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
* the CLEAN and GraphEC rows of Tables 1 and 2, against
  reports/clean_baseline/ and reports/graphec_baseline/. Baseline cells were
  once exempted as "someone else's artifact", but every claim in the paper is
  stated as a margin over these rows, so a stale baseline cell misstates a
  result exactly as effectively as a stale EF one.
* the structured abstract's numbers, against the same ground truth as the
  tables, plus a canary on the sentence that disclaims an in-distribution
  advantage over CLEAN. The abstract asserted a +2.1/+2.2/+2.4 pp win on the
  standard split while the body it summarised reported those margins as not
  significant and explicitly declined the claim; nothing caught it, because
  every check here used to be table-shaped.
* every p-value and delta range quoted in prose, against
  reports/significance/mcnemar.json -- including a guard that the file actually
  contains the MechSplit split, which it did not while four sections quoted
  numbers from it.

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


CLEAN_STD = ROOT / "reports/clean_baseline/clean_standard_trained_results.json"
CLEAN_MS = ROOT / "reports/clean_baseline/clean_mechsplit_trained_results.json"
MCNEMAR = ROOT / "reports/significance/mcnemar.json"
ABSTRACT = ROOT / "paper/main.tex"


def check_clean_rows(tex: str, verbose: bool) -> None:
    """CLEAN's rows too.

    The baseline's cells went unchecked for a while on the reasoning that they
    are someone else's artifact. But CLEAN is the comparison the paper's claims
    are stated against, so a stale CLEAN cell misstates a margin just as
    effectively as a stale EF one -- and it is the *baseline* row that a reader
    checks last.
    """
    global checked
    for art, label, cols in (
        (CLEAN_STD, "tab:standard",
         ["accuracy", "macro_f1", None, "acc_L1", "f1_L1"]),
        (CLEAN_MS, "tab:mechsplit",
         ["acc_L1", "acc_L2", "acc_L3", "f1_L1", "f1_L2", "f1_L3"]),
    ):
        if not art.exists():
            failures.append(f"{art.relative_to(ROOT)} missing")
            continue
        m = json.loads(art.read_text())
        seg = tabular(tex, label)
        line = next((ln for ln in seg.splitlines()
                     if ln.strip().startswith("CLEAN")), None)
        if line is None:
            failures.append(f"{label}: CLEAN row not found")
            continue
        for col, g in zip(cols, _fields(line)):
            if col is None:          # AUROC is reported as "---" for CLEAN
                continue
            exp = fmt3(m[col])
            checked += 1
            if g != exp:
                failures.append(f"{label}/CLEAN/{col}: paper={g} artifact={exp}")
            elif verbose:
                print(f"  ok  {label}/CLEAN/{col} = {g}")


def _mcnemar() -> dict | None:
    if not MCNEMAR.exists():
        failures.append(f"{MCNEMAR.relative_to(ROOT)} missing; run "
                        f"scripts/significance_tests.py --split both")
        return None
    return json.loads(MCNEMAR.read_text())


def _vs_clean(mc: dict, split: str, row: str, levels: tuple[str, ...]
              ) -> tuple[float, float, float]:
    """(worst Holm p, min delta pp, max delta pp) for ``row`` vs CLEAN."""
    rs = [r for r in mc[split]
          if {r["a"], r["b"]} == {row, "clean"} and r["level"] in levels]
    ps = [r["p_holm"] for r in rs]
    ds = [r["delta_pp"] if r["a"] == row else -r["delta_pp"] for r in rs]
    return max(ps), min(ds), max(ds)


def _flat(txt: str) -> str:
    """Collapse whitespace, so a phrase that LaTeX wrapped across two source
    lines still matches. Without this every prose check silently depends on
    where the line breaks fall."""
    return " ".join(txt.split())


def _sci(x: float) -> str:
    """LaTeX ``1.8\\times10^{-9}`` for 1.76e-9, as the paper writes it."""
    exp = int(np.floor(np.log10(x)))
    return f"{x / 10 ** exp:.1f}" + r"\times10^{" + str(exp) + "}"


def check_significance_prose(results: str, main: str, verbose: bool) -> None:
    """Every p-value and delta range quoted in prose, against mcnemar.json.

    These live in sentences rather than table cells, which is exactly why they
    need checking: the MechSplit half of mcnemar.json was absent from the repo
    while four sections quoted numbers from it.
    """
    global checked
    mc = _mcnemar()
    if mc is None:
        return
    results, main = _flat(results), _flat(main)
    if "mechsplit" not in mc:
        failures.append("mcnemar.json has no 'mechsplit' split; the MechSplit "
                        "significance claims in results.tex are unbacked. Run "
                        "scripts/significance_tests.py --split both")
        return

    # MechSplit: the two consistent-win claims, in results.tex and the abstract.
    for row, levels in (("ar_scalar_forgeas", ("acc_L1", "acc_L2")),
                        ("ar_baseline", ("acc_L2", "acc_L3"))):
        worst, lo, hi = _vs_clean(mc, "mechsplit", row, levels)
        for tag, txt in (("results.tex", results), ("abstract", main)):
            if row == "ar_baseline" and tag == "abstract":
                continue                 # abstract quotes only the best variant
            checked += 1
            if _sci(worst) not in txt:
                failures.append(f"{tag}: worst Holm p for {row} vs CLEAN at "
                                f"{'/'.join(levels)} is {_sci(worst)} "
                                f"({worst:.2e}); not found in the text")
            elif verbose:
                print(f"  ok  {tag} worst p {row} = {_sci(worst)}")
        checked += 1
        rng = f"${{+}}{lo:.1f}$ to ${{+}}{hi:.1f}$".replace("${+}", "$+$")
        alt = f"$+${lo:.1f} to $+${hi:.1f}"
        if alt not in results and rng not in results:
            failures.append(f"results.tex: delta range for {row} vs CLEAN at "
                            f"{'/'.join(levels)} is {alt}; not found")
        elif verbose:
            print(f"  ok  results.tex delta range {row} = {alt}")

    # Standard split: the claim is that NOTHING separates EF from CLEAN.
    ef_rows = {r["a"] for r in mc["standard"]} | {r["b"] for r in mc["standard"]}
    ef_rows -= {"clean", "graphec"}
    sig = n = 0
    smallest = 1.0
    for lvl in ("accuracy", "acc_L1"):
        for row in ef_rows:
            rs = [r for r in mc["standard"]
                  if {r["a"], r["b"]} == {row, "clean"} and r["level"] == lvl]
            n += len(rs)
            sig += sum(1 for r in rs if r["p_holm"] < 0.05)
            smallest = min([smallest] + [r["p_holm"] for r in rs])
    per_level = n // 2
    checked += 2
    if sig != 0:
        failures.append(f"standard split: {sig} EF-vs-CLEAN comparisons ARE "
                        f"significant; the paper says none are")
    if f"0 of {per_level}" not in results:
        failures.append(f"results.tex: should say '0 of {per_level}' "
                        f"seed-runs; not found")
    elif verbose:
        print(f"  ok  results.tex '0 of {per_level}'")
    checked += 1
    if f"{smallest:.2f}" not in results or f"{smallest:.2f}" not in main:
        failures.append(f"smallest Holm-corrected p is {smallest:.2f}; not "
                        f"quoted in both results.tex and the abstract")
    elif verbose:
        print(f"  ok  smallest p = {smallest:.2f}")


def check_abstract(verbose: bool) -> None:
    """The abstract's numbers, against the same ground truth as the tables.

    The abstract claimed EF exceeded CLEAN by +2.1/+2.2/+2.4 pp on the standard
    split while the body it summarised said the difference was not significant
    and explicitly declined the claim. Nothing caught it, because the abstract
    is prose and every check here was table-shaped.
    """
    global checked
    src = ABSTRACT.read_text()
    i = src.index("Structured Abstract") if "Structured Abstract" in src else 0
    abstract = src[i:src.index("Main text")] if "Main text" in src else src[i:]
    abstract = _flat(abstract)

    want = [("standard", "gated_ar_forgeas", "accuracy"),
            ("standard", "gated_ar_forgeas", "acc_L1"),
            ("standard", "gated_ar_forgeas", "f1_L1_sklearn"),
            ("standard", "gated_ar_forgeas", "macro_f1_sklearn"),
            ("mechsplit", "ar_scalar_forgeas", "acc_L1"),
            ("mechsplit", "ar_scalar_forgeas", "f1_L1_sklearn")]
    for split, row, col in want:
        t = truth(split, row, col)
        if t is None:
            failures.append(f"abstract/{split}/{row}/{col}: no ground truth")
            continue
        exp = fmt3(t[0])
        checked += 1
        if exp not in abstract:
            failures.append(f"abstract: {split} {row} {col} = {exp} not quoted")
        elif verbose:
            print(f"  ok  abstract {split}/{row}/{col} = {exp}")

    for art, cols in ((CLEAN_STD, ("accuracy", "acc_L1", "macro_f1")),
                      (CLEAN_MS, ("acc_L1",))):
        m = json.loads(art.read_text())
        for col in cols:
            exp = fmt3(m[col])
            checked += 1
            if exp not in abstract:
                failures.append(f"abstract: CLEAN {col} = {exp} not quoted")
            elif verbose:
                print(f"  ok  abstract CLEAN/{col} = {exp}")

    # CLEAN's MechSplit collapse, the paper's headline motivation.
    drop = (json.loads(CLEAN_STD.read_text())["acc_L1"]
            - json.loads(CLEAN_MS.read_text())["acc_L1"]) * 100
    checked += 1
    if f"{drop:.1f}" not in abstract:
        failures.append(f"abstract: CLEAN's MechSplit drop is {drop:.1f} pp; "
                        f"not quoted")
    elif verbose:
        print(f"  ok  abstract CLEAN drop = {drop:.1f} pp")

    # Canary: the withdrawal of the standard-split claim must survive edits.
    checked += 1
    if "no in-distribution advantage" not in abstract:
        failures.append("abstract: the standard-split margins are not "
                        "significant, so the abstract must still disclaim an "
                        "in-distribution advantage; that sentence is gone")
    elif verbose:
        print("  ok  abstract still disclaims an in-distribution advantage")


CONVERGENT = ROOT / "reports/convergent_controlled/summary.json"

# EF's training-set size per split, from the sweep's own metrics.json, and
# CLEAN's from the CSV its training run actually wrote.
EF_TRAIN_METRICS = {
    "standard": ROOT / "reports/ablation_sweep_standard/gated_ar_forgeas/metrics.json",
    "mechsplit": ROOT / "reports/ablation_sweep_mechsplit/ar_scalar_forgeas/metrics.json",
}
CLEAN_TRAIN_LOGS = {
    "standard": (ROOT / "logs/clean_standard_train.log", "standard_train.csv"),
    "mechsplit": (ROOT / "logs/clean_mechsplit_train.log", "mechsplit_train.csv"),
}


def check_training_sizes(methods: str, results: str, verbose: bool) -> None:
    """The training-set sizes, against the runs that produced them.

    The paper asserted CLEAN was "retrained on the same 67K proteins". It was
    not: 67K is EF's training count, and CLEAN trained on the full partition
    because its recipe holds out no validation set. The claim of parity was
    false in EF's disfavour, and it survived because both numbers were prose.
    """
    global checked
    body = _flat(methods + " " + results)
    for split, path in EF_TRAIN_METRICS.items():
        if not path.exists():
            failures.append(f"{path.relative_to(ROOT)} missing")
            continue
        n_ef = json.loads(path.read_text())["num_train_records"]
        log, csv_name = CLEAN_TRAIN_LOGS[split]
        if not log.exists():
            failures.append(f"{log.relative_to(ROOT)} missing")
            continue
        m = re.search(rf"Wrote (\d+) entries to \S*{re.escape(csv_name)}",
                      log.read_text())
        if not m:
            failures.append(f"{log.name}: no 'Wrote N entries to {csv_name}' line")
            continue
        n_clean = int(m.group(1))
        for n, who in ((n_ef, f"EF {split}"), (n_clean, f"CLEAN {split}")):
            checked += 1
            latex = f"{n:,}".replace(",", "{,}")
            if latex not in body:
                failures.append(f"{who} trained on {latex} records; not quoted "
                                f"in methods or results")
            elif verbose:
                print(f"  ok  {who} train size = {latex}")
        # Parity must not be claimed while the counts differ.
        checked += 1
        if n_ef != n_clean and "same 67K proteins" in body:
            failures.append(f"{split}: paper claims EF and CLEAN share a "
                            f"training set, but they are {n_ef} vs {n_clean}")
        elif verbose:
            print(f"  ok  {split}: no false parity claim")

    # How many configurations the sweep actually produced results for. This is
    # the denominator of the best-of-N selection the paper discloses, so it has
    # to come from the runs rather than from memory. Rows whose metrics.json is
    # empty never yielded an evaluation and do not count.
    for split in ("standard", "mechsplit"):
        d = ROOT / f"reports/ablation_sweep_{split}"
        n = sum(1 for p in sorted(d.glob("*/metrics.json"))
                if json.loads(p.read_text()))
        checked += 1
        if str(n) not in body:
            failures.append(f"{split}: the sweep evaluated {n} configurations; "
                            f"that count is not stated where the selection is "
                            f"disclosed")
        elif verbose:
            print(f"  ok  {split} sweep breadth = {n} configurations")


def check_convergent(results: str, supp: str, main: str, intro: str,
                     verbose: bool) -> None:
    """The ForgeAS-embedding screen, quoted in four sections.

    This claim previously appeared in the abstract, introduction, results and
    supplementary with no script and no artifact behind it in the repository,
    and the value it quoted (AUROC 0.256) was the complement of the measured
    one. It is checked here because a number carried across four sections by
    hand is exactly the kind that drifts.
    """
    global checked
    if not CONVERGENT.exists():
        failures.append(f"{CONVERGENT.relative_to(ROOT)} missing; run "
                        f"scripts/analysis_convergent_controlled.py")
        return
    art = json.loads(CONVERGENT.read_text())
    unmatched = next(r for r in art["results"]
                     if r["comparison"] == "unmatched background")
    bands = {b["band"]: b for b in art["stratified_by_identity"]}

    body = _flat(results + " " + supp + " " + main + " " + intro)
    quoted = [
        (f"{unmatched['auroc']:.3f}", "overall AUROC"),
        (f"{unmatched['n_same_ec']:,}".replace(",", "{,}"), "same-EC pair count"),
        (f"{bands['0.00-0.05']['auroc']:.3f}", "AUROC in the 0-5% identity band"),
        (f"{unmatched['frac_background_above_0.98'] * 100:.0f}\\%",
         "fraction of different-EC pairs above cosine 0.98"),
    ]
    for val, what in quoted:
        checked += 1
        if val not in body:
            failures.append(f"convergent screen: {what} is {val} in "
                            f"{CONVERGENT.name}; not quoted in the paper")
        elif verbose:
            print(f"  ok  convergent {what} = {val}")

    # The withdrawn claim must not come back: cosine >0.98 cannot be presented
    # as evidence of shared catalysis while a third of the background clears it.
    checked += 1
    if unmatched["frac_background_above_0.98"] > 0.1 and \
            "recovers convergent evolution" in body:
        failures.append("convergent screen: the paper asserts ForgeAS recovers "
                        "convergent evolution, but the background clears the "
                        "same threshold "
                        f"{unmatched['frac_background_above_0.98']:.1%} of the time")
    elif verbose:
        print("  ok  no revived convergent-evolution claim")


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
    check_clean_rows(tex, args.verbose)
    check_abstract(args.verbose)
    check_significance_prose(tex, ABSTRACT.read_text(), args.verbose)

    supp = (ROOT / "paper/supplementary.tex").read_text()
    check_supp_table(supp, "tab:supp_sweep_standard", SUPP_STANDARD_COLS,
                     "standard", args.verbose)
    check_supp_table(supp, "tab:supp_sweep_mechsplit", SUPP_MECHSPLIT_COLS,
                     "mechsplit", args.verbose)

    check_convergent(tex, supp, ABSTRACT.read_text(),
                     (ROOT / "paper/sections/introduction.tex").read_text(),
                     args.verbose)
    check_training_sizes((ROOT / "paper/sections/methods.tex").read_text(),
                         tex, args.verbose)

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
