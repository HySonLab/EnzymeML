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

* Table S10 (tab:supp_provenance) all 40 cells, against
  reports/test_subset_sensitivity/. This is the largest numeric block round 3
  added and its pooled column is asserted to reproduce main-text Table 1
  exactly, so drift here silently contradicts Table 1.
* Section S8's epoch-budget claims, against each run's own config.json and
  epoch_history.json. The paper asserted a single 30/5 budget for all non-AR
  rows while six runs were at 50/5 and one at 60/5, and reported a run that
  trained 35 epochs as stopping at 5 -- that came from len(epoch_history.json),
  which is a truncated tail, not the epoch count.
* discussion.tex's gated-fusion margins and their pooled-SD interval. The file
  was not opened by this script at all until round 5, which is why a
  non-reproducing interval survived four audit rounds.
* Table S9 (tab:supp_homology) against reports/split_homology/
* Table S3's full-dataset cofactor coverage against all_cofactors.pkl, when
  that pickle is present locally
* every reports/ and scripts/ path the paper cites, against `git ls-files`.
  This asks a different question from the rest of the file: not "is the number
  right" but "can a reader obtain the evidence". Two cited artifacts were
  matched by ignore rules and would never have shipped, and no numeric check
  can see that. data/ is out of scope -- those are distributed by
  scripts/download_data.sh, not committed.

Exit code 0 if everything matches, 1 otherwise.

Which manuscript is checked:
  By default the submitted manuscript in paper_bmc/ (BMC Bioinformatics). There
  CLEAN is four training runs per split: its table rows are checked as mean and
  sample SD over reports/clean_baseline/ (first run) and
  reports/clean_baseline/retrains/ (seeds 1-3), and every comparison against
  CLEAN is checked against the interval tables in that retrains folder. With
  --paper paper the earlier layout in paper/ is checked instead, which reports
  the first CLEAN run alone.

  Two short lists near the top, BMC_ELSEWHERE and BMC_NOT_STATED, name the
  checks of the earlier layout whose number the BMC manuscript states in
  another part, or does not state at all. They are reported on every run, so
  nothing is dropped silently.

Usage:
    python scripts/verify_paper_tables.py                 # paper_bmc/
    python scripts/verify_paper_tables.py --verbose
    python scripts/verify_paper_tables.py --paper paper   # earlier layout
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import re
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _paper_dir() -> str:
    """Manuscript folder to check: --paper NAME on the command line, else paper_bmc."""
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--paper" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--paper="):
            return arg.split("=", 1)[1]
    return "paper_bmc"


PAPER_DIR = _paper_dir()


# True when the manuscript under check is the BMC layout (paper_bmc/): CLEAN is
# then four training runs per split, and text that the earlier layout kept in
# the Discussion sits in the Results.
BMC = PAPER_DIR != "paper"


def PAPER(rel: str) -> Path:
    """A file of the manuscript under check."""
    return ROOT / PAPER_DIR / rel


def _moved_from_methods() -> str:
    """Methods text the earlier layout moved out for its page budget (paper/ only)."""
    p = PAPER("revision_jbhi/moved_from_methods.tex")
    return p.read_text() if p.is_file() else ""


def _body_all() -> str:
    """Flattened text of every part of the manuscript under check."""
    parts = [PAPER("main.tex"), PAPER("supplementary.tex"), PAPER("technical_report.tex")]
    parts += sorted(PAPER("sections").glob("*.tex"))
    return _flat("\n".join(q.read_text() for q in parts if q.is_file()))


def _disc_text() -> str:
    """Discussion text for the prose checks. In the BMC layout the cofactor
    study, the AlphaFill analysis and the gated-fusion margins are reported in
    the Results, so both sections are searched."""
    d = PAPER("sections/discussion.tex").read_text()
    return d + "\n" + PAPER("sections/results.tex").read_text() if BMC else d


GT = ROOT / "reports/ground_truth"
EC_MAPPING = ROOT / "data/enzymeforge/processed/ec_mapping.pkl"
REEVAL = ROOT / "reports/reeval_conventions/summary.json"
SEEDS = (42, 43, 44)

# display label in the paper -> row key on disk
STANDARD_ROWS = {
    "EF baseline": "baseline_no_forgeas",
    "EF + AR": "ar_baseline",
    "EF + AR + FA(sc)": "ar_scalar_forgeas",
    "EF + G": "gated_baseline",
    "EF + G + FA": "gated_forgeas",
    "EF + G + AR": "gated_ar_baseline",
    "EF + G + AR + FA": "gated_ar_forgeas",
}
MECHSPLIT_ROWS = {
    "EF baseline": "baseline_no_forgeas",
    "EF + AR": "ar_baseline",
    "EF + AR + FA(sc)": "ar_scalar_forgeas",
    "EF + G": "gated_baseline",
    "EF + G + FA": "gated_forgeas",
    "EF + G + AR": "gated_ar_baseline",
    "EF + G + AR + FA": "gated_ar_forgeas",
}
# rows that only the BMC layout (paper_bmc/, v23 on) carries
_BMC_ONLY_ROWS = {("tab:standard", "EF + AR"), ("tab:standard", "EF + AR + FA(sc)"), ("tab:standard", "EF + G"),
                  ("tab:mechsplit", "EF + G"), ("tab:mechsplit", "EF + G + AR"), ("tab:mechsplit", "EF + G + AR + FA")}
if not BMC:                               # the earlier layout (paper/) tabulates fewer configurations
    for _lab, _d in _BMC_ONLY_ROWS:
        (STANDARD_ROWS if _lab == "tab:standard" else MECHSPLIT_ROWS).pop(_d, None)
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
# Checks whose EVIDENCE is untracked and so absent from a fresh clone.
# These are reported and counted, but they do not fail the run: a clone that
# has not downloaded the run artifacts must still be able to verify the 440+
# numbers that ARE reachable. A skip means "not checked here", never "passed".
skipped: list[str] = []
# BMC layout only, and only for the checks named in BMC_ELSEWHERE and
# BMC_NOT_STATED below: numbers the BMC manuscript states in another part, and
# claims of the earlier layout that the BMC manuscript does not make.
relocated: list[str] = []
not_stated: list[str] = []
# (where, substring of the check's description). Each entry was confirmed by
# reading paper_bmc/ against paper/ when the BMC manuscript was prepared.
BMC_ELSEWHERE = (
    # in the technical report, not the Methods
    ("methods", "ESM-2 : ForgeAS-scalar norm ratio"),
)
BMC_NOT_STATED = (
    # Methods no longer restates these (the Seeds paragraph was shortened)
    ("methods", "standard error of the 3-run mean"),
    ("methods", "MechSplit margin over CLEAN"),
    ("methods", "largest sweep SD"),
    # stated once, in the Results; the Discussion and Results copies were removed
    ("discussion.tex", "AR vs matched"),
    ("discussion.tex", "gated effect in rerun pair"),
    ("discussion.tex", "matched AR margin in SE"),
    ("results.tex", "replicate difference"),
)
checked = 0
TRIVIAL_FLOOR = ROOT / "reports/trivial_floor/summary.json"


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


def check_trivial_floors(tex: str, verbose: bool) -> None:
    """tab:mechsplit's Modal-class row and the prose floors, against
    reports/trivial_floor/summary.json.

    The paper compared acc_L3 against a most-frequent-class predictor from the
    start but made no such comparison at L1 or L2 -- the two levels its claims
    actually rest on. At L2 that matters: retrained CLEAN's .202 sits below the
    .205 floor, so the margin there is measured against a baseline at the
    trivial floor. These three numbers are hand-copied into two places (the
    table row and the prose), which is exactly the shape that drifts.

    L3 has no committed evidence -- per_ec_breakdown carries L1/L2 only and
    ground_truth has no per-protein labels -- so it is DECLARED as a skip
    rather than silently passed.
    """
    global checked
    if not TRIVIAL_FLOOR.exists():
        failures.append(f"{TRIVIAL_FLOOR.relative_to(ROOT)} missing; run "
                        f"scripts/analysis_trivial_floor.py")
        return
    d = json.loads(TRIVIAL_FLOOR.read_text())
    flat = _flat(tex)

    try:
        seg = tabular(tex, "tab:mechsplit")
    except ValueError:
        failures.append("tab:mechsplit: tabular not found")
        return
    line = next((ln for ln in seg.splitlines()
                 if ln.strip().startswith("Modal class")), None)
    if line is None:
        failures.append("tab:mechsplit: 'Modal class' row not found; the "
                        "prose quotes trivial floors the table does not show")
        return
    got = cells(line)

    for i, lvl in enumerate(("L1", "L2", "L3")):
        blk = d.get(lvl) or {}
        floor = blk.get("floor_acc")
        shown = got[i] if i < len(got) else "?"

        if floor is None:
            skipped.append(
                f"{lvl} trivial floor is not derivable from committed "
                f"artifacts: reports/per_ec_breakdown/ carries L1-L2 supports "
                f"only and reports/ground_truth/ has no per-protein labels. "
                f"The {shown} in tab:mechsplit and in the results prose is an "
                f"inherited, unverified value. Fill the {lvl} block of "
                f"reports/trivial_floor/summary.json from the saved "
                f"per-protein MechSplit predictions to close this.")
            continue

        # 1. the report must agree with its own inputs
        exp_frac = blk["support"] / d["n_test"]
        checked += 1
        if abs(exp_frac - floor) > 5e-5:
            failures.append(f"trivial_floor/{lvl}: floor_acc {floor} != "
                            f"{blk['support']}/{d['n_test']} = {exp_frac:.4f}")
        elif verbose:
            print(f"  ok  trivial_floor/{lvl} = {blk['support']}/{d['n_test']}")

        # 2. the table cell
        exp_cell = fmt3(floor)
        checked += 1
        if i >= len(got):
            failures.append(f"tab:mechsplit/Modal class: only {len(got)} cells")
        elif shown != exp_cell:
            failures.append(f"tab:mechsplit/Modal class/{lvl}: "
                            f"paper={shown} report={exp_cell}")
        elif verbose:
            print(f"  ok  tab:mechsplit Modal class/{lvl} = {exp_cell}")

        # 3. the prose, which writes the leading zero
        exp_prose = f"{floor:.3f}"
        checked += 1
        if exp_prose not in flat:
            failures.append(f"results.tex: {lvl} trivial floor {exp_prose} is "
                            f"in the table but not quoted in the prose")
        elif verbose:
            print(f"  ok  results.tex {lvl} floor = {exp_prose}")


def check_table(tex: str, label: str, rows: dict[str, str], cols: list[str],
                split: str, verbose: bool) -> None:
    global checked
    seg = tabular(tex, label)
    for disp, key in rows.items():
        line = next((ln for ln in seg.splitlines()
                     if "&" in ln and ln.split("&")[0].strip() == disp), None)
        if line is None:
            failures.append(f"{label}: row {disp!r} not found in the tabular")
            continue
        got = cells(line)
        # the bold cell of each column must be the best of the rows checked here
        for j, col in enumerate(cols if BMC else []):
            means = {d: fmt3(truth(split, k, col)[0]) for d, k in rows.items() if truth(split, k, col)}
            is_bold = "\\textbf{" in line.split("&")[1:][j]
            checked += 1
            if is_bold != (means.get(disp) == max(means.values())):
                failures.append(f"{label}/{disp}/{col}: bold={is_bold}, but the best value of the "
                                f"column is {max(means.values())} and this row has {means.get(disp)}")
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
ABSTRACT = PAPER("main.tex")
CLEAN_RETRAINS = ROOT / "reports/clean_baseline/retrains"
CLEAN_RETRAIN_SEEDS = (1, 2, 3)


def clean_runs(split: str) -> list[dict]:
    """CLEAN's results on one split: the first run, then the seeded retrains.

    The earlier layout (paper/) reports the first run alone; the BMC layout
    reports the mean and sample SD over all four.
    """
    first = CLEAN_STD if split == "standard" else CLEAN_MS
    files = [first]
    if BMC:
        files += [CLEAN_RETRAINS / f"clean_{split}_seed{s_}_results.json"
                  for s_ in CLEAN_RETRAIN_SEEDS]
    return [json.loads(f.read_text()) for f in files]


def clean_mean(split: str, key: str) -> float:
    return float(np.mean([r[key] for r in clean_runs(split)]))


def clean_cell(split: str, key: str) -> str:
    """A CLEAN table cell as the manuscript under check prints it."""
    v = [r[key] for r in clean_runs(split)]
    if len(v) == 1:
        return fmt3(v[0])
    return fmt3(float(np.mean(v))) + "$\\pm$" + fmt3(float(np.std(v, ddof=1)))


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
        missing = [f for f in ([CLEAN_RETRAINS / f"clean_{'standard' if art == CLEAN_STD else 'mechsplit'}_seed{s_}_results.json"
                                for s_ in CLEAN_RETRAIN_SEEDS] if BMC else []) if not f.exists()]
        if missing:
            failures.append(f"{missing[0].relative_to(ROOT)} missing")
            continue
        split_ = "standard" if art == CLEAN_STD else "mechsplit"
        seg = tabular(tex, label)
        line = next((ln for ln in seg.splitlines()
                     if ln.strip().startswith("CLEAN")), None)
        if line is None:
            failures.append(f"{label}: CLEAN row not found")
            continue
        for col, g in zip(cols, _fields(line)):
            if col is None:          # AUROC is reported as "---" for CLEAN
                continue
            exp = clean_cell(split_, col)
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


CLUSTER_CI = ROOT / "reports/jbhi_revision/cluster_bootstrap_results.csv"
# Intervals quoted in the paper combine cluster sampling with run-to-run
# training variance (scripts/combined_interval.py); the cluster-only CSV above
# is kept for the sampling-only counts.
COMBINED_CI = ROOT / "reports/jbhi_revision/combined_interval_results.csv"
_NORMAL = ("delta_pp", "ci_normal_lo_pp", "ci_normal_hi_pp")
_NUMWORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
            8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


CLEAN4_CI = {"mechsplit": ROOT / "reports/clean_baseline/retrains/combined_interval_clean4_mechsplit.csv",
             "standard": ROOT / "reports/clean_baseline/retrains/combined_interval_clean4_standard.csv"}
KNN_CLEAN4 = ROOT / "reports/clean_baseline/retrains/knn_vs_clean4_mechsplit.csv"
HOMOLOGY_CLEAN4 = ROOT / "reports/clean_baseline/retrains/homology_matched_stratum_accuracy_clean4.csv"


def _combined_rows():
    """Every paired comparison. In the BMC layout the rows that involve CLEAN
    come from the tables computed with CLEAN as four runs."""
    import csv
    rows = list(csv.DictReader(COMBINED_CI.read_text().splitlines()))
    if not BMC:
        return rows
    new = {}
    for f in CLEAN4_CI.values():
        for r in csv.DictReader(f.read_text().splitlines()):
            new[(r["split"], r["level"], r["a"], r["b"])] = r
    out = []
    for r in rows:
        k = (r["split"], r["level"], r["a"], r["b"])
        if "clean" in (r["a"], r["b"]):
            if k not in new:
                raise SystemExit(f"no four-run CLEAN interval for {k}")
            out.append(new[k])
        else:
            out.append(r)
    return out


def _excl(r, lo, hi):
    return float(r[lo]) > 0 or float(r[hi]) < 0


def combined_counts():
    """(total, excl_cluster_only, excl_two_stage, excl_normal_combined)."""
    rows = _combined_rows()
    return (len(rows),
            sum(_excl(r, "ci_cluster_lo_pp", "ci_cluster_hi_pp") for r in rows),
            sum(_excl(r, "ci_boot2_lo_pp", "ci_boot2_hi_pp") for r in rows),
            sum(_excl(r, "ci_normal_lo_pp", "ci_normal_hi_pp") for r in rows))


def _sg(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.2f}"


def supp_cluster_table() -> str:
    """The MechSplit and standard-split contrast table of supplementary.tex, built from the combined CSV."""
    rows = _combined_rows()
    nm = {"baseline_no_forgeas": "EF base", "gated_baseline": "EF\\,+\\,G", "ar_baseline": "EF\\,+\\,AR",
          "ar_scalar_forgeas": "EF\\,+\\,AR\\,+\\,FA(sc)", "gated_forgeas": "EF\\,+\\,G\\,+\\,FA",
          "gated_ar_baseline": "EF\\,+\\,G\\,+\\,AR", "gated_ar_forgeas": "EF\\,+\\,G\\,+\\,AR\\,+\\,FA"}
    def get(L, a, b, split="mechsplit"):
        m = [r for r in rows if (r["split"], r["level"], r["a"], r["b"]) == (split, L, a, b)]
        assert len(m) == 1, (L, a, b)
        return m[0]
    def cell(r):
        s = f"{_sg(float(r['delta_pp']))} [{_sg(float(r['ci_normal_lo_pp']))}, {_sg(float(r['ci_normal_hi_pp']))}]"
        if not _excl(r, "ci_normal_lo_pp", "ci_normal_hi_pp"):
            return s
        dag = "" if (not BMC or _excl(r, "ci_boot2_lo_pp", "ci_boot2_hi_pp")) else "$^\\dagger$"
        return "\\textbf{" + s + "}" + dag
    def line(label, a, b, split="mechsplit"):
        return label + " & " + " & ".join(cell(get(L, a, b, split)) for L in ("acc_L1", "acc_L2", "acc_L3")) + " \\\\\n"
    body = "\\multicolumn{4}{l}{\\emph{MechSplit, EF minus CLEAN}} \\\\\n"
    for a in nm:
        body += line(nm[a], a, "clean")
    body += "\\midrule\n\\multicolumn{4}{l}{\\emph{MechSplit, component contrasts}} \\\\\n"
    for lab, a, b in (("AR head (AR $-$ base)", "ar_baseline", "baseline_no_forgeas"),
                      ("Gating (G $-$ base)", "gated_baseline", "baseline_no_forgeas"),
                      ("FA scalar on AR", "ar_scalar_forgeas", "ar_baseline"),
                      ("FA on gated", "gated_forgeas", "gated_baseline"),
                      ("Gating on AR", "gated_ar_baseline", "ar_baseline")):
        body += line(lab, a, b)
    body += "\\midrule\n\\multicolumn{4}{l}{\\emph{Standard split, EF minus CLEAN (203 target-EC classes)}} \\\\\n"
    for a in ("baseline_no_forgeas", "gated_baseline", "gated_forgeas",
              "gated_ar_baseline", "gated_ar_forgeas"):
        body += line(nm[a], a, "clean", "standard")
    bmc_legend = ("Intervals combine target-EC cluster resampling (10{,}000 resamples of the 222 MechSplit or "
                  "203 standard-split test classes) with run-to-run training variance. "
                  "Bold: interval excludes zero; $\\dagger$: the two-stage bootstrap interval includes zero, "
                  "so the difference is not counted as resolved. CLEAN is four runs per split. "
                  "No multiplicity correction. "
                  "Component contrasts from \\texttt{reports/jbhi\\_revision/combined\\_interval\\_results.csv}; "
                  "contrasts with CLEAN from "
                  "\\texttt{reports/clean\\_baseline/retrains/combined\\_interval\\_clean4\\_mechsplit.csv} and "
                  "\\texttt{reports/clean\\_baseline/retrains/combined\\_interval\\_clean4\\_standard.csv}.")
    if BMC:
        # v17: short title in the caption, legend below the table, as the main text's tables do.
        head = ("\\caption{Paired differences in percentage points, with 95\\% intervals}\n"
                "\\label{tab:supp_cluster}\n")
        tail = "\\bottomrule\n\\end{tabular}\n\\tabnote{" + bmc_legend + "}\n\\end{table}\n"
    else:
        head = ("\\caption{\\textbf{Paired differences in percentage points, with 95\\% intervals that combine "
                "target-EC cluster resampling (10{,}000 resamples of the 222 MechSplit or 203 standard-split "
                "test classes) with run-to-run training variance.} "
                "Bold: interval excludes zero. CLEAN has one run, so its own training variance is not "
                "represented. No multiplicity correction. Generated from "
                "\\texttt{reports/jbhi\\_revision/combined\\_interval\\_results.csv}.}\n"
                "\\label{tab:supp_cluster}\n")
        tail = "\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    open_tag = "\\begin{table}[H]" if BMC else "\\begin{table*}[t]"
    return (open_tag + "\n\\centering\\footnotesize\n" + head
            + "\\begin{tabular}{lccc}\n\\toprule\nComparison & acc$_{\\text{L1}}$ & acc$_{\\text{L2}}$ & "
              "acc$_{\\text{L3}}$ \\\\\n\\midrule\n"
            + body + tail)

# (split, level, a, b): every paired interval quoted in results.tex prose.
_COMPONENT_CLAIMS = [
    ("mechsplit", "acc_L2", "ar_baseline", "baseline_no_forgeas"),
    ("mechsplit", "acc_L1", "ar_baseline", "baseline_no_forgeas"),
    ("mechsplit", "acc_L2", "gated_baseline", "baseline_no_forgeas"),
    ("mechsplit", "acc_L1", "ar_scalar_forgeas", "ar_baseline"),
    ("mechsplit", "acc_L1", "gated_ar_baseline", "ar_baseline"),
]
_CLUSTER_CLAIMS = ([
    # BMC layout: CLEAN as four runs
    ("mechsplit", "acc_L1", "ar_scalar_forgeas", "clean"),
    ("mechsplit", "acc_L2", "ar_scalar_forgeas", "clean"),
    ("mechsplit", "acc_L2", "ar_baseline", "clean"),
    ("mechsplit", "acc_L2", "gated_ar_baseline", "clean"),
    ("mechsplit", "acc_L2", "gated_ar_forgeas", "clean"),
    ("mechsplit", "acc_L1", "ar_baseline", "clean"),
    ("mechsplit", "acc_L3", "gated_ar_baseline", "clean"),
    ("standard", "acc_L1", "gated_ar_forgeas", "clean"),
    ("standard", "acc_L3", "baseline_no_forgeas", "clean"),
] if BMC else [
    ("mechsplit", "acc_L1", "ar_scalar_forgeas", "clean"),
    ("mechsplit", "acc_L2", "ar_scalar_forgeas", "clean"),
    ("mechsplit", "acc_L3", "gated_ar_baseline", "clean"),
    ("mechsplit", "acc_L3", "gated_ar_forgeas", "clean"),
    ("standard", "acc_L1", "gated_ar_forgeas", "clean"),
    ("standard", "acc_L3", "baseline_no_forgeas", "clean"),
]) + _COMPONENT_CLAIMS


def check_resolved_standard(verbose: bool) -> None:
    """BMC layout: 'resolved' means that the combined interval and the two-stage
    bootstrap both exclude zero (Methods, 'Intervals'). The counts, the
    configurations named and the two-stage bounds quoted must follow from the
    interval files."""
    import csv
    if not BMC:
        return
    flat = lambda t: _flat(t).replace("$", "").replace("\\,", "")
    res, disc, con = (flat(PAPER(f"sections/{n}.tex").read_text()) for n in ("results", "discussion", "conclusions"))
    meth = flat(PAPER("sections/methods.tex").read_text())
    ab = flat(PAPER("main.tex").read_text())
    supp = flat(PAPER("supplementary.tex").read_text())
    rows = _combined_rows()
    N = lambda r: _excl(r, "ci_normal_lo_pp", "ci_normal_hi_pp")
    T = lambda r: _excl(r, "ci_boot2_lo_pp", "ci_boot2_hi_pp")
    both = [r for r in rows if N(r) and T(r)]
    only_first = [r for r in rows if N(r) and not T(r)]
    _slim_ok(not [r for r in rows if T(r) and not N(r)],
             "a two-stage interval excludes zero where the combined interval does not; the text assumes it never does",
             verbose, "every two-stage exclusion is also a combined-interval exclusion")
    _slim_ok("only when both intervals exclude zero" in meth,
             "methods.tex does not define 'resolved' as both intervals excluding zero", verbose,
             "methods.tex defines resolved as both intervals excluding zero")
    b = lambda x: f"{abs(float(x)):.2f}"
    for r in both + only_first:
        for txt, where in ((res, "results.tex"),):
            _slim_ok(f"{b(r['ci_boot2_lo_pp'])} to {'+' if r in only_first and float(r['ci_boot2_hi_pp']) > 0 and r['a'] == 'seq_only_ar' else ''}{b(r['ci_boot2_hi_pp'])}" in txt,
                     f"{where}: two-stage interval of {r['a']} vs {r['b']} {r['level']} "
                     f"({float(r['ci_boot2_lo_pp']):+.2f} to {float(r['ci_boot2_hi_pp']):+.2f}) not quoted", verbose,
                     f"{where} two-stage {r['a']} vs {r['b']} {r['level']}")
    for r in only_first:
        _slim_ok(f"-{b(r['ci_boot2_lo_pp'])} to +{b(r['ci_boot2_hi_pp'])}" in supp,
                 f"supplementary.tex: two-stage interval of the dropped comparison {r['a']} vs {r['b']} not quoted",
                 verbose, f"supplementary.tex two-stage {r['a']} vs {r['b']}")
    l1 = [r for r in both if r["b"] == "clean" and r["level"] == "acc_L1"]
    l2 = [r for r in both if r["b"] == "clean" and r["level"] == "acc_L2"]
    w = lambda k: _NUMWORD.get(k, str(k))
    _slim_ok(len(l1) == 1 and l1[0]["a"] == "ar_scalar_forgeas",
             "the configurations resolved against CLEAN at acc_L1 are no longer EF + AR + FA(sc) alone", verbose,
             "one configuration resolved against CLEAN at acc_L1")
    for txt, where, phrase in ((ab, "abstract", f"{w(len(l2))} configurations that share an autoregressive"),
                               (disc, "discussion.tex", f"and {w(len(l2))} configurations with the autoregressive head"),
                               (con, "conclusions.tex", f"and {w(len(l2))} at the second"),
                               (supp, "supplementary.tex", f"and {w(len(l2))} configurations with the AR head at acc"),
                               (res, "results.tex", f"{w(len(l2) - 1).capitalize()} further configurations with the AR head"),
                               (res, "results.tex", f"The {w(len(l1) + len(l2))} resolved margins"),
                               (disc, "discussion.tex", f"the two-stage bootstrap for {w(len(l1) + len(l2))} of them")):
        _slim_ok(phrase in txt, f"{where}: expected '{phrase}'", verbose, f"{where}: {phrase}")
    seq = [r for r in both if "seq_only_ar" in (r["a"], r["b"])]
    _slim_ok(not seq and "is not separable from any multimodal configuration it was compared with" in ab,
             "abstract: the sequence-only control is resolved against some configuration, or the sentence is missing",
             verbose, "abstract: sequence-only control resolved against no configuration")
    comp = [r for r in both if "clean" not in (r["a"], r["b"]) and "seq_only_ar" not in (r["a"], r["b"])]
    _slim_ok(len(comp) == 1 and (comp[0]["a"], comp[0]["b"], comp[0]["level"]) == ("ar_baseline", "baseline_no_forgeas", "acc_L2"),
             "the resolved component effects are no longer the AR head at acc_L2 alone", verbose,
             "one component effect resolved: AR head at acc_L2")
    # Table S6: dagger exactly where the first interval excludes zero and the two-stage does not
    sens = ROOT / "reports/forgeas_overlap/sensitivity.csv"
    if sens.exists():
        sgn = lambda x: f"{'+' if x >= 0 else '-'}{abs(x):.2f}"
        nres = {}
        for r in csv.DictReader(sens.open()):
            if r["subset"] not in ("all", "minus_L3_L4"):
                continue
            cell = f"{sgn(float(r['delta_pp']))} [{sgn(float(r['ci_normal_lo_pp']))}, {sgn(float(r['ci_normal_hi_pp']))}]"
            if cell not in supp:
                continue                                   # not one of the nine tabulated comparisons
            nres[r["subset"]] = nres.get(r["subset"], 0) + (N(r) and T(r))
            want = N(r) and not T(r)
            _slim_ok((cell + "^\\dagger" in supp) == want,
                     f"supplementary.tex Table S6: {r['a']} vs {r['b']} {r['level']} ({r['subset']}) "
                     f"{'needs' if want else 'must not carry'} a dagger", verbose,
                     f"Table S6 dagger {r['a']} vs {r['b']} {r['level']} ({r['subset']})")
        _slim_ok(f"{w(nres['minus_L3_L4'])} comparisons are resolved without the affected proteins" in supp
                 and f"against {w(nres['all'])} on all proteins" in supp,
                 f"supplementary.tex Section S12: expected {w(nres['minus_L3_L4'])} resolved without the affected "
                 f"proteins against {w(nres['all'])} on all", verbose, "Section S12 resolved counts")
    # third-level floor: which configurations are above it, and by how much
    floor = json.loads((ROOT / "reports/trivial_floor/summary.json").read_text())["L3"]["floor_acc"]
    above = {d: 100 * (truth("mechsplit", k, "acc_L3")[0] - floor) for d, k in MECHSPLIT_ROWS.items()
             if truth("mechsplit", k, "acc_L3")[0] > floor}
    _slim_ok(set(above) == {"EF + G + AR", "EF + G + AR + FA"} and
             f"exceed it by {above['EF + G + AR']:.1f} and {above['EF + G + AR + FA']:.1f}pp" in res,
             f"results.tex: configurations above the acc_L3 floor are {above}", verbose,
             "results.tex: two configurations above the acc_L3 floor, margins as stated")


def check_forgeas_overlap(verbose: bool) -> None:
    """BMC layout: the ForgeAS pretraining-overlap disclosure (Methods, Section S12).

    Class and test-protein counts come from reports/forgeas_pretraining_ec_overlap.json,
    the paired intervals from reports/forgeas_overlap/sensitivity.csv, and the pool
    sizes and subset accuracies from the two run logs beside it (the terminal output
    of the scripts that wrote those files; per-protein predictions are not committed).
    The ten-seed replicate of the headline configuration is the cofactor study's
    ``on`` arm.
    """
    import csv
    import re
    if not BMC:
        return
    d = ROOT / "reports/forgeas_overlap"
    need = [ROOT / "reports/forgeas_pretraining_ec_overlap.json", d / "sensitivity.csv",
            d / "overlap_counts.txt", d / "sensitivity_run.txt"]
    if not all(f.exists() for f in need):
        skipped.append("ForgeAS overlap (Section S12): reports/forgeas_overlap/ files not present")
        return
    plain = lambda t: _flat(t).replace("$", "").replace("\\,", "").replace("{,}", ",")
    supp = plain(PAPER("supplementary.tex").read_text())
    meth = plain(PAPER("sections/methods.tex").read_text())
    res = plain(PAPER("sections/results.tex").read_text())

    def need_in(txt, where, want, what):
        _slim_ok(want in txt, f"{where}: {what}: expected '{want}'", verbose, f"{where} {what} = {want}")

    ov = json.loads(need[0].read_text())
    n = {k: (len(ov[f"level{k}"]["unseen_in_training"]), len(ov[f"level{k}"]["also_in_forgeas_pool"]),
             len(ov[f"level{k}"]["test_ids_in_leaked_classes"])) for k in (1, 2, 3, 4)}
    union = len(set(ov["level3"]["test_ids_in_leaked_classes"]) | set(ov["level4"]["test_ids_in_leaked_classes"]))
    need_in(supp, "supplementary.tex", f"{n[2][0]} unseen second-level classes, {n[3][0]} unseen third-level classes "
            f"and {n[4][0]} unseen four-digit EC numbers", "classes unseen in MechSplit training")
    need_in(supp, "supplementary.tex", f"{n[2][1]}, {n[3][1]} and {n[4][1]} of these", "unseen classes present in the ForgeAS pool")
    need_in(supp, "supplementary.tex", f"{n[2][2]}, {n[3][2]} and {n[4][2]} test proteins", "test proteins in those classes")
    need_in(supp, "supplementary.tex", f"{union} test proteins are in an affected", "test proteins in an affected level-3 or level-4 class")
    need_in(meth, "methods.tex", f"{n[3][1]} of the {n[3][0]} third-level", "third-level classes seen only by ForgeAS")
    need_in(meth, "methods.tex", f"{n[4][1]} of the {n[4][0]} four-digit", "four-digit ECs seen only by ForgeAS")
    need_in(meth, "methods.tex", f"{union} test proteins ({100 * union / 6309:.1f}\\%)", "share of test proteins affected")
    _slim_ok(n[1][0] == 0, "overlap JSON lists an unseen first-level class but the text says none is affected",
             verbose, "no first-level class unseen in training")

    log = (d / "overlap_counts.txt").read_text()
    m = re.search(r"pool (\d+) \| in MechSplit training list: (\d+) \| not in it: (\d+)", log)
    pool, in_train, not_in = (int(x) for x in m.groups())
    pp = {int(k): int(v) for k, v in re.findall(r"level (\d): .*?\| pool proteins (\d+)", log)}
    for txt, where in ((supp, "supplementary.tex"), (meth, "methods.tex")):
        need_in(txt, where, f"{pool:,}", "ForgeAS pool size")
    need_in(supp, "supplementary.tex", f"{not_in:,} are not in MechSplit training", "pool proteins outside MechSplit training")
    need_in(supp, "supplementary.tex", f"({pp[2]}, {pp[3]} and {pp[4]} pool proteins)", "pool proteins in the unseen classes")
    need_in(meth, "methods.tex", f"{pp[3]} of its proteins", "pool proteins in unseen third-level classes")
    need_in(meth, "methods.tex", f"and {pp[4]} carry", "pool proteins with an unseen four-digit EC")

    sgn = lambda x: f"{'+' if x >= 0 else '-'}{abs(x):.2f}"
    rows = {(r["subset"], r["level"], r["a"], r["b"]): r for r in csv.DictReader((d / "sensitivity.csv").open())}
    for a, b, lvl in (("ar_scalar_forgeas", "clean", "acc_L1"), ("ar_scalar_forgeas", "clean", "acc_L2"),
                      ("ar_baseline", "clean", "acc_L1"), ("ar_baseline", "clean", "acc_L2"),
                      ("gated_ar_baseline", "clean", "acc_L2"), ("gated_ar_forgeas", "clean", "acc_L2"),
                      ("ar_baseline", "baseline_no_forgeas", "acc_L2"), ("ar_scalar_forgeas", "ar_baseline", "acc_L1"),
                      ("seq_only_ar", "ar_scalar_forgeas", "acc_L1")):
        for sub in ("all", "minus_L3_L4"):
            r = rows[(sub, lvl, a, b)]
            cell = (f"{sgn(float(r['delta_pp']))} [{sgn(float(r['ci_normal_lo_pp']))}, "
                    f"{sgn(float(r['ci_normal_hi_pp']))}]")
            need_in(supp, "supplementary.tex", cell, f"Table S6 {a} vs {b} {lvl} ({sub})")

    run = (d / "sensitivity_run.txt").read_text()
    acc = {}
    for row, lvl, o3, _o34, rest, _all in re.findall(
            r"^(\w+)\s+(acc_L\d)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", run, flags=re.M):
        acc[(row, lvl)] = (o3, rest)          # as printed: two decimals, no re-rounding
    for row in ("clean", "baseline_no_forgeas", "ar_baseline", "ar_scalar_forgeas", "gated_baseline",
                "gated_forgeas", "gated_ar_baseline", "gated_ar_forgeas", "seq_only_ar"):
        cells = [acc[(row, l)][0] for l in ("acc_L1", "acc_L2", "acc_L3")] + \
                [acc[(row, l)][1] for l in ("acc_L1", "acc_L2", "acc_L3")]
        need_in(supp, "supplementary.tex", "& " + " & ".join(cells) + " \\\\", f"Table S5 row {row}")

    on = [r for r in csv.DictReader((ROOT / "reports/cofactor_study/final/per_run.csv").open()) if r["arm"] == "on"]
    for lvl in ("acc_L1", "acc_L2", "acc_L3"):
        v = np.array([float(r[lvl]) for r in on])
        need_in(res, "results.tex", f"{v.mean():.3f}\\pm{v.std(ddof=1):.3f}", f"ten-seed replicate {lvl} ({len(v)} runs)")


def check_clean4_prose(results: str, verbose: bool) -> None:
    """BMC layout: every CLEAN figure quoted in prose, with CLEAN as four runs.

    Table cells and paired intervals are covered elsewhere. This covers the
    sentences: the two headline accuracies and the drop between them, the range
    across runs, CLEAN against the trivial floor, the statement that the
    t-based interval resolves the same comparisons, and the intervals quoted in
    the Discussion and Conclusions.
    """
    global checked
    import csv
    if not BMC:
        return
    res = _flat(results)
    disc = _flat(PAPER("sections/discussion.tex").read_text())
    con = _flat(PAPER("sections/conclusions.tex").read_text())
    std, ms = clean_mean("standard", "acc_L1"), clean_mean("mechsplit", "acc_L1")
    runs = [r["acc_L1"] for r in clean_runs("mechsplit")]
    auc = float(np.mean([r["clean_auc"] for r in clean_runs("mechsplit")]))
    for where, txt, want, what in (
            ("results.tex", res, f"{std:.3f}", "CLEAN standard-split acc_L1, four-run mean"),
            ("results.tex", res, f"{ms:.3f}", "CLEAN MechSplit acc_L1, four-run mean"),
            ("results.tex", res, f"{100 * (std - ms):.1f}", "CLEAN acc_L1 drop between splits"),
            ("results.tex", res, f"{min(runs):.3f}", "lowest CLEAN MechSplit acc_L1 run"),
            ("results.tex", res, f"{max(runs):.3f}", "highest CLEAN MechSplit acc_L1 run"),
            ("results.tex", res, f"{auc:.3f}", "CLEAN MechSplit AUC, four-run mean"),
            ("conclusions.tex", con, f"{std:.3f}", "CLEAN standard-split acc_L1, four-run mean"),
            ("conclusions.tex", con, f"{ms:.3f}", "CLEAN MechSplit acc_L1, four-run mean"),
            ("conclusions.tex", con, f"{100 * (max(runs) - min(runs)):.1f}", "range of CLEAN acc_L1 across runs"),
            ("discussion.tex", disc, f"{ms:.3f}", "CLEAN MechSplit acc_L1, four-run mean")):
        _require(where, txt, want, what, verbose)
    floor = json.loads(TRIVIAL_FLOOR.read_text())
    for lvl in ("L1", "L2"):
        gap = 100 * (clean_mean("mechsplit", f"acc_{lvl}") - floor[lvl]["floor_acc"])
        _require("results.tex", res, f"{abs(gap):.1f}", f"CLEAN against the {lvl} trivial floor", verbose)
    checked += 1
    if not (100 * (clean_mean("mechsplit", "acc_L2") - floor["L2"]["floor_acc"]) < 0):
        failures.append("results.tex says CLEAN falls below the L2 trivial floor; the four-run mean does not")
    rows = {(r["split"], r["level"], r["a"]): r for f in CLEAN4_CI.values()
            for r in csv.DictReader(f.read_text().splitlines())}
    for where, txt, key in (("discussion.tex", disc, ("mechsplit", "acc_L1", "ar_scalar_forgeas")),
                            ("discussion.tex", disc, ("mechsplit", "acc_L1", "baseline_no_forgeas")),
                            ("conclusions.tex", con, ("mechsplit", "acc_L1", "ar_scalar_forgeas"))):
        for k in _NORMAL:
            _require(where, txt, f"{abs(float(rows[key][k])):.2f}", f"{key[2]} vs CLEAN {k}", verbose)
    # "A t-based interval ... excludes zero for the same five comparisons."
    normal = {k for k, r in rows.items() if _excl(r, "ci_normal_lo_pp", "ci_normal_hi_pp")}
    tbased = {k for k, r in rows.items() if _excl(r, "ci_t_lo_pp", "ci_t_hi_pp")}
    checked += 1
    phrase = f"same {_NUMWORD.get(len(normal), len(normal))} comparisons"
    if normal != tbased or phrase not in res:
        failures.append(f"results.tex: the t-based interval resolves {len(tbased)} comparisons with CLEAN and the "
                        f"normal interval {len(normal)}; the text must say '{phrase}' and the two sets must agree")
    elif verbose:
        print(f"  ok  t-based and normal intervals resolve the {phrase}")
    # Homology re-weighting must have reproduced CLEAN's four-run means.
    hom = [r for r in csv.DictReader(HOMOLOGY_CLEAN4.open())
           if r["row"] == "clean" and r["level"] == "acc_L1" and r["group"] == "ALL"]
    for r in hom:
        checked += 1
        if abs(float(r["accuracy"]) - clean_mean(r["split"], "acc_L1")) > 5e-5:
            failures.append(f"homology re-weighting: CLEAN {r['split']} ALL accuracy {r['accuracy']} is not "
                            f"the four-run mean {clean_mean(r['split'], 'acc_L1'):.4f}")


def check_cluster_prose(results: str, verbose: bool) -> None:
    """Intervals quoted in results.tex (cluster sampling plus training variance), against the CSV.

    Replaces the McNemar/Holm prose guard. Each claim's delta and both
    interval endpoints must appear in the text by absolute value to two
    decimals (the sign is written as $+$/$-$ in the prose and is not parsed
    here, so a sign flip is not caught), and the cluster counts must match.
    """
    global checked
    import csv
    if not COMBINED_CI.exists():
        failures.append(f"{COMBINED_CI.relative_to(ROOT)} missing")
        return
    rows = _combined_rows()
    txt = _flat(results)
    for split, level, a, b in _CLUSTER_CLAIMS:
        r = [x for x in rows if (x["split"], x["level"], x["a"], x["b"])
             == (split, level, a, b)]
        checked += 1
        if len(r) != 1:
            failures.append(f"cluster CI row missing: {split}/{level}/{a}/{b}")
            continue
        r = r[0]
        for key in _NORMAL:
            v = f"{abs(float(r[key])):.2f}"
            if v not in txt:
                failures.append(f"results.tex: {split} {level} {a} vs {b}: "
                                f"{key}={r[key]} ({v}) not found in the text")
        if verbose:
            print(f"  ok  cluster CI {split}/{level}/{a} vs {b}")
    for split, n in (("mechsplit", "222"), ("standard", "203")):
        checked += 1
        counts = {x["n_clusters"] for x in rows if x["split"] == split}
        where_n = _flat(PAPER("sections/methods.tex").read_text()) if BMC else txt
        if counts != {n} or n not in where_n:
            failures.append(f"{split}: cluster count {sorted(counts)} vs "
                            f"text '{n}'")


SEQ_CSV = ROOT / "reports/jbhi_revision/seq_only_ar_per_seed.csv"
SEQ_CI = ROOT / "reports/jbhi_revision/seq_only_cluster_ci_4seeds.csv"
EXT_CI = ROOT / "reports/jbhi_revision/external_cluster_ci_results.csv"


def check_controls(results: str, verbose: bool) -> None:
    """Sequence-only row, kNN/BLAST rows and the Controls paragraph.

    Table cells come from seq_only_ar_per_seed.csv (mean and sample SD);
    quoted intervals come from the two CI CSVs, by absolute value.
    """
    global checked
    import csv
    import statistics
    for f in (SEQ_CSV, SEQ_CI, EXT_CI):
        if not f.exists():
            failures.append(f"{f.relative_to(ROOT)} missing")
            return
    txt = _flat(results)
    rows = list(csv.DictReader(SEQ_CSV.read_text().splitlines()))
    cells = []
    for k in ("acc_L1", "acc_L2", "acc_L3"):
        xs = [float(r[k]) for r in rows]
        cells.append(f"{statistics.mean(xs):.3f}"[1:] + "$\\pm$"
                     + f"{statistics.stdev(xs):.3f}"[1:])
    for c in cells:
        checked += 1
        if c not in txt:
            failures.append(f"results.tex: seq-only cell {c} not in Table 3")
    claims = [("acc_L1", "ar_baseline"), ("acc_L1", "ar_scalar_forgeas"),
              ("acc_L2", "ar_scalar_forgeas"), ("acc_L2", "baseline_no_forgeas")]
    for lv, ref in claims:
        r = [x for x in _combined_rows() if (x["split"], x["a"], x["level"], x["b"])
             == ("mechsplit", "seq_only_ar", lv, ref)][0]
        for key in _NORMAL:
            checked += 1
            if f"{abs(float(r[key])):.2f}" not in txt:
                failures.append(f"results.tex: seq-only {lv} vs {ref} {key}"
                                f"={r[key]} not found")
    if BMC:
        # kNN against CLEAN as four runs: all three levels are quoted.
        for r in csv.DictReader(KNN_CLEAN4.read_text().splitlines()):
            for key in _NORMAL:
                checked += 1
                if f"{abs(float(r[key])):.2f}" not in txt:
                    failures.append(f"results.tex: kNN {r['level']} vs clean (four runs) {key}"
                                    f"={r[key]} not found")
    for ref in (("baseline_no_forgeas", "ar_baseline") if BMC
                else ("clean", "baseline_no_forgeas", "ar_baseline")):
        r = [x for x in csv.DictReader(EXT_CI.read_text().splitlines())
             if x["method"] == "knn_esm2_k10" and x["level"] == "L1"
             and x["ref"] == ref][0]
        for key in ("delta_pp", "ci_lo", "ci_hi"):
            checked += 1
            if f"{abs(float(r[key])):.2f}" not in txt:
                failures.append(f"results.tex: kNN L1 vs {ref} {key}"
                                f"={r[key]} not found")
    if verbose:
        print("  ok  controls paragraph and Table 3 control rows")


def check_new_abstract(verbose: bool) -> None:
    """The J-BHI abstract: length, and each quoted number against its CSV.

    Cluster-interval figures are compared by absolute value; signs are not
    checked. Other quoted values (MechSplit size, homology shares) are checked
    elsewhere in the verifier against their own artifacts.
    """
    global checked
    import csv
    import re
    txt = ABSTRACT.read_text()
    m = re.search(r"% ABSTRACT-BEGIN(.*?)% ABSTRACT-END", txt, re.S)
    if not m:
        failures.append("main.tex: ABSTRACT-BEGIN/END markers missing")
        return
    ab = m.group(1).replace("{,}", ",").replace("\\%", "%")
    ab = re.sub(r"\\textbf\{Abstract---\}", "", ab)
    plain = re.sub(r"\$[^$]*\$", "N", ab)
    words = len(re.findall(r"\S+", re.sub(r"\\[a-z]+|[{}%]", " ", plain)))
    checked += 1
    limit = 350 if BMC else 250      # BMC Bioinformatics / IEEE J-BHI
    if words > limit:
        failures.append(f"abstract has {words} words (limit {limit})")
    rows = _combined_rows()
    def row(split, level, a, b):
        return [x for x in rows if (x["split"], x["level"], x["a"], x["b"])
                == (split, level, a, b)][0]
    flat = _flat(ab)
    for r in (row("mechsplit", "acc_L1", "ar_scalar_forgeas", "clean"),
              row("mechsplit", "acc_L2", "ar_baseline", "baseline_no_forgeas")):
        for key in _NORMAL:
            checked += 1
            if f"{abs(float(r[key])):.2f}".rstrip("0").rstrip(".") not in flat:
                failures.append(f"abstract: {r['level']} {r['a']} {key}="
                                f"{r[key]} not found")
    if verbose:
        print(f"  ok  abstract ({words} words)")


def check_abstract(verbose: bool) -> None:
    """The abstract's numbers, against the same ground truth as the tables.

    The abstract claimed EF exceeded CLEAN by +2.1/+2.2/+2.4 pp on the standard
    split while the body it summarised said the difference was not significant
    and explicitly declined the claim. Nothing caught it, because the abstract
    is prose and every check here was table-shaped.
    """
    global checked
    src = ABSTRACT.read_text()
    i = src.index("ABSTRACT-BEGIN")
    abstract = _flat(src[i:src.index("ABSTRACT-END")])

    # J-BHI abstract no longer quotes EF point estimates; only CLEAN's two
    # acc_L1 values (the headline motivation) are checked here.
    want: list = []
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

    for split_, cols in (("standard", ("acc_L1",)), ("mechsplit", ("acc_L1",))):
        for col in cols:
            exp = fmt3(clean_mean(split_, col))
            checked += 1
            if exp not in abstract:
                failures.append(f"abstract: CLEAN {col} = {exp} not quoted")
            elif verbose:
                print(f"  ok  abstract CLEAN/{col} = {exp}")

    # Canaries: the abstract must keep disclaiming a superiority claim and
    # must keep stating that its intervals include run-to-run variance.
    for phrase in ("matches CLEAN", "run-to-run training variance", "not first-level accuracy"):
        checked += 1
        if phrase not in abstract:
            failures.append(f"abstract: required statement '{phrase}' is gone")
        elif verbose:
            print(f"  ok  abstract keeps '{phrase}'")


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
            # logs/ is untracked (see .gitignore), so this is absent from a
            # fresh clone. Skip rather than fail; it is the CLEAN training
            # count only, and the EF count beside it is still checked.
            skipped.append(
                f"CLEAN {split} training size: {log.relative_to(ROOT)} "
                f"not present (untracked artifact)")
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
    if BMC:
        skipped.append("check_docx_scripts: the DOCX generators belong to the earlier layout (paper/)")
        return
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


# ---------------------------------------------------------------------------
# Round-5 additions. Everything above was table-shaped and read only
# results.tex, supplementary.tex and main.tex; round 4 found six mismatches in
# exactly the regions none of it touched -- discussion.tex (never opened at
# all), the epoch-budget prose, the provenance table and the coverage numbers.
# The checks below close those gaps. Each one is here because a specific claim
# was wrong and nothing caught it.
# ---------------------------------------------------------------------------

DISCUSSION = PAPER("sections/discussion.tex")
SUBSETS = ROOT / "reports/test_subset_sensitivity/summary.json"
HOMOLOGY = ROOT / "reports/split_homology/split_homology.json"
COFACTORS = ROOT / "data/enzymeforge/processed/all_cofactors.pkl"

# Rows of Table S10, in source order, as (subset key, display label, gt row).
# CLEAN is single-run; EF rows are 3-seed mean+-std.
PROVENANCE_ROWS = [
    ("NEW-392 (AlphaFold + cofactors)", "CLEAN", None),
    ("NEW-392 (AlphaFold + cofactors)", "EF baseline", "EF baseline"),
    ("NEW-392 (AlphaFold + cofactors)", "EF $+$ G $+$ FA", "EF + G + FA"),
    ("NEW-392 (AlphaFold + cofactors)", "EF $+$ G $+$ AR", "EF + G + AR"),
    ("NEW-392 (AlphaFold + cofactors)", "EF $+$ G $+$ AR $+$ FA", "EF + G + AR + FA"),
    ("Price-149 (ESMFold + zero cofactors)", "CLEAN", None),
    ("Price-149 (ESMFold + zero cofactors)", "EF baseline", "EF baseline"),
    ("Price-149 (ESMFold + zero cofactors)", "EF $+$ G $+$ FA", "EF + G + FA"),
    ("Price-149 (ESMFold + zero cofactors)", "EF $+$ G $+$ AR", "EF + G + AR"),
    ("Price-149 (ESMFold + zero cofactors)", "EF $+$ G $+$ AR $+$ FA", "EF + G + AR + FA"),
]
PROVENANCE_COLS = ["accuracy", "macro_f1", "acc_L1", "f1_L1"]


def check_provenance_table(supp: str, verbose: bool) -> None:
    """Table S10's 40 cells against reports/test_subset_sensitivity/.

    This is the largest numeric block round 3 added and round 4 verified by
    hand; nothing re-derived it. It is also the table whose pooled column is
    asserted to reproduce main-text Table 1 exactly, so drift here silently
    contradicts Table 1.
    """
    global checked
    if not SUBSETS.exists():
        failures.append(f"{SUBSETS.relative_to(ROOT)} missing; Table S10 unbacked")
        return
    res = json.loads(SUBSETS.read_text())["results"]
    seg = tabular(supp, "tab:supp_provenance")

    # The two subset blocks are separated by \midrule, and each block's first
    # data row is preceded by a \multirow spanning cell on its own line. Every
    # data row therefore *starts* with '&', which shifts the fields by one --
    # cells() assumes the row label occupies the first column, so it cannot be
    # reused here.
    blocks = [b for b in seg.split("\\midrule")[1:]]
    if len(blocks) < 2:
        failures.append("Table S10: expected two \\midrule-separated subset blocks")
        return

    def parse(block: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for ln in block.splitlines():
            if "&" not in ln or "\\\\" not in ln:
                continue
            body = ln.strip()
            body = body[1:] if body.startswith("&") else body
            fields = [f.replace("\\textbf{", "").replace("\\\\", "")
                       .replace("}", "").strip() for f in body.split("&")]
            if len(fields) < 5:
                continue
            out[fields[0].strip()] = [f.split("$")[0].strip() for f in fields[1:5]]
        return out

    parsed = [parse(blocks[0]), parse(blocks[1])]
    order = ["NEW-392 (AlphaFold + cofactors)",
             "Price-149 (ESMFold + zero cofactors)"]
    for subset, disp, gt_row in PROVENANCE_ROWS:
        key = disp if gt_row is None else gt_row
        if key not in res or subset not in res[key]:
            failures.append(f"Table S10: no artifact entry for {key!r} / {subset!r}")
            continue
        got = parsed[order.index(subset)].get(disp)
        if got is None:
            failures.append(f"Table S10: row {disp!r} not found in the "
                            f"{subset} block")
            continue
        for col, want_key in enumerate(PROVENANCE_COLS):
            v = res[key][subset][want_key]
            v = v["mean"] if isinstance(v, dict) else v
            checked += 1
            if got[col] != fmt3(v):
                failures.append(
                    f"Table S10 {disp!r} ({subset}) {want_key}: paper has "
                    f"{got[col]!r}, artifact gives {fmt3(v)!r}")
            elif verbose:
                print(f"  ok  S10 {disp}/{subset} {want_key} = {fmt3(v)}")


def check_epoch_budget(supp: str, verbose: bool) -> None:
    """Section S8's epoch claims against every run's own config.json.

    Round 4's M1 and M2: the paper said all non-AR rows train at 30 epochs /
    patience 5. Six standard-split runs were configured at 50/5 and the
    MechSplit seed-42 baseline at 60/5. It also reported that baseline as
    stopping at 5 epochs, which came from taking len(epoch_history.json)
    instead of max(entry["epoch"]) -- the file is a truncated tail, and the run
    trained 35 epochs. Both are mechanical to check, so they are checked here.
    """
    global checked
    rows = ["baseline_no_forgeas", "gated_baseline", "gated_forgeas",
            "ar_baseline", "ar_scalar_forgeas", "gated_ar_baseline",
            "gated_ar_forgeas"]

    def run_dir(split: str, row: str, seed: int) -> Path:
        if seed == 42:
            return ROOT / f"reports/ablation_sweep_{split}/{row}"
        sub = "multiseed_standard" if split == "standard" else "multiseed"
        return ROOT / f"reports/reviewer_experiments/{sub}/{row}_seed{seed}/{row}"

    ar_cfgs, nonar_cfgs = [], []
    for split in ("standard", "mechsplit"):
        for row in rows:
            for seed in SEEDS:
                cfg = run_dir(split, row, seed) / "config.json"
                if not cfg.exists():
                    continue
                c = json.loads(cfg.read_text())
                pair = (int(c["epochs"]), int(c["patience"]))
                # NB: not `cond and ar_cfgs or nonar_cfgs` -- an empty list is
                # falsy, so that idiom sends everything to nonar_cfgs until
                # ar_cfgs is non-empty, which it never becomes.
                if "ar" in row.split("_"):
                    ar_cfgs.append(pair)
                else:
                    nonar_cfgs.append(pair)
    if not ar_cfgs or not nonar_cfgs:
        # Only metrics.json is tracked under reports/ablation_sweep_*/; the
        # per-run config.json that carries epochs/patience is not, so a fresh
        # clone cannot back S8's epoch claims. Skip rather than fail.
        skipped.append(
            "S8 epoch budget: no run config.json present "
            "(untracked artifact); epoch claims not checked here")
        return

    flat = _flat(supp)
    # Every AR run must really be at 50/8, which is what S8 asserts.
    checked += 1
    bad_ar = sorted({p for p in ar_cfgs if p != (50, 8)})
    if bad_ar:
        failures.append(f"S8 claims all AR runs are 50/8; found {bad_ar}")
    elif verbose:
        print(f"  ok  S8 all {len(ar_cfgs)} AR runs at 50/8")

    # The non-AR ceilings are NOT uniform, and S8 must say so with the real
    # counts rather than asserting a single budget.
    from collections import Counter
    tally = Counter(nonar_cfgs)
    checked += 1
    if len(tally) > 1:
        for (ep, pat), n in sorted(tally.items()):
            if f"{n}" not in flat or str(ep) not in flat:
                failures.append(
                    f"S8 does not disclose that {n} non-AR run(s) were "
                    f"configured at {ep} epochs / patience {pat}")
        if verbose:
            print(f"  ok  S8 discloses non-AR ceilings {dict(tally)}")

    # The MechSplit concat baseline's last epoch, read the right way.
    last = []
    for seed in SEEDS:
        eh = run_dir("mechsplit", "baseline_no_forgeas", seed) / "epoch_history.json"
        if not eh.exists():
            continue
        eps = [e["epoch"] for e in json.loads(eh.read_text())
               if isinstance(e, dict) and "epoch" in e]
        last.append(max(eps) if eps else None)
    if len(last) == len(SEEDS) and all(last):
        checked += 1
        want = ", ".join(str(x) for x in last[:-1]) + f" and {last[-1]}~epochs"
        if want not in flat:
            failures.append(
                f"S8: MechSplit concat baseline stopped at {last} "
                f"(max epoch in epoch_history.json); paper does not say "
                f"{want!r}. Do not use len(epoch_history) -- it is a tail.")
        elif verbose:
            print(f"  ok  S8 concat-baseline last epochs = {last}")


def check_discussion_margins(verbose: bool) -> None:
    """discussion.tex's gated-fusion margins and their pooled-SD interval.

    The file was never opened by this script. Round 4's M8: it claimed the four
    margins span 1.1 to 2.3 pooled standard deviations; measured under the
    definition the sentence itself names they span 1.35 to 1.66.
    """
    global checked
    if not DISCUSSION.exists():
        failures.append("paper/sections/discussion.tex missing")
        return
    txt = _flat(_disc_text())
    pairs = [("mechsplit", "acc_L1"), ("mechsplit", "acc_L2"),
             ("standard", "accuracy"), ("standard", "acc_L2")]
    mults = []
    for split, key in pairs:
        a = truth(split, "gated_baseline", key)
        b = truth(split, "baseline_no_forgeas", key)
        if a is None or b is None:
            failures.append(f"discussion: no ground truth for {split}/{key}")
            return
        d = (a[0] - b[0]) * 100
        pooled = ((a[1] ** 2 + b[1] ** 2) / 2) ** 0.5 * 100
        checked += 1
        if f"{d:.1f}" not in txt.replace("$+$", "").replace("\\,pp", ""):
            failures.append(
                f"discussion.tex: {split} {key} margin is {d:+.1f} pp; "
                f"not quoted")
        elif verbose:
            print(f"  ok  discussion {split}/{key} margin = {d:+.1f} pp")
        if pooled > 0:
            mults.append(d / pooled)
    if mults:
        checked += 1
        lo, hi = f"{min(mults):.2f}", f"{max(mults):.2f}"
        if lo not in txt or hi not in txt:
            failures.append(
                f"discussion.tex: the four margins span {lo} to {hi} pooled "
                f"standard deviations (sqrt((s1^2+s2^2)/2)); the text does not "
                f"quote that interval")
        elif verbose:
            print(f"  ok  discussion pooled-SD interval = {lo} to {hi}")


METHODS_TEX = PAPER("sections/methods.tex")
COFACTOR_RUN_DIR = ROOT / "reports/cofactor_delta_20260927"


def check_replicate_sd(verbose: bool) -> None:
    """methods.tex's claim that the reported +- is a replicate SD.

    The cofactor ablation re-trained one published MechSplit configuration at
    all three published seeds, which turns those runs into matched-seed
    replicate pairs. Two independent replicates differ with SD sqrt(2)*sigma,
    so sigma_run = SD(differences)/sqrt(2). Every number in the paragraph is
    re-derived here from reports/ground_truth/mechsplit/ and the per-run
    metrics.json committed under reports/cofactor_delta_20260927/.
    """
    global checked
    if not METHODS_TEX.exists():
        failures.append("paper/sections/methods.tex missing")
        return
    pub = load("mechsplit", "ar_scalar_forgeas")
    fresh = {}
    for s in (42, 43, 44):
        p = (COFACTOR_RUN_DIR / f"mechsplit_seed{s}" / "ar_scalar_forgeas"
             / "metrics.json")
        if p.is_file():
            fresh[s] = json.loads(p.read_text())["eval"]["mechsplit"]["acc_L1"]
    if pub is None or len(fresh) != 3:
        skipped.append(
            "replicate SD: needs reports/ground_truth/mechsplit/"
            "ar_scalar_forgeas_seed*.json and the three cofactor-arm "
            "metrics.json files; not all present in this checkout")
        return
    # The replicate-SD paragraph moved to the supplement (J-BHI page budget).
    txt = _flat(METHODS_TEX.read_text()
                + _moved_from_methods())

    by_seed = {int(r["seed"]): r["acc_L1"] for r in pub} if "seed" in pub[0] else None
    if by_seed is None:
        # ground-truth records are ordered by seed when the key is absent
        by_seed = dict(zip((42, 43, 44), [r["acc_L1"] for r in pub]))
    diffs = [100 * (fresh[s] - by_seed[s]) for s in (42, 43, 44)]
    for s, d in zip((42, 43, 44), diffs):
        _require("methods", txt, f"{abs(d):.2f}",
                 f"seed-{s} replicate difference", verbose)
    sigma_run = (statistics.stdev(diffs) / 2 ** 0.5)
    across = float(np.std([by_seed[s] for s in (42, 43, 44)], ddof=1)) * 100
    _require("methods", txt, f"{sigma_run:.2f}", "implied run-to-run SD", verbose)
    _require("methods", txt, f"{across:.2f}", "across-seed SD for that row",
             verbose)

    # The claim, not the number: the paragraph says run-to-run exceeds
    # across-seed. If a future re-run reversed that, the sentence is false.
    checked += 1
    if sigma_run <= across:
        failures.append(
            f"methods.tex says run-to-run spread is larger than the "
            f"across-seed spread, but sigma_run={sigma_run:.2f} pp against "
            f"across-seed {across:.2f} pp")
    elif verbose:
        print(f"  ok  run-to-run {sigma_run:.2f} pp > across-seed {across:.2f} pp")

    # The reassurance it offers must also hold. A three-run mean carries the
    # standard error, not the single-run SD, and CLEAN contributes one
    # deterministic evaluation, so no pooled term enters this comparison.
    se = sigma_run / len((42, 43, 44)) ** 0.5
    _require("methods", txt, f"{se:.2f}", "standard error of the 3-run mean",
             verbose)
    ef = truth("mechsplit", "ar_scalar_forgeas", "acc_L1")
    clean_p = ROOT / "reports/clean_baseline/clean_mechsplit_trained_results.json"
    if ef is not None and clean_p.is_file():
        margin = (ef[0] - json.loads(clean_p.read_text())["acc_L1"]) * 100
        _require("methods", txt, f"{margin:.2f}",
                 "MechSplit margin over CLEAN", verbose)
        checked += 1
        if margin <= 3 * se:
            failures.append(
                f"methods.tex says the {margin:.2f} pp margin over CLEAN is "
                f"more than three standard errors; at se={se:.2f} pp it is "
                f"{margin / se:.2f}")
        elif verbose:
            print(f"  ok  margin {margin:.2f} pp = {margin / se:.2f} se")
    else:
        skipped.append("replicate SD: CLEAN MechSplit baseline absent; the "
                       "margin claim is not checked here")


COFACTOR_DELTA_CSV = ROOT / "reports/cofactor_delta.csv"
COFACTOR_STRAT_CSV = ROOT / "reports/cofactor_stratified.csv"
COFACTOR_MCNEMAR_CSV = ROOT / "reports/cofactor_stratified_mcnemar.csv"
# Pre-registered cofactor contribution study (50 runs, 5 arms x 10 seeds).
COFSTUDY_DIR = ROOT / "reports/cofactor_study/final"
COFSTUDY_CONTRASTS = COFSTUDY_DIR / "contrasts.csv"
COFSTUDY_PROTEIN_CI = COFSTUDY_DIR / "protein_level_intervals.csv"
COFSTUDY_STRAT = COFSTUDY_DIR / "stratified.csv"


def check_cofactor_ablation(verbose: bool) -> None:
    """Limitations (v) and (vi) against the pre-registered cofactor study.

    Every value the two paragraphs quote is re-derived here from
    reports/cofactor_study/final/ (scripts/cofactor_study.py reduce), not
    restated. The study is 50 runs, 5 arms x 10 shared seeds, from one commit,
    under the protocol fixed in scripts/cofstudy/PROTOCOL.md.

    The paragraphs report a null, so the guards that matter are the ones that
    would fire if a re-run changed the conclusion: the primary interval
    excluding zero, a secondary contrast clearing the adjusted threshold, or the
    shuffle arm ceasing to reproduce the difference. The earlier three-seed
    artifacts (reports/cofactor_delta.csv) are history under the protocol and
    are deliberately not checked against the prose any more.
    """
    global checked
    if not DISCUSSION.exists():
        failures.append("paper/sections/discussion.tex missing")
        return
    need = (COFSTUDY_CONTRASTS, COFSTUDY_PROTEIN_CI, COFSTUDY_STRAT)
    if not all(p.exists() for p in need):
        skipped.append("cofactor study: reports/cofactor_study/final/*.csv "
                       "not in this checkout")
        return
    txt = _flat(_disc_text())

    with COFSTUDY_CONTRASTS.open(newline="") as fh:
        con = {(r["contrast"], r["level"]): r for r in csv.DictReader(fh)}
    with COFSTUDY_PROTEIN_CI.open(newline="") as fh:
        boot = {(r["contrast"], r["level"]): r for r in csv.DictReader(fh)}
    with COFSTUDY_STRAT.open(newline="") as fh:
        strat = {(r["contrast"], r["level"], r["stratum"]): r
                 for r in csv.DictReader(fh)}

    primary = con.get(("on-zero", "acc_L1"))
    if primary is None or ("on-zero", "acc_L1") not in boot:
        skipped.append("cofactor study: on-zero/acc_L1 absent from the "
                       "reduced CSVs")
        return

    def num(v):
        return f"{abs(float(v)):.2f}"

    # Primary contrast: point estimate, paired spread, both interval types.
    _require("discussion", txt, num(primary["delta_pp"]),
             "cofactor study on-zero acc_L1 delta", verbose)
    _require("discussion", txt, num(primary["paired_sd_pp"]),
             "cofactor study on-zero acc_L1 paired SD", verbose)
    for col, what in (("ci_lo_pp", "paired CI lower"),
                      ("ci_hi_pp", "paired CI upper")):
        _require("discussion", txt, num(primary[col]),
                 f"cofactor study on-zero acc_L1 {what}", verbose)
    b = boot[("on-zero", "acc_L1")]
    for col, what in (("boot_lo_pp", "cluster CI lower"),
                      ("boot_hi_pp", "cluster CI upper")):
        _require("discussion", txt, num(b[col]),
                 f"cofactor study on-zero acc_L1 {what}", verbose)

    # Deeper levels: the paragraph calls them tight nulls.
    for lvl in ("acc_L2", "acc_L3"):
        r = con.get(("on-zero", lvl))
        if r:
            _require("discussion", txt, num(r["delta_pp"]),
                     f"cofactor study on-zero {lvl} delta", verbose)

    # Secondary contrasts quoted in (v) and (vi).
    for name, what in (("on-shuffle", "on minus shuffle"),
                       ("shuffle-zero", "shuffle minus zero"),
                       ("zero-off", "zero minus off"),
                       ("on-noleak", "on minus noleak")):
        r = con.get((name, "acc_L1"))
        if r is None:
            skipped.append(f"cofactor study: {name}/acc_L1 absent")
            continue
        _require("discussion", txt, num(r["delta_pp"]),
                 f"cofactor study {what} acc_L1 delta", verbose)
    sz = con.get(("shuffle-zero", "acc_L1"))
    if sz and sz.get("p_holm"):
        _require("discussion", txt, f"{float(sz['p_holm']):.3f}",
                 "cofactor study shuffle minus zero Holm p", verbose)
    nl = con.get(("on-noleak", "acc_L1"))
    if nl:
        for col, what in (("ci_lo_pp", "CI lower"), ("ci_hi_pp", "CI upper")):
            _require("discussion", txt, num(nl[col]),
                     f"cofactor study on minus noleak acc_L1 {what}", verbose)

    # GUARD 1 - the primary null. The protocol demonstrates a contribution only
    # when BOTH lower bounds exceed zero. While the prose says "not
    # demonstrated", neither may.
    checked += 1
    if float(primary["ci_lo_pp"]) > 0 and float(b["boot_lo_pp"]) > 0:
        failures.append(
            "discussion.tex calls the cofactor contribution not demonstrated, "
            "but on-zero acc_L1 now has both lower bounds above zero "
            f"({float(primary['ci_lo_pp']):+.2f} paired, "
            f"{float(b['boot_lo_pp']):+.2f} cluster) in "
            f"{COFSTUDY_CONTRASTS.name}")
    elif verbose:
        print("  ok  primary interval still includes zero")

    # GUARD 2 - no secondary contrast meets the adjusted threshold.
    checked += 1
    cleared = sorted(
        name for (name, lvl), r in con.items()
        if lvl == "acc_L1" and name != "on-zero"
        and r.get("p_holm") and float(r["p_holm"]) < 0.05)
    if cleared:
        failures.append(
            "discussion.tex says no secondary contrast meets the adjusted "
            f"threshold, but {', '.join(cleared)} now has Holm p < 0.05")
    elif verbose:
        print("  ok  no secondary contrast clears Holm 0.05")

    # GUARD 3 - the shuffle reading. "Permuting reproduces most of the
    # difference" requires shuffle-zero to exceed on-shuffle.
    osh = con.get(("on-shuffle", "acc_L1"))
    if sz and osh:
        checked += 1
        d_sz, d_osh = float(sz["delta_pp"]), float(osh["delta_pp"])
        if d_sz <= d_osh:
            failures.append(
                "discussion.tex says a permuted descriptor reproduces most of "
                f"the on-zero difference, but shuffle-zero is {d_sz:+.2f} pp "
                f"against on-shuffle {d_osh:+.2f} pp")
        elif verbose:
            print(f"  ok  shuffle-zero {d_sz:+.2f} > on-shuffle {d_osh:+.2f}")

    # Descriptor strata: sizes and the two L1 deltas.
    bear = strat.get(("on-zero", "acc_L1", "cofactor_bearing"))
    absent = strat.get(("on-zero", "acc_L1", "cofactor_absent"))
    if bear is None or absent is None:
        skipped.append("cofactor study: on-zero/acc_L1 strata absent from "
                       f"{COFSTUDY_STRAT.name}")
        return
    n_bear, n_abs = int(bear["n_proteins"]), int(absent["n_proteins"])
    for n in (n_bear, n_abs, n_bear + n_abs):
        _require("discussion", txt, f"{n:,}".replace(",", "{,}"),
                 f"cofactor study stratum size {n}", verbose)
    for row, what in ((bear, "cofactor-bearing"), (absent, "cofactor-absent")):
        _require("discussion", txt, num(row["delta_pp"]),
                 f"cofactor study {what} acc_L1 delta", verbose)

    # GUARD 4 - every contrast rests on the ten paired seeds the protocol fixed.
    checked += 1
    wrong = sorted({name for (name, lvl), r in con.items()
                    if r.get("n_pairs") and int(r["n_pairs"]) != 10})
    if wrong:
        failures.append(
            "the cofactor study is specified as ten paired seeds, but "
            f"{', '.join(wrong)} is reduced over a different number of pairs")
    elif verbose:
        print("  ok  every contrast reduced over 10 paired seeds")


def check_homology_table(supp: str, verbose: bool) -> None:
    """Table S9 against reports/split_homology/."""
    global checked
    if not HOMOLOGY.exists():
        failures.append(f"{HOMOLOGY.relative_to(ROOT)} missing; Table S9 unbacked")
        return
    h = json.loads(HOMOLOGY.read_text())["regimes"]
    seg = tabular(supp, "tab:supp_homology")
    flat = _flat(seg)
    for regime, rkey in (("full-length", "full_length"), ("local", "local")):
        if rkey not in h:
            failures.append(f"Table S9: artifact has no {rkey!r} regime")
            continue
        for split in ("standard", "mechsplit"):
            s = h[rkey]["splits"].get(split)
            if s is None:
                failures.append(f"Table S9: artifact has no {split} under {rkey}")
                continue
            for label, key in (("has hit", "frac_test_with_hit"),
                               (">=30% id", "frac_test_identity_ge_30"),
                               (">=50% id", "frac_test_identity_ge_50")):
                checked += 1
                want = f"{s[key] * 100:.1f}"
                if want not in flat:
                    failures.append(
                        f"Table S9 {regime}/{split} {label}: artifact gives "
                        f"{want}\\%, not present in the table")
                elif verbose:
                    print(f"  ok  S9 {regime}/{split} {label} = {want}%")


def check_cofactor_coverage(supp: str, verbose: bool) -> None:
    """Table S3's headline coverage against the processed descriptors.

    Only the full-dataset figure is re-derived here: the per-partition rows
    need the split pickles, which this script deliberately does not load.
    """
    global checked
    if not COFACTORS.exists():
        skipped.append(
            "Table S3 cofactor coverage: data/enzymeforge/processed/"
            "all_cofactors.pkl not present (distributed separately)")
        return
    import pickle
    with COFACTORS.open("rb") as fh:
        cof = pickle.load(fh)
    if not isinstance(cof, dict) or not cof:
        failures.append("all_cofactors.pkl is not a non-empty dict")
        return

    def nonzero(v) -> bool:
        try:
            return bool(np.asarray(v, dtype=float).any())
        except (TypeError, ValueError):
            return bool(v)

    frac = sum(nonzero(v) for v in cof.values()) / len(cof) * 100
    checked += 1
    flat = _flat(tabular(supp, "tab:supp_alphafill"))
    if f"{frac:.1f}" not in flat:
        failures.append(
            f"Table S3: full-dataset cofactor coverage measures {frac:.1f}\\% "
            f"over {len(cof)} entries in all_cofactors.pkl; not in the table")
    elif verbose:
        print(f"  ok  S3 full-dataset coverage = {frac:.1f}%")


# STRATIFICATION (graphec_baseline/support_stratification.json) retired with
# S13's stratification paragraph; DIFFUSION is kept only as the artifact path
# of the retired Table 1 GraphEC row (see check_graphec_row note below).
MAGNITUDE = ROOT / "reports/magnitude_ratio/summary.json"
SCALAR_VS_FULL = ROOT / "reports/scalar_vs_full_forgeas/summary.json"
ATTENTION_3SEED = ROOT / "reports/attention_standard_gated/multiseed_summary.json"
REALIGNED = ROOT / "reports/convergent_controlled/withdrawn_pairs_realigned.json"
DIFFUSION = ROOT / "reports/graphec_baseline/graphec_standard_diffusion.json"


def _section(tex: str, label: str) -> str:
    """Flattened body of the \\section carrying ``label``, to the next \\section.

    Scoping matters more than it looks. A bare substring search over the whole
    supplementary passes on coincidences: 0.944 is both S13's corrected
    stratification value and EF+G+FA's AUROC two paragraphs earlier, so
    corrupting one still finds the other.
    """
    anchor = "\\label{" + label + "}"
    if anchor not in tex:
        return ""
    seg = tex[tex.index(anchor):]
    j = seg.find("\\section{")
    return _flat(seg[:j] if j > 0 else seg)


def _subblock(section: str, marker: str) -> str:
    """One ``\\textbf{...}`` sub-block of a flattened section body.

    Section-level scoping is still too coarse for S13 and S17, which run several
    unrelated numeric arguments under one \\section. 0.944 is both S13's
    corrected stratification value *and* EF+G+FA's AUROC three sentences
    earlier, so a section-wide search passes on the wrong one. These sections are
    organised by bold sub-headings; this narrows to the paragraph that actually
    makes the claim.
    """
    i = section.find(marker)
    if i < 0:
        return ""
    rest = section[i + len(marker):]
    j = rest.find("\\textbf{")
    return rest[:j] if j > 0 else rest


def _has_number(txt: str, num: str) -> bool:
    """``num`` present as a whole number, so 1.6 does not match inside 1.66."""
    return re.search(r"(?<![0-9.])" + re.escape(num) + r"(?![0-9])",
                     txt) is not None


def _require(where: str, txt: str, want: str, what: str, verbose: bool) -> None:
    """Assert ``want`` appears in ``txt`` as a complete number.

    Every caller below computes ``want`` from a committed artifact rather than
    hardcoding it, so the check re-derives the claim instead of restating it.
    """
    global checked
    checked += 1
    if txt and _has_number(txt, want):
        if verbose:
            print(f"  ok  {where} {what} = {want}")
        return
    if BMC:
        # The BMC layout moved and shortened passages, so a number may sit
        # outside the passage the earlier layout kept it in. It must still be
        # somewhere in the manuscript, unless the claim is listed as dropped.
        hit = lambda table: any(w_ == where and k in what for w_, k in table)
        if hit(BMC_ELSEWHERE) and _has_number(_body_all(), want):
            relocated.append(f"{where}: {what} = {want}")
            return
        if hit(BMC_NOT_STATED):
            not_stated.append(f"{where}: {what} ({want})")
            return
    if not txt:
        failures.append(f"{where}: section body empty; cannot check {what}")
    else:
        failures.append(f"{where}: {what} is {want!r} per the artifact; "
                        f"not found in that section")


def check_prose_numbers(supp: str, methods: str, results: str, verbose: bool) -> None:
    """Re-derive the prose numbers that only a human had ever compared.

    Round 5 corrected six prose claims and wrote each measurement to reports/,
    then transcribed the values into LaTeX by hand. The measurements are
    committed but nothing re-derived the *prose* from them, so a digit
    transposed between the JSON and the .tex would have survived every check in
    this file. These close that gap for the numbers that have an artifact.
    """
    # Methods detail was moved to the supplement for the J-BHI page budget; the
    # guarded numbers are now checked against methods.tex plus that moved text.
    moved = _moved_from_methods()
    fsupp, fmeth, fres = _flat(supp), _flat(methods + moved), _flat(results)
    # S13 (sec:supp_graphec) is now an exclusion note with no guarded numbers.
    s_arch = _section(supp, "sec:supp_arch")           # S5
    s_lessons = _section(supp, "sec:supp_lessons")     # S17
    s_attn = _section(supp, "sec:supp_attention")      # S15
    # Tighter still: these sections run several unrelated numeric arguments
    # under one \\section, so scope to the sub-block that makes each claim.
    # b_strat retired with S13's stratification paragraph (see below).
    b_layernorm = _subblock(s_lessons, "LayerNorm before fusion.")
    b_scalar = _subblock(s_lessons, "Scalar ForgeAS outperforms")
    b_arhead = _subblock(s_lessons, "AR head is essential")

    # RETIRED (J-BHI revision): S13's GraphEC support-stratification guard
    # (acc_L1 and exact-match per support bucket, from STRATIFICATION at
    # lambda = 1). Section S13 was cut to a short exclusion note and the
    # stratification paragraph and its numbers no longer exist in the paper,
    # so there is nothing left to compare. The artifact
    # reports/graphec_baseline/support_stratification.json stays in the repo.

    # Section S5 / methods: the per-branch magnitudes that replaced "75:1".
    if MAGNITUDE.exists():
        m = json.loads(MAGNITUDE.read_text())["means"]
        _require("S17", b_layernorm, f"{m['esm_l2']:.2f}", "ESM-2 mean L2 norm", verbose)
        _require("S17", b_layernorm, f"{m['fg_sc_l2']:.3f}", "ForgeAS scalar L2 norm", verbose)
        _require("S17", b_layernorm, f"{m['fg_sc_absmean']:.3f}", "ForgeAS scalar |mean|", verbose)
        _require("S17", b_layernorm, f"{m['esm_absmean']:.3f}", "ESM-2 |mean|", verbose)
        # The two ratios quoted in methods, rounded as the paper writes them.
        _require("methods", fmeth, f"{m['esm_l2'] / m['fg_sc_l2']:.0f}",
                 "ESM-2 : ForgeAS-scalar norm ratio", verbose)
        _require("methods", fmeth, f"{m['fg_emb_l2'] / m['fg_sc_l2']:.0f}",
                 "ForgeAS emb : scalar norm ratio", verbose)
        # "75:1" must not come back anywhere.
        global checked
        checked += 1
        if "75:1" in fsupp or "75:1" in fmeth or "75:1" in fres:
            failures.append("the withdrawn '75:1' magnitude ratio is back in "
                            "the paper; see reports/magnitude_ratio/")
        elif verbose:
            print("  ok  '75:1' absent")
    else:
        failures.append(f"{MAGNITUDE.relative_to(ROOT)} missing")

    # Section S17: scalar-vs-full ForgeAS, budget-matched.
    if SCALAR_VS_FULL.exists():
        sv = json.loads(SCALAR_VS_FULL.read_text())
        for r, d in sv["rows"].items():
            _require("S17", b_scalar, f"{d['acc_L1']:.3f}", f"{r} acc_L1", verbose)
        for pair in sv["matched_pairs"]:
            _require("S17", b_scalar, f"{pair['delta_pp']:.1f}",
                     f"matched delta for {'+'.join(pair['pair'])}", verbose)
        # The unmatched +9.0 pp comparison must not be quoted as the result.
        checked += 1
        bad = f"{sv['paper_quoted']['delta_pp']:.1f}"
        if _has_number(b_scalar, bad):
            failures.append(
                f"S17 quotes the unmatched {bad} pp scalar-vs-full margin; the "
                f"budget-matched pairs are in reports/scalar_vs_full_forgeas/")
        elif verbose:
            print(f"  ok  S17 does not quote the unmatched {bad} pp")
    else:
        failures.append(f"{SCALAR_VS_FULL.relative_to(ROOT)} missing")

    # Section S15's withdrawal table: 3-seed attention ranks and x-mean values.
    if ATTENTION_3SEED.exists():
        a = json.loads(ATTENTION_3SEED.read_text())["three_seed_mean"]
        for pos, d in a.items():
            _require("S15", s_attn, f"{d['rank']:.1f}", f"{pos} rank", verbose)
            _require("S15", s_attn, f"{d['x_mean']:.2f}", f"{pos} weight/mean", verbose)
    else:
        failures.append(f"{ATTENTION_3SEED.relative_to(ROOT)} missing; "
                        f"S15's withdrawal table is unbacked")

    # Section S15's identity figure must match Table S12's sourced value.
    if REALIGNED.exists():
        pair = next((p for p in json.loads(REALIGNED.read_text())["pairs"]
                     if {p["a"], p["b"]} == {"P05105", "P50717"}), None)
        if pair is None:
            failures.append("withdrawn_pairs_realigned.json has no "
                            "P05105/P50717 pair")
        else:
            _require("S15", s_attn, f"{pair['realigned_identity_aligned'] * 100:.1f}",
                     "P05105-P50717 identity", verbose)
            _require("S15", s_attn, str(pair["aligned_columns"]),
                     "aligned columns", verbose)
            # The unaligned 69.1%/139 pair must not reappear.
            checked += 1
            if _has_number(s_attn, "69.1"):
                failures.append("S15 is back to 69.1% identity; Table S12's "
                                "sourced value is "
                                f"{pair['realigned_identity_aligned'] * 100:.1f}%")
            elif verbose:
                print("  ok  '69.1' absent")

    # The AR head's two values must both be present and labelled, since the
    # single-seed and 3-seed figures differ and the paper quotes both.
    s42_a = load("mechsplit", "ar_baseline")
    if s42_a is not None:
        b = load("mechsplit", "baseline_no_forgeas")
        seed42 = (s42_a[0]["acc_L1"] - b[0]["acc_L1"]) * 100
        three = (truth("mechsplit", "ar_baseline", "acc_L1")[0]
                 - truth("mechsplit", "baseline_no_forgeas", "acc_L1")[0]) * 100
        _require("S17", b_arhead, f"{seed42:.1f}", "AR head delta (seed 42)", verbose)
        _require("S17", b_arhead, f"{three:.1f}", "AR head delta (3-seed)", verbose)

    # i1: the largest standard deviation over the whole sweep, not just the
    # cells Tables 1 and 2 print.
    worst = (0.0, "", "")
    for split, rows in (("standard", STANDARD_ROWS), ("mechsplit", MECHSPLIT_ROWS)):
        for row in set(list(rows.values()) + ["gated_baseline"]):
            for key in ("accuracy", "macro_f1_sklearn", "acc_L1", "acc_L2",
                        "f1_L1_sklearn", "f1_L2_sklearn"):
                t = truth(split, row, key)
                if t and t[1] > worst[0]:
                    worst = (t[1], f"{split}/{row}", key)
    if worst[1]:
        _require("methods", fmeth, f"{worst[0]:.3f}",
                 f"largest sweep SD ({worst[1]} {worst[2]})", verbose)

    # i5 (GraphEC AUROC at lambda 0.5 and 1) retired: GraphEC is no longer
    # quoted in results.tex (J-BHI revision); it is documented in S13 only.


ESMFOLD_DIR = ROOT / "data/generated/esmfold_pdbs"
FREQ_CONTROL = ROOT / "reports/frequency_control/summary.json"
CLEAN_RECORDS = ROOT / "data/enzymeforge/processed/clean_records.pkl"
MECHSPLIT_PKL = ROOT / "data/enzymeforge/processed/mechsplit.pkl"
MS_TRAIN_IDS = ROOT / "enzymeforge_v2/ablation/ids/train_mechsplit.txt"


def check_docx_baseline_rows(verbose: bool) -> None:
    """The DOCX generators' CLEAN and GraphEC rows, against the paper's own tables.

    check_docx_scripts covers the EF rows' macro F1 only. That left the baseline
    rows unguarded, and both generators drifted: each carried GraphEC's
    *undiffused* standard-split row (.320/.213/.941/.749/.797) long after Table 1
    moved to the diffused lambda = 1 values. Every EF claim in the paper is stated
    as a margin over these rows, so a stale baseline row in a DOCX rebuild
    misstates the result exactly as effectively as a stale EF one.

    The two generators format numbers differently (".490" vs "0.490"), so values
    are matched in both forms.
    """
    if BMC:
        skipped.append("check_docx_baseline_rows: the DOCX generators belong to the earlier layout (paper/)")
        return
    global checked
    results = (PAPER("sections/results.tex")).read_text()
    for label in ("CLEAN", "GraphEC"):
        seg = tabular(results, "tab:standard")
        line = next((ln for ln in seg.splitlines()
                     if ln.strip().startswith(label) and "\\\\" in ln), None)
        if line is None:
            continue
        want = [c for c in cells(line) if c not in ("", "---")]
        for rel in ("paper/scripts/make_docx.py",
                    "paper/scripts/update_revised_docx.py"):
            src = (ROOT / rel).read_text()
            hit = next((ln for ln in src.splitlines()
                        if f'"{label}"' in ln or f'"{label} (5-fold)' in ln), None)
            if hit is None:
                continue
            for val in want:
                checked += 1
                forms = {val, "0" + val if val.startswith(".") else val}
                if not any(f in hit for f in forms):
                    failures.append(
                        f"{rel}: the {label} row of Table 1 is missing "
                        f"{val!r}, which paper/sections/results.tex prints. A "
                        f"DOCX rebuild would emit a stale baseline row.")
                elif verbose:
                    print(f"  ok  {rel} {label} Table 1 has {val}")


def check_round5b_numbers(methods: str, supp: str, verbose: bool) -> None:
    """Guard the claims round 5 and 5b added.

    Every defect round 5 found in the supplementary had a corrected counterpart
    that this script already guarded; the ones it missed were restatements in a
    file no check read. Round 5b then corrected a batch of code-vs-claim numbers
    and left them unguarded in turn, which is the same shape of gap. These close
    it for the numbers that have an artifact or a code constant behind them.
    """
    global checked
    moved = _moved_from_methods()
    fmeth, fsupp = _flat(methods + moved), _flat(supp)
    s_arch = _section(supp, "sec:supp_arch")
    s_freq = _section(supp, "sec:supp_freq")
    s_mech = _section(supp, "sec:supp_mechsplit")
    s_alpha = _section(supp, "sec:supp_alphafill")

    # The AR head's local/global loss weighting. The paper called the global flow
    # "auxiliary" while it carries the majority of the gradient.
    cfg = ROOT / "reports/ablation_sweep_mechsplit/ar_scalar_forgeas/config.json"
    if cfg.exists():
        w = json.loads(cfg.read_text()).get("ar_global_weight")
        if w is not None:
            _require("methods", fmeth, f"{float(w):.1f}", "AR global-flow weight", verbose)

    # ESMFold backfill: how many predictions actually exist. The paper said the
    # 1,382 structure-less proteins "are predicted with ESMFold"; 1,045 are.
    if ESMFOLD_DIR.is_dir():
        n_esm = sum(1 for _ in ESMFOLD_DIR.iterdir())
        _require("methods", fmeth, f"{n_esm:,}".replace(",", "{,}"),
                 "ESMFold structures produced", verbose)

    # The MechSplit homology reduction, which S1 previously attributed to
    # load-time feature completeness.
    if MECHSPLIT_PKL.exists() and MS_TRAIN_IDS.exists():
        import pickle
        with MECHSPLIT_PKL.open("rb") as fh:
            entries = {e for e in pickle.load(fh)["train_entries"] if isinstance(e, str)}
        ids = set(MS_TRAIN_IDS.read_text().split())
        for n, what in ((len(entries), "MechSplit partition size"),
                        (len(ids), "MechSplit trained-on size"),
                        (len(entries) - len(ids), "homology-filtered difference")):
            _require("S1", s_mech, f"{n:,}".replace(",", "{,}"), what, verbose)

    # Section S3's standard-training coverage row, which had used a different
    # denominator from every other row in its own table.
    if COFACTORS.exists() and CLEAN_RECORDS.exists():
        import pickle
        with COFACTORS.open("rb") as fh:
            cof = pickle.load(fh)
        with CLEAN_RECORDS.open("rb") as fh:
            rec = pickle.load(fh)

        def _nz(v) -> bool:
            try:
                return bool(np.asarray(v, dtype=float).any())
            except (TypeError, ValueError):
                return bool(v)

        tr = [r["entry"] for r in rec if r.get("split") == "train"]
        if tr:
            frac = sum(_nz(cof[i]) for i in tr if i in cof) / len(tr) * 100
            _require("S3", s_alpha, f"{frac:.1f}",
                     "standard-train cofactor coverage (raw denominator)", verbose)

    # Section S2 is a withdrawal; its two recomputed correlations must match the
    # artifact, and the retracted -0.12 must stay labelled as retracted.
    if FREQ_CONTROL.exists():
        fc = json.loads(FREQ_CONTROL.read_text())["results"]
        for key, tag in (("standard_train_frequency", "standard"),
                         ("mechsplit_train_frequency", "MechSplit")):
            if key in fc:
                _require("S2", s_freq, f"{abs(fc[key]['spearman_rho']):.2f}",
                         f"recomputed rho vs {tag} training frequency", verbose)
        checked += 1
        if "-0.12" in s_freq and "withdraw" not in s_freq.lower():
            failures.append(
                "S2 still quotes rho = -0.12 without marking it withdrawn; the "
                "recomputation in reports/frequency_control/ has the opposite sign")
        elif verbose:
            print("  ok  S2's retracted rho is labelled as withdrawn")

    # "GELU" and the 40GB A100 must not come back.
    for bad, why in (("GELU", "the model is ReLU throughout"),
                     ("A100 40GB", "the only device record in the repo says 80GB")):
        checked += 1
        if bad in fmeth or bad in fsupp:
            failures.append(f"the withdrawn claim {bad!r} is back in the paper ({why})")
        elif verbose:
            print(f"  ok  {bad!r} absent")


def check_cited_paths_are_tracked(texts: dict[str, str], verbose: bool) -> None:
    """Every reports/ or scripts/ path the paper cites must be in the repository.

    A claim can be correctly sourced, its artifact can exist on disk, and it can
    still be unreachable to a reader. Two of them were: Section S15 cites
    reports/attention_standard_gated/multiseed_summary.json and Section S13
    cites reports/graphec_featuregen_mechsplit.log, and both matched ignore
    rules (``reports/attention_*/`` and ``*.log``), so neither would have
    shipped. Nothing noticed, because every other check here asks whether a
    number is right rather than whether its evidence is obtainable.

    ``git ls-files`` is the authority, not ``git check-ignore``: the latter's
    exit status reports that *some* pattern matched, and a negated pattern
    counts as a match, so a deliberately un-ignored file reads as ignored.

    ``data/`` is out of scope on purpose -- the large pickles and feature caches
    are distributed by scripts/download_data.sh rather than committed, so
    requiring them here would fail on every clone.
    """
    global checked
    import subprocess

    pat = re.compile(r"(?:reports|scripts)/[A-Za-z0-9_./-]+")
    cited: dict[str, set[str]] = {}
    for name, txt in texts.items():
        for m in pat.findall(txt.replace("\\_", "_")):
            p = m.rstrip("./,;)")
            if p:
                cited.setdefault(p, set()).add(name)
    if not cited:
        failures.append("no reports/ or scripts/ path cited by the paper at "
                        "all; the extraction is probably broken")
        return

    try:
        out = subprocess.run(["git", "ls-files", "--", *sorted(cited)],
                             cwd=ROOT, capture_output=True, text=True,
                             timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        skipped.append(
            f"cited-path check ({len(cited)} paths): git unavailable ({exc})")
        return
    if out.returncode != 0:
        skipped.append(
            f"cited-path check ({len(cited)} paths): not a git work tree, so "
            "whether the paper's cited artifacts ship cannot be checked here")
        return
    tracked = set(out.stdout.split())

    for p in sorted(cited):
        where = ", ".join(sorted(cited[p]))
        checked += 1
        on_disk = (ROOT / p).exists()
        # A directory is satisfied by any tracked file beneath it.
        is_tracked = p in tracked or any(t.startswith(p + "/") for t in tracked)
        if not on_disk:
            failures.append(
                f"{where} cites {p}, which does not exist on disk")
        elif not is_tracked:
            failures.append(
                f"{where} cites {p}, which exists but is not tracked by git, "
                f"so a reader who clones the repository cannot reach it. "
                f"Either commit it or stop citing it.")
        elif verbose:
            print(f"  ok  cited path {p} is tracked ({where})")



DOCX_STATUS = PAPER("DOCX_STATUS.md")


def check_superseded_docx(verbose: bool) -> None:
    """The "do not submit" verdict must still describe the files on disk.

    paper/DOCX_STATUS.md marks EnzymeForge_revised.docx and its supplementary as
    superseded and lists, for each, the git blob it made that judgement about.
    If someone regenerates one -- update_revised_docx.py, collect_multiseed.py
    and collect_all_multiseed.py all call doc.save() on them -- the verdict
    silently stops applying, and the danger is exactly that a refreshed file
    reads as reviewed when its prose is still from the 2026-05 round.

    Keyed on content, not mtime: git stores no mtimes, so after a clone every
    file carries its checkout time in whatever order the checkout happened to
    write them, which makes a "docx newer than the status note" test both
    spuriously red and silently green.
    """
    if BMC:
        skipped.append("check_superseded_docx: the DOCX generators belong to the earlier layout (paper/)")
        return
    global checked
    if not DOCX_STATUS.exists():
        skipped.append("superseded-DOCX guard: paper/DOCX_STATUS.md not present")
        return
    block = re.search(r"```superseded-docx-blobs\n(.*?)```",
                      DOCX_STATUS.read_text(), re.S)
    if not block:
        failures.append("DOCX_STATUS.md: no ```superseded-docx-blobs``` block; "
                        "the superseded-DOCX guard cannot run")
        return
    entries = [ln.split() for ln in block.group(1).splitlines() if ln.strip()]
    if not entries:
        failures.append("DOCX_STATUS.md: superseded-docx-blobs block is empty")
        return
    for name, expected in entries:
        path = PAPER(name)
        if not path.exists():
            skipped.append(f"superseded-DOCX guard: paper/{name} not present")
            continue
        actual = hashlib.sha1(
            b"blob %d\0" % path.stat().st_size + path.read_bytes()).hexdigest()
        checked += 1
        if actual != expected:
            failures.append(
                f"paper/{name} has changed since DOCX_STATUS.md called it "
                f"superseded.\n      on disk: {actual}\n      recorded: {expected}\n      "
                f"Re-read paper/DOCX_STATUS.md: either the file should not have "
                f"been regenerated, or the verdict needs re-making and the hash "
                f"updating in the same commit.")
        elif verbose:
            print(f"  ok  superseded DOCX unchanged: {name}")



FIGURE_DRAWIO = PAPER("figures/architecture_panels_latest.drawio")
FORGEAS_MANIFEST = (
    ROOT / "data/generated/forgeas_features/extraction_manifest.json")


def _drawio_text() -> str:
    """The figure's label text, HTML-unescaped and whitespace-normalised.

    draw.io stores each label in a ``value="..."`` attribute with HTML markup
    inside, so a naive substring search against the raw XML misses anything
    that happens to straddle a ``<br>`` or a ``&nbsp;``.
    """
    import html
    raw = FIGURE_DRAWIO.read_text(errors="replace")
    parts = []
    for v in re.findall(r'value="([^"]*)"', raw):
        t = html.unescape(html.unescape(v))
        t = re.sub(r"<[^>]+>", " ", t)
        parts.append(t)
    return re.sub(r"\s+", " ", " ".join(parts))


def check_figure1_against_code(verbose: bool) -> None:
    """Figure 1's dimensions, against the code that defines them.

    Figure 1 is a hand-drawn draw.io diagram exported by hand, so nothing stops
    it drifting from the model it depicts -- and it already had six errors
    against the code once (commit d29544a). Every expected value below is read
    from the running code or from the artifacts at check time, never written in
    here, so changing a default in model.py or bridgenet_quad.py fails this
    check rather than silently invalidating the figure.
    """
    global checked
    if not FIGURE_DRAWIO.exists():
        skipped.append(
            "Figure 1 vs code: paper/figures/architecture_panels_latest.drawio "
            "not present")
        return
    try:
        import inspect
        import sys

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

        import torch  # noqa: F401  (imported for its side effect on the model)

        from enzymeforge.train.losses import autoregressive_ec_loss
        from enzymeforge_v2 import model as v2_model
        from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping
        from new_enzyme_function_prediction.features.forgeas import graph as fa_graph
        from new_enzyme_function_prediction.features.forgeas import model as fa_model
    except Exception as exc:  # pragma: no cover - environment-dependent
        skipped.append(f"Figure 1 vs code: imports unavailable ({exc})")
        return

    text = _drawio_text()
    expect: list[tuple[str, str]] = []   # (what, literal that must appear)

    # --- dims read off a real module, not off a parsed literal -------------
    net = v2_model.EnzymeForgeV2Predictor(
        num_ec_classes=10, bridge_type="gated",
        use_cofactor=True, use_active_site=True)
    seq_in = net.embedding_proj.in_features        # 1280, ESM-2 650M
    hidden = net.embedding_proj.out_features       # 256
    struct_in = net.structure_proj.in_features     # 15 = 5 backbone atoms x 3
    cof_in = net.cofactor_proj.in_features         # 21, AlphaFill descriptor
    as_dim = (net.active_site_scalar_proj.in_features
              + net.active_site_embed_proj.in_features)   # 2 + 128 = 130
    gate_in = net.bridgenet.gate[0].in_features     # 1024 = hidden x branches
    gate_mid = net.bridgenet.gate[0].out_features   # 256
    gate_out = net.bridgenet.gate[2].out_features   # 4 branches
    n_backbone = struct_in // 3

    expect += [
        ("sequence embedding dim", f"Embedding (B, L, {seq_in})"),
        ("sequence hidden dim", f"x_seq (B, L, {hidden})"),
        ("structure flattened dim", f"Structure (B, L, {struct_in})"),
        ("structure source shape", f"reshaped from B, L, {n_backbone}, 3"),
        ("cofactor dim", f"Cofactor (B, L, {cof_in})"),
        ("ForgeAS feature dim", f"ForgeAS feature (B, L, {as_dim})"),
        ("gate MLP widths",
         f"Gate MLP Linear ({gate_in}, {gate_mid}) → ReLU → "
         f"Linear ({gate_mid}, {gate_out})"),
        ("fused width", f"x_concat (B, L, {gate_in})"),
        ("gate softmax arity", f"α (B, L, {gate_out}) = softmax(gate)"),
    ]

    # --- ForgeAS graph constants ------------------------------------------
    expect.append(("node feature dim",
                   f"Node feat (B, L, {fa_graph.NODE_FEATURE_DIM})"))
    expect.append(("GNN node projector",
                   f"node_proj ({fa_graph.NODE_FEATURE_DIM}, {hidden})"))
    expect.append(("RBF bins", f"{fa_graph.DEFAULT_RBF_BINS} RBF"))

    # Edge width is assembled in ForgeASModel.__init__ from three defaults.
    sig = inspect.signature(fa_model.ForgeASModel.__init__).parameters
    edge_dim = sum(int(sig[p].default) for p in
                   ("rbf_dim", "orient_dim", "seq_sep_embed_dim"))
    expect.append(("edge feature dim", f"Edge feat (B, E, {edge_dim})"))

    # --- AR head level sizes, from the EC tree the head is built with ------
    mapping = pickle.loads(EC_MAPPING.read_bytes()) if EC_MAPPING.exists() else None
    if mapping is None:
        skipped.append("Figure 1 vs code: ec_mapping.pkl absent; AR level "
                       "sizes not checked")
    else:
        idx_to_ec = {v: k for k, v in mapping["ec_to_idx"].items()}
        _, level_sizes = build_ec_tree_from_mapping(idx_to_ec)
        # Levels 2 and 3 are labelled with a leading "~" in the diagram, and
        # legitimately so: the tree has 72 and 253 members, shown as ~70 and
        # ~250. Accept the exact figure OR its round-to-nearest-10, and nothing
        # else -- so a real change (72 -> 90) still fails, while an honest
        # rounding does not. The exact value is printed either way.
        for lvl, (prefix, n) in enumerate(
                zip(("L1 digit ", "L1 digit ~", "L2 digit ~", "L3 digit ~"),
                    level_sizes), start=1):
            options = {f"{prefix}{n} classes",
                       f"{prefix}{int(round(n, -1))} classes"}
            checked += 1
            hit = next((o for o in sorted(options) if o in text), None)
            if hit is None:
                failures.append(
                    f"Figure 1: AR level {lvl} size -- the EC tree built from "
                    f"ec_mapping.pkl has {n} classes at this level, so the "
                    f"diagram should read one of {sorted(options)!r}; neither "
                    f"appears.")
            elif verbose:
                exact = "exact" if str(n) in hit else f"rounded, exact is {n}"
                print(f"  ok  Figure 1 AR level {lvl} size: {hit} ({exact})")

    # --- dual-flow weighting, from the loss function's own default ---------
    gw = inspect.signature(autoregressive_ec_loss).parameters["global_weight"].default
    lw = round(1.0 - gw, 10)
    expect.append(("dual-flow weights",
                   f"focal loss = {lw:g} × local (masked) + {gw:g} × global"))

    # --- the uncalibrated label must track the manifest --------------------
    if not FORGEAS_MANIFEST.exists():
        skipped.append("Figure 1 vs code: forgeas extraction_manifest.json "
                       "absent; the uncalibrated label is not checked")
    else:
        fitted = json.loads(FORGEAS_MANIFEST.read_text()).get("calibrator_fitted")
        checked += 1
        if fitted is not False:
            failures.append(
                f"forgeas_features/extraction_manifest.json now reports "
                f"calibrator_fitted={fitted!r}. Figure 1's column-0 label says "
                f"the channel is uncalibrated, and paper/main.tex and "
                f"supplementary.tex were edited to match. If a calibrator is "
                f"now applied, all of those have to change together.")
        elif verbose:
            print("  ok  Figure 1: forgeas cache still calibrator_fitted=false")
        expect.append(("column 0 uncalibrated label",
                       "MC-mean catalytic probability (uncalibrated)"))

    # --- the two headline numbers, from reports/ground_truth ---------------
    for what, split, row, key, tmpl in (
        ("standard headline accuracy", "standard", "gated_ar_forgeas",
         "accuracy", "acc {v}"),
        ("standard headline macro F1", "standard", "gated_ar_forgeas",
         "macro_f1_sklearn", "mF1 {v}"),
        ("mechsplit headline acc_L1", "mechsplit", "ar_scalar_forgeas",
         "acc_L1", "acc_L1 {v}"),
    ):
        t = truth(split, row, key)
        if t is None:
            skipped.append(f"Figure 1 vs code: {what} -- "
                           f"reports/ground_truth/{split}/{row}_seed*.json absent")
            continue
        expect.append((what, tmpl.format(v=f"{t[0]:.3f}")))

    for what, literal in expect:
        checked += 1
        if re.sub(r"\s+", " ", literal) not in text:
            failures.append(
                f"Figure 1 ({FIGURE_DRAWIO.name}): {what} -- the code gives "
                f"{literal!r}, which does not appear in the diagram. Either the "
                f"code changed and the figure was not redrawn, or the label was "
                f"reworded; re-export is a manual draw.io step.")
        elif verbose:
            print(f"  ok  Figure 1 {what}: {literal}")



FIGURE1_MANIFEST = PAPER("figures/FIGURE1_MANIFEST.json")


def _blob(path: Path) -> str:
    """git's blob hash for a file, computed without shelling out to git."""
    data = path.read_bytes()
    if b"\0" not in data[:8000]:                     # text, by git's own test: a CRLF checkout
        data = data.replace(b"\r\n", b"\n")         # (Windows, core.autocrlf) is the same file
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_figure1_exports_current(verbose: bool) -> None:
    """Figure 1's exported PNG/PDF, against the source they were drawn from.

    draw.io has no CLI here, so the exports are made by hand and the source can
    be corrected with the shipped pixels left behind. Between 236775a and
    4f0ae17 that is exactly what had happened: the 'probapility' typo was fixed
    in the .drawio and the PDF in the paper still showed it. A stale export is
    reported on every run rather than failing, because it cannot be repaired
    from the command line -- but an UNDECLARED change to any of the three files
    is a failure.
    """
    global checked
    if not FIGURE1_MANIFEST.exists():
        skipped.append("Figure 1 export pairing: "
                       "paper/figures/FIGURE1_MANIFEST.json not present")
        return
    man = json.loads(FIGURE1_MANIFEST.read_text())
    entries = [man["source"]] + list(man["exports"])

    missing = False
    for e in entries:
        f = ROOT / e["path"]
        if not f.exists():
            skipped.append(f"Figure 1 export pairing: {e['path']} not present")
            missing = True
            continue
        actual = _blob(f)
        checked += 1
        if actual != e["blob"]:
            failures.append(
                f"{e['path']} has changed but FIGURE1_MANIFEST.json was not "
                f"updated.\n      on disk:  {actual}\n      recorded: {e['blob']}\n"
                f"      If you edited the source, re-record it and leave "
                f"exports_current false. If you re-exported, follow "
                f"how_to_refresh in that manifest.")
        elif verbose:
            print(f"  ok  Figure 1 blob matches manifest: {e['path']}")
    if missing:
        return

    current = bool(man["exports_current"])
    in_sync = man["source"]["blob"] == man["exports_generated_from_source_blob"]
    checked += 1
    if current and not in_sync:
        failures.append(
            "FIGURE1_MANIFEST.json says exports_current true, but the source "
            "blob does not match exports_generated_from_source_blob. One of "
            "the two is wrong.")
    elif in_sync and not current:
        failures.append(
            "FIGURE1_MANIFEST.json says exports_current false, but the source "
            "blob matches exports_generated_from_source_blob -- the exports "
            "look up to date and nobody said so. Set exports_current true.")
    elif not in_sync:
        skipped.append(
            "Figure 1 exports are STALE and declared so: the PNG/PDF were "
            f"drawn from source blob "
            f"{man['exports_generated_from_source_blob'][:12]}, the source is "
            f"now {man['source']['blob'][:12]}. "
            f"{man.get('stale_reason', '')} Re-export is a manual draw.io step.")
    elif verbose:
        print("  ok  Figure 1 exports are current for the source blob")


BM_RUNS = {
    "concat": ("reports/reviewer_experiments/budget_matched", "baseline_no_forgeas"),
    "gated": ("reports/reviewer_experiments/budget_matched_gated", "gated_baseline"),
}


def _bm_load(kind: str):
    """Per-seed (acc_L1, f1_L1, last_epoch, epochs, patience) of a budget-matched
    rerun, read from the committed metrics/epoch_history/config files."""
    d, row = BM_RUNS[kind]
    out = []
    for s in SEEDS:
        base = ROOT / d / f"{row}_seed{s}" / row
        files = [base / "metrics.json", base / "epoch_history.json",
                 base / "config.json"]
        if not all(f.exists() for f in files):
            return None
        m = json.loads(files[0].read_text())["eval"]["mechsplit"]
        h = json.loads(files[1].read_text())
        c = json.loads(files[2].read_text())
        out.append(dict(acc=float(m["acc_L1"]), f1=float(m["f1_L1"]),
                        last=max(int(e["epoch"]) for e in h),
                        epochs=int(float(str(c.get("epochs")))),
                        patience=int(float(str(c.get("patience"))))))
    return out


def _win(txt: str, anchor: str, n: int) -> str:
    """The ``n`` flattened characters after ``anchor``; empty if absent."""
    flat = _flat(txt)
    i = flat.find(anchor)
    return flat[i:i + n] if i >= 0 else ""


def check_budget_matched(results: str, discussion: str, supp: str,
                         verbose: bool) -> None:
    """Re-derive every number the budget-matched rerun paragraphs state.

    The reruns (concat baseline and gated baseline at 50 epochs, patience 8)
    are the evidence behind 'the AR head effect is established on the concat
    base and not detectable on the gated base'. Inputs are the committed
    per-run files plus reports/ground_truth/; spreads are sample SDs over the
    three seeds, as everywhere else in the paper.
    """
    global checked
    bc, bg = _bm_load("concat"), _bm_load("gated")
    if bc is None or bg is None:
        skipped.append("budget-matched reruns: reports/reviewer_experiments/"
                       "budget_matched*/ per-run files absent; rerun prose "
                       "numbers not checked")
        return
    gt = {r: load("mechsplit", r) for r in
          ("baseline_no_forgeas", "gated_baseline", "ar_baseline",
           "gated_ar_baseline")}
    if any(v is None for v in gt.values()):
        skipped.append("budget-matched reruns: mechsplit ground truth absent")
        return
    col = lambda r, k: np.array([x[k] for x in gt[r]], dtype=float)
    mean = lambda x: float(np.mean(x))
    sd = lambda x: float(np.std(x, ddof=1))
    psd = lambda x, y: float(np.sqrt((sd(x) ** 2 + sd(y) ** 2) / 2))
    pp = lambda x, y: 100 * (mean(x) - mean(y))
    ratio = lambda x, y: (mean(x) - mean(y)) / psd(x, y)

    # The reruns must really be the budget they are described as.
    for name, runs in (("concat", bc), ("gated", bg)):
        checked += 1
        bad = [r for r in runs if (r["epochs"], r["patience"]) != (50, 8)]
        if bad:
            failures.append(f"budget-matched {name} reruns are not all 50/8: "
                            f"{[(r['epochs'], r['patience']) for r in runs]}")
        elif verbose:
            print(f"  ok  budget-matched {name} reruns configured 50/8")

    mA = np.array([r["acc"] for r in bc]); mF = np.array([r["f1"] for r in bc])
    gA = np.array([r["acc"] for r in bg])
    B, G = col("baseline_no_forgeas", "acc_L1"), col("gated_baseline", "acc_L1")
    AR, GAR = col("ar_baseline", "acc_L1"), col("gated_ar_baseline", "acc_L1")
    ARf = col("ar_baseline", "f1_L1_sklearn")
    g6, b6 = np.concatenate([G, gA]), np.concatenate([B, mA])
    one = lambda x: f"{abs(x):.1f}"
    three = lambda x: f"{x:.3f}"

    # --- results.tex: the concat rerun sentence ---------------------------
    w = _win(results, "reran the concat baseline", 1500)
    for want, what in (
            *[(str(r["last"]), f"concat rerun seed {sd_} stop epoch") for sd_, r in zip(SEEDS, bc)],
            (three(mean(mA)), "matched concat acc_L1"),
            (three(mean(B)), "original concat acc_L1"),
            (one(pp(AR, mA)), "AR vs matched acc_L1 pp"),
            (one(ratio(AR, mA)), "AR vs matched acc_L1 SD"),
            (one(pp(ARf, mF)), "AR vs matched f1_L1 pp"),
            (one(ratio(ARf, mF)), "AR vs matched f1_L1 SD")):
        _require("results.tex", w, want, what, verbose)
    checked += 1
    if not all(a > b for a, b in zip(AR, mA)):
        failures.append("results.tex says the AR head beats the matched baseline "
                        "in every seed, but one seed does not")

    # --- results.tex: the gated replicate paragraph -----------------------
    w = _win(results, "Rerunning", 2800)
    for want, what in (
            *[(str(r["last"]), f"gated rerun seed {sd_} stop epoch") for sd_, r in zip(SEEDS, bg)],
            (three(mean(gA)), "matched gated acc_L1"),
            (three(mean(G)), "original gated acc_L1"),
            (one(pp(gA, G)), "gated rerun - original pp"),
            (one(ratio(gA, G)), "gated rerun - original SD"),
            (one(pp(G, B)), "G effect original pp"),
            (one(ratio(G, B)), "G effect original SD"),
            (one(pp(gA, mA)), "G effect rerun pp"),
            (one(ratio(gA, mA)), "G effect rerun SD"),
            (one(pp(g6, b6)), "G effect pooled pp"),
            (one((mean(g6) - mean(b6)) / np.sqrt((sd(g6) ** 2 + sd(b6) ** 2) / 2)),
             "G effect pooled SD"),
            (one(pp(GAR, G)), "AR on gated vs original pp"),
            (one(ratio(GAR, G)), "AR on gated vs original SD"),
            (one(pp(GAR, gA)), "AR on gated vs rerun pp"),
            (one(ratio(GAR, gA)), "AR on gated vs rerun SD"),
            (one(pp(GAR, g6)), "AR on gated pooled pp"),
            *[(one(100 * (a - b)), f"AR on gated paired seed {sd_}")
              for sd_, a, b in zip(SEEDS, GAR, gA)]):
        _require("results.tex", w, want, what, verbose)

    # --- discussion.tex ---------------------------------------------------
    w = _win(discussion, "Matching its baseline", 500)
    for want, what in ((one(pp(AR, mA)), "AR vs matched pp"),
                       (one(ratio(AR, mA)), "AR vs matched SD"),
                       (one(pp(gA, mA)), "gated effect in rerun pair pp"),
                       (one(ratio(gA, mA)), "gated effect in rerun pair SD")):
        _require("discussion.tex", w, want, what, verbose)

    # --- supplementary.tex: convergence section --------------------------
    sec = _win(_section(supp, "sec:supp_convergence"), "We resolved this", 3400)
    for want, what in (
            *[(three(r["acc"]), f"concat rerun seed {s} acc_L1")
              for s, r in zip(SEEDS, bc)],
            *[(three(v), f"original concat seed {s} acc_L1")
              for s, v in zip(SEEDS, B)],
            *[(three(r["acc"]), f"gated rerun seed {s} acc_L1")
              for s, r in zip(SEEDS, bg)],
            *[(str(r["last"]), f"concat rerun seed {s} last epoch")
              for s, r in zip(SEEDS, bc)],
            *[(str(r["last"]), f"gated rerun seed {s} last epoch")
              for s, r in zip(SEEDS, bg)],
            (one(pp(AR, mA)), "AR vs matched pp"),
            (one(ratio(AR, mA)), "AR vs matched SD"),
            (one(pp(gA, G)), "gated rerun - original pp"),
            (one(100 * (GAR[0] - gA[0])), "AR on gated paired seed 42"),
            (one(100 * (GAR[1] - gA[1])), "AR on gated paired seed 43")):
        _require("supplementary.tex", sec, want, what, verbose)



def check_run_scale(results: str, discussion: str, verbose: bool) -> None:
    """The run-to-run scale the AR-head claims are restated against.

    sigma_run is derived exactly as in check_replicate_sd (matched-seed retrains
    of ar_scalar_forgeas in the cofactor ablation). A difference of two 3-run
    means then carries sigma_run * sqrt(2/3); the gated x AR interaction, a
    contrast over four 3-run means, carries sigma_run * sqrt(4/3).
    """
    global checked
    bc = _bm_load("concat")
    pub = load("mechsplit", "ar_scalar_forgeas")
    fresh = {}
    for s in SEEDS:
        p = (COFACTOR_RUN_DIR / f"mechsplit_seed{s}" / "ar_scalar_forgeas"
             / "metrics.json")
        if p.is_file():
            fresh[s] = json.loads(p.read_text())["eval"]["mechsplit"]["acc_L1"]
    gt = {r: load("mechsplit", r) for r in
          ("baseline_no_forgeas", "gated_baseline", "ar_baseline",
           "gated_ar_baseline")}
    if bc is None or pub is None or len(fresh) != 3 or any(v is None for v in gt.values()):
        skipped.append("run-scale restatement: replicate pairs, matched reruns "
                       "or ground truth absent; not checked")
        return
    diffs = [100 * (fresh[s] - pub[i]["acc_L1"]) for i, s in enumerate(SEEDS)]
    sigma = statistics.stdev(diffs) / 2 ** 0.5
    se2, se4 = sigma * (2 / 3) ** 0.5, sigma * (4 / 3) ** 0.5
    col = lambda r: np.array([x["acc_L1"] for x in gt[r]], dtype=float)
    B, G, AR, GAR = (col(r) for r in ("baseline_no_forgeas", "gated_baseline",
                                      "ar_baseline", "gated_ar_baseline"))
    mA = np.array([r["acc"] for r in bc])
    m = np.mean
    r_match = 100 * (m(AR) - m(mA)) / se2
    r_pub = 100 * (m(AR) - m(B)) / se2
    r_int = 100 * ((m(GAR) - m(B)) - (m(AR) - m(B)) - (m(G) - m(B))) / se4

    w = _win(results, "Read against the run-to-run scale", 700)
    for want, what in ((f"{sigma:.2f}", "sigma_run"), (f"{se2:.2f}", "SE of a difference of 3-run means"),
                       (f"{r_match:.1f}", "matched AR margin in SE"),
                       (f"{r_pub:.1f}", "unmatched AR margin in SE")):
        _require("results.tex", w, want, what, verbose)
    w = _win(results, "an interaction of", 400)
    _require("results.tex", w, f"{abs(r_int):.1f}", "interaction in SE", verbose)
    w = _win(results, "matched-seed retrains", 300)
    for d in diffs:
        _require("results.tex", w, f"{abs(d):.2f}", "replicate difference", verbose)
    w = _win(discussion, "Matching its baseline", 600)
    _require("discussion.tex", w, f"{r_match:.1f}", "matched AR margin in SE", verbose)
    checked += 1
    if not (r_match > 2 and r_pub < 2 and abs(r_int) < 2):
        failures.append(
            f"the run-scale sentences assume matched margin > 2 SE, unmatched "
            f"< 2 SE and interaction < 2 SE; got {r_match:.2f}, {r_pub:.2f}, "
            f"{abs(r_int):.2f}")


def check_no_conflict_markers(verbose: bool) -> None:
    """No unresolved merge-conflict markers in the manuscript or its scripts.

    A rebase continued without resolving a conflict commits the markers, and
    none of the numeric guards notices: the numbers are still present in one
    side of the block. A marker is a line that BEGINS with seven '<' or '>'
    followed by a space or end of line, or a line that is exactly seven '='.
    """
    global checked
    hits = []
    for pattern in (f"{PAPER_DIR}/**/*.tex", f"{PAPER_DIR}/*.bib", "scripts/**/*.py",
                    "scripts/**/*.sh"):
        for f in sorted(ROOT.glob(pattern)):
            if not f.is_file():
                continue
            for n, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                bare = line.rstrip()
                if (bare == "=======" or bare == "<<<<<<<" or bare == ">>>>>>>"
                        or line.startswith("<<<<<<< ")
                        or line.startswith(">>>>>>> ")):
                    hits.append(f"{f.relative_to(ROOT)}:{n}")
    checked += 1
    if hits:
        failures.append("unresolved merge-conflict markers at "
                        + ", ".join(hits[:8]) + (" ..." if len(hits) > 8 else ""))
    elif verbose:
        print("  ok  no merge-conflict markers in paper/ or scripts/")



ALPHAFILL_SUMMARY = ROOT / "reports/jbhi_revision/alphafill_leakage_mechsplit_full_summary.txt"


HOMOLOGY_MATCHED = ROOT / "reports/jbhi_revision/homology_matched_stratum_accuracy.csv"


def check_homology_matched(discussion: str, report: str, verbose: bool) -> None:
    """Reweighting sentence in the Discussion and the technical-report paragraph.

    Every figure is recomputed from the committed per-stratum CSV. The claim
    that homology explains only part of the gap fails if the reweighted gap
    reaches zero, and the two caveats are canaries against being edited out.
    """
    import csv
    global checked
    if not HOMOLOGY_MATCHED.is_file():
        failures.append(f"homology-matched: {HOMOLOGY_MATCHED} missing")
        return
    rows = list(csv.DictReader(HOMOLOGY_MATCHED.open()))
    def acc(split, row, group):
        m = [r for r in rows if r["split"] == split and r["row"] == row
             and r["level"] == "acc_L1" and r["group"] == group]
        if len(m) != 1:
            failures.append(f"homology-matched: {split}/{row}/{group} has {len(m)} rows")
            return None
        return float(m[0]["accuracy"])
    dflat, rflat = _flat(discussion), _flat(report)
    rows4 = list(csv.DictReader(HOMOLOGY_CLEAN4.open())) if BMC else rows
    def acc4(split, row, group):
        m = [r for r in rows4 if r["split"] == split and r["row"] == row
             and r["level"] == "acc_L1" and r["group"] == group]
        if len(m) != 1:
            failures.append(f"homology-matched (four-run CLEAN): {split}/{row}/{group} has {len(m)} rows")
            return None
        return float(m[0]["accuracy"])
    for row in ("ar_baseline", "clean"):
        std = acc("standard", row, "ALL")
        raw = acc("mechsplit", row, "ALL")
        rw = acc("mechsplit", row, "REWEIGHTED_TO_STANDARD_SHARES")
        if None in (std, raw, rw):
            continue
        # The technical report describes CLEAN's first run. The BMC Discussion
        # gives CLEAN as the mean of four runs; every other row is unchanged.
        d = (acc4("standard", row, "ALL"), acc4("mechsplit", row, "ALL"),
             acc4("mechsplit", row, "REWEIGHTED_TO_STANDARD_SHARES"))
        if None in d:
            continue
        if row != "clean" and BMC:
            checked += 1
            if any(abs(x - y) > 5e-5 for x, y in zip(d, (std, raw, rw))):
                failures.append(f"homology-matched: {row} differs between the original analysis "
                                f"and the four-run rerun; the rerun did not reproduce it")
        for what, val, val4 in ((f"{row} raw gap", 100 * (std - raw), 100 * (d[0] - d[1])),
                                (f"{row} reweighted gap", 100 * (std - rw), 100 * (d[0] - d[2]))):
            _require("discussion", dflat, f"{val4:.1f}", what, verbose)
            _require("technical_report", rflat, f"{val:.1f}", what, verbose)
        checked += 1
        if std - rw <= 0:
            failures.append(f"homology-matched: {row} reweighted gap is not positive; "
                            "'homology explains part but not all' is no longer supported")
    n = {g: int(r["n_proteins"]) for r in rows for g in [r["group"]]
         if r["split"] == "mechsplit" and r["row"] == "ar_baseline" and r["level"] == "acc_L1"}
    hi = sum(n[g] for g in ("40-50", "50-60", "60-70", "70-90", ">=90"))
    _require("discussion", dflat, str(hi), "MechSplit proteins at >=40% identity", verbose)
    _require("technical_report", rflat, str(hi), "MechSplit proteins at >=40% identity", verbose)
    for where, flat, must in (("discussion", dflat, "does not control training-set size"),
                              ("technical_report", rflat, "does not control training-set size")):
        checked += 1
        if must not in flat:
            failures.append(f"{where}: homology-matched caveat {must!r} was removed")


def check_combined_statements(verbose: bool) -> None:
    """Counts of resolved comparisons, and the supplement table, from the CSV.

    The paper says how many of the 66 comparisons exclude zero under sampling
    error alone and once training variance is included. Those counts are
    recomputed here; the sentence fails to match if a CSV change moves them.
    The supplement's contrast table must equal the one built from the CSV.
    """
    global checked
    if not COMBINED_CI.is_file():
        failures.append(f"{COMBINED_CI.relative_to(ROOT)} missing")
        return
    n, c, b2, nm = combined_counts()
    w = lambda k: _NUMWORD.get(k, str(k))
    src = {name: _flat(PAPER(p).read_text()) for name, p in (
        ("methods", "sections/methods.tex"), ("discussion", "sections/discussion.tex"),
        ("supplement", "supplementary.tex"))}
    ab = ABSTRACT.read_text()
    ab = _flat(ab[ab.index("ABSTRACT-BEGIN"):ab.index("ABSTRACT-END")])
    if BMC:
        res = _flat(PAPER("sections/results.tex").read_text())
        con = _flat(PAPER("sections/conclusions.tex").read_text())
        want = (("results", res, f"Of the {n} comparisons, {w(c)} exclude zero under sampling error alone, {w(nm)} once "
                                 f"training variance is included, and {w(b2)} under the two-stage bootstrap"),
                ("supplement", src["supplement"], f"Of {n} comparisons"),
                ("supplement", src["supplement"], f"{w(c)} exclude zero under sampling error alone and {w(nm)} with"),
                ("supplement", src["supplement"], f"keeps {w(b2)}"),
                ("conclusions", con, f"{w(c)} of our {n} comparisons would have excluded zero, where we count {w(b2)} as resolved"),
                ("abstract", ab, f"Of {n} comparisons, {w(b2)} are resolved under both interval constructions"))
    else:
        want = (("methods", src["methods"], f"Of the {n} comparisons"),
                ("methods", src["methods"], f"{w(c)} exclude zero under sampling error alone and {w(nm)} once"),
                ("discussion", src["discussion"], f"{w(c)} exclude zero under sampling error alone and {w(nm)} once"),
                ("supplement", src["supplement"], f"Of {n} comparisons"),
                ("supplement", src["supplement"], f"{w(c)} exclude zero under sampling error alone and {w(nm)} with"),
                ("supplement", src["supplement"], f"keeps {w(b2)}"),
                ("abstract", ab, f"Of {n} comparisons, {w(nm)} exclude zero"))
    for where, txt, phrase in want:
        checked += 1
        if phrase not in txt:
            failures.append(f"{where}: counts changed or text stale; expected '{phrase}' "
                            f"(total {n}, cluster-only {c}, two-stage {b2}, combined {nm})")
    checked += 1
    if _flat(supp_cluster_table()) not in src["supplement"]:
        failures.append("supplementary.tex: tab:supp_cluster differs from the table built "
                        "from the interval tables (regenerate it)")
    if verbose:
        print(f"  ok  counts {n}/{c}/{b2}/{nm} and supplement table")


def check_alphafill_leakage(discussion: str, verbose: bool) -> None:
    """Limitation (vi): every number must come from the committed audit summary.

    The summary is copied verbatim from the Cheaha run of
    scripts/jbhi_leakage_alphafill.py. Values are compared as absolute numbers;
    a swap between the 'any' and 'null' columns is caught by checking each
    level's pair, and the claim-level guard fails if the match rate does not
    exceed the shuffled null at every level.
    """
    import re
    global checked
    if not ALPHAFILL_SUMMARY.is_file():
        failures.append(f"alphafill: {ALPHAFILL_SUMMARY} missing")
        return
    s = ALPHAFILL_SUMMARY.read_text()
    flat = _flat(discussion)
    def grab(pat):
        m = re.search(pat, s)
        if not m:
            failures.append(f"alphafill: pattern {pat!r} not found in summary")
            return None
        return m.groups()
    cnt = grab(r"test proteins (\d+); with AlphaFill file (\d+); with >=1 source (\d+); "
               r"with >=1 EC-annotated source (\d+)")
    if cnt:
        tot, f_, src, ec = map(int, cnt)
        for v_, what in ((tot, "test proteins"), (f_, "with record"), (src, "with source"),
                         (ec, "EC-annotated")):
            _require("discussion", flat, f"{v_:,}".replace(",", "{,}"), f"AlphaFill {what}", verbose)
        _require("discussion", flat, f"{100 * ec / tot:.1f}", "EC-annotated share of test set", verbose)
        _require("discussion", flat, f"{100 - 100 * ec / tot:.1f}", "uncovered share", verbose)
    pairs = re.findall(r"L(\d): any=([\d.]+)% null=([\d.]+)%", s)
    if len(pairs) != 4:
        failures.append(f"alphafill: expected 4 levels, found {len(pairs)}")
        return
    for lv, a, n in pairs:
        _require("discussion", flat, a, f"AlphaFill L{lv} any-match rate", verbose)
        _require("discussion", flat, n, f"AlphaFill L{lv} shuffled null", verbose)
        checked += 1
        if float(a) <= float(n):
            failures.append(f"alphafill: L{lv} match rate {a} does not exceed null {n}; "
                            "limitation (vi) wording is no longer supported")
    for must in ("reliance, not benefit",
                 "retrained controls that separate the two" if BMC else "have now been run"):
        checked += 1
        if must not in flat:
            failures.append(f"discussion: limitation (vi) lost the phrase {must!r}")
    # The retrained zero/shuffle/noleak controls exist (scripts/cofstudy/
    # PROTOCOL.md). Limitation (vi) said for several revisions that they had
    # not been run; saying so again would be false.
    checked += 1
    if "have not run" in flat:
        failures.append(
            "discussion: limitation (vi) says the retrained controls have not "
            "been run, but the 50-run cofactor study reports them; see "
            "reports/cofactor_study/final/contrasts.csv")


COFACTOR_TT_SUMMARY = ROOT / "reports/jbhi_revision/cofactor_testtime_per_run.csv"
COFACTOR_TT_DELTA = ROOT / "reports/jbhi_revision/cofactor_testtime_delta_ci.csv"


def check_cofactor_testtime(discussion: str, verbose: bool) -> None:
    """Test-time cofactor controls quoted in limitation (vi), against the committed CSVs.

    The zero-control delta and interval, and the range of the three shuffle
    deltas, are re-read from the CSV. The claim-level checks fail if the normal
    pass no longer reproduces the stored predictions, or if any seed's zeroed or
    shuffled accuracy is not below its normal accuracy at acc_L1.
    """
    import csv
    global checked
    for f in (COFACTOR_TT_SUMMARY, COFACTOR_TT_DELTA):
        if not f.is_file():
            failures.append(f"{f.relative_to(ROOT)} missing")
            return
    summ = list(csv.DictReader(COFACTOR_TT_SUMMARY.read_text().splitlines()))
    dl = [r for r in csv.DictReader(COFACTOR_TT_DELTA.read_text().splitlines()) if r["level"] == "acc_L1"]
    flat = _flat(discussion)
    z = [r for r in dl if r["control"] == "zero"][0]
    sh = [float(r["delta_pp_control_minus_normal"]) for r in dl if r["control"].startswith("shuffle")]
    for val, what in ((abs(float(z["delta_pp_control_minus_normal"])), "zero delta"),
                      (abs(float(z["ci_lo_pp"])), "zero CI lo"), (abs(float(z["ci_hi_pp"])), "zero CI hi"),
                      (min(abs(a) for a in sh), "smallest shuffle delta"),
                      (max(abs(a) for a in sh), "largest shuffle delta")):
        _require("discussion", flat, f"{val:.2f}", f"test-time cofactor {what}", verbose)
    seeds = sorted({r["seed"] for r in summ})
    for sd in seeds:
        rows = [r for r in summ if r["seed"] == sd]
        norm = [r for r in rows if r["mode"] == "normal"][0]
        checked += 1
        if float(norm["matches_ground_truth_preds"] or 0) != 1.0:
            failures.append(f"cofactor test-time: seed {sd} normal pass does not reproduce stored predictions")
        n1 = float(norm["acc_L1"])
        zero = [float(r["acc_L1"]) for r in rows if r["mode"] == "zero"][0]
        shuf = [float(r["acc_L1"]) for r in rows if r["mode"].startswith("shuffle")]
        checked += 1
        if not (zero < n1 and sum(shuf) / len(shuf) < n1):
            failures.append(f"cofactor test-time: seed {sd} zeroed/shuffled acc_L1 not below normal; "
                            "'in all three seeds' is no longer supported")
    checked += 1
    if len(seeds) != 3 or not all(float(r["delta_pp_control_minus_normal"]) < 0 for r in dl):
        failures.append("cofactor test-time: expected 3 seeds and all acc_L1 deltas negative")
    if verbose:
        print("  ok  cofactor test-time controls")


def check_cofactor_power(discussion: str, verbose: bool) -> None:
    """The introduction's cofactor qualifier, and the retired power projection.

    Limitation (v) used to close with a sample-size projection: given
    sigma_run and the measured three-seed ON-OFF delta, about N runs per arm
    would be needed to clear two SE and about M for 80 percent power. Those
    runs were done (50 runs, 5 arms x 10 seeds, scripts/cofstudy/PROTOCOL.md),
    so the paragraph now reports an outcome rather than a projection and the
    projection is no longer checked here. check_cofactor_ablation verifies the
    observed paired SD the new statement rests on.

    The introduction qualifier is unaffected and is still checked.
    """
    global checked
    flat = _flat(discussion)

    # The projection must not come back while the study is reported: it was
    # computed from three unseeded runs the protocol treats as history.
    checked += 1
    if "Resolving the contribution is a question of sample size" in flat:
        failures.append(
            "discussion: limitation (v) carries the superseded sample-size "
            "projection from the three-seed study; the 50-run study in "
            "reports/cofactor_study/ answers it")
    elif verbose:
        print("  ok  superseded power projection absent from limitation (v)")
    skipped.append(
        "cofactor power statement: superseded by the 50-run study "
        "(reports/cofactor_study/final/contrasts.csv); the minimum detectable "
        "effect is a noncentral-t inversion and is not re-derived here")

    intro = _flat((PAPER("sections/introduction.tex")).read_text())
    if BMC and "cofactor-dependent classes" not in intro:
        # The BMC Background does not make the per-class claim, so there is
        # nothing for the qualifier to attach to.
        if verbose:
            print("  ok  introduction makes no cofactor-dependent-class claim")
    else:
        _require("introduction.tex",
                 _win(intro, "largest gains in cofactor-dependent classes", 260),
                 "do not attribute to the cofactor stream",
                 "cofactor-dependent-class qualifier", verbose)


# --- Slim supplement (paper/supplementary.tex ALONE) ------------------------
# main() concatenates technical_report.tex + supplementary.tex, and _section()
# returns the FIRST match, so every section-scoped "supplementary.tex" guard
# above actually reads the technical report. The 2026-11-29 audit found four
# defects in the slim supplement that passed for that reason (an "exact-match"
# label on an acc_L1 drop, a misdescribed CLEAN variance term, an AR-run count
# of 22 against 24 scored runs, and a cited source file git does not track).
# Everything below reads supplementary.tex only and re-derives each number
# from a tracked artifact.

SLIM = PAPER("supplementary.tex")
MCSA_ENTRIES = ROOT / "data/processed/mechsplit/mcsa_entries.json"
EPOCH_BUDGET = ROOT / "reports/epoch_budget/summary.json"
GRAPHEC_DIFF = ROOT / "reports/graphec_baseline/graphec_standard_diffusion.json"
GRAPHEC_LOG = ROOT / "reports/graphec_featuregen_mechsplit.log"
# Paths under these prefixes are distributed by scripts/download_data.sh, not
# committed, and the supplement says so where it cites them.
SLIM_PATH_EXEMPT = ("data/enzymeforge/processed/",)


def _thou(n: int) -> str:
    """LaTeX thousands separator as the paper writes it: 28{,}335."""
    return f"{n:,}".replace(",", "{,}")


def _slim_fail(msg: str) -> None:
    global checked
    checked += 1
    failures.append("supplementary.tex (slim): " + msg)


def _slim_ok(cond: bool, msg: str, verbose: bool, ok_msg: str) -> None:
    global checked
    if not cond:
        _slim_fail(msg)
        return
    checked += 1
    if verbose:
        print(f"  ok  slim {ok_msg}")


def check_slim_supplement(verbose: bool) -> None:
    """Every number and canary in the 3-page supplement, from that file alone."""
    import subprocess
    from collections import Counter

    slim = SLIM.read_text()
    W = "supplementary.tex (slim)"
    sec = lambda lab: _section(slim, lab)

    # ---- S1 MechSplit construction ------------------------------------
    s1 = sec("sec:supp_mechsplit")
    ents = json.loads(MCSA_ENTRIES.read_text())
    ecs = Counter(e["ec_number"] for e in ents)
    multi = {k: v for k, v in ecs.items() if v > 1}
    sole = sum(1 for v in ecs.values() if v == 1)
    hom = json.loads(HOMOLOGY.read_text())["regimes"]
    ms = hom["full_length"]["splits"]["mechsplit"]
    st_ = hom["full_length"]["splits"]["standard"]
    ntr = json.loads((ROOT / "reports/ablation_sweep_mechsplit/baseline_no_forgeas/"
                      "metrics.json").read_text())["num_train_records"]
    for want, what in ((_thou(len(ents)), "M-CSA entries"),
                       (str(len(ecs)), "EC classes of M-CSA entries"),
                       (str(len(multi)), "ECs with more than one entry"),
                       (str(sum(multi.values())), "entries in multi-entry ECs"),
                       (str(sole), "sole-entry entries"),
                       (f"{100 * sole / len(ents):.1f}", "sole-entry share"),
                       (_thou(ms["n_train"] + ms["n_test"]), "expanded proteins"),
                       (_thou(ms["n_train"]), "MechSplit training proteins"),
                       (_thou(ms["n_test"]), "MechSplit test proteins"),
                       (_thou(ntr), "post-filter training records")):
        _require(W + " S1", s1, want, what, verbose)

    # ---- S4 training convergence ----------------------------------------
    s4 = sec("sec:supp_convergence")
    eb = json.loads(EPOCH_BUDGET.read_text())["runs"]
    ar_cfg, nonar = 0, Counter()
    for split in eb.values():
        for row, d in split.items():
            for s, r in d["seeds"].items():
                if not r or r.get("config_epochs") is None:
                    continue
                if d["has_ar_head"]:
                    ar_cfg += 1
                else:
                    nonar[(r["config_epochs"], r["config_patience"])] += 1
    ar_scored = sum(1 for sp in ("standard", "mechsplit")
                    for p in (GT / sp).glob("*_seed4?.json")
                    if p.name.startswith(("ar_", "gated_ar_")))
    _require(W + " S4", s4, str(ar_cfg), "AR runs with a preserved config", verbose)
    if ar_scored != ar_cfg:
        # The section must state the scored total too, not imply ar_cfg is all.
        # Anchored: a bare "24" already occurs in "35, 24 and 22".
        _slim_ok(f"{ar_scored} in total" in s4,
                 f"does not state that {ar_scored} AR runs are scored in total",
                 verbose, f"S4 {ar_scored} AR runs in total")
        _slim_ok(f"All {ar_cfg} AR runs train" not in s4,
                 f"says 'All {ar_cfg} AR runs' but {ar_scored} AR runs are scored",
                 verbose, "AR run count qualified")
    _require(W + " S4", s4, str(sum(nonar.values())), "non-AR runs", verbose)
    words = {1: "one", 6: "six", 11: "11"}
    for (ep, _pat), n in nonar.items():
        _require(W + " S4", s4, str(ep), f"non-AR ceiling {ep}", verbose)
        _slim_ok(re.search(rf"\b{words.get(n, n)}\b", s4) is not None,
                 f"non-AR count {n} at {ep} epochs not stated", verbose,
                 f"S4 {n} non-AR runs at {ep}")
    msr = eb["mechsplit"]
    for row in ("ar_baseline", "baseline_no_forgeas"):
        for s in SEEDS:
            _require(W + " S4", s4, str(msr[row]["seeds"][str(s)]["last_epoch"]),
                     f"{row} seed {s} last epoch", verbose)
    bc = _bm_load("concat")
    if bc is None:
        skipped.append("slim S4: budget-matched concat rerun files absent")
    else:
        for s, r in zip(SEEDS, bc):
            _require(W + " S4", s4, str(r["last"]), f"concat rerun seed {s} stop", verbose)
            _require(W + " S4", s4, f"{r['acc']:.3f}", f"concat rerun seed {s} acc_L1", verbose)
        for s in SEEDS:
            v = json.loads((GT / "mechsplit" / f"baseline_no_forgeas_seed{s}.json")
                           .read_text())["acc_L1"]
            _require(W + " S4", s4, f"{v:.3f}", f"original concat seed {s} acc_L1", verbose)

    # ---- S5 homology table and prose -----------------------------------
    s5 = sec("sec:supp_seqid")
    tab = _flat(tabular(slim, "tab:supp_homology"))
    for rkey in ("full_length", "local"):
        for split in ("standard", "mechsplit"):
            d = hom[rkey]["splits"][split]
            for key in ("frac_test_with_hit", "frac_test_identity_ge_30",
                        "frac_test_identity_ge_50"):
                _require(W + " Table S1", tab, f"{100 * d[key]:.1f}",
                         f"{rkey}/{split}/{key}", verbose)
            _require(W + " Table S1", tab, f"{100 * d['median_identity_of_hits']:.1f}",
                     f"{rkey}/{split}/median identity", verbose)
    for want, what in ((hom.get("mmseqs_version", ""), "MMseqs2 release"),
                       (str(hom.get("sensitivity", "")), "MMseqs2 sensitivity"),
                       (_thou(st_["n_train"]), "standard training size")):
        _require(W + " S5", s5, want, what, verbose)
    cs, cm = clean_mean("standard", "acc_L1"), clean_mean("mechsplit", "acc_L1")
    drop = f"{100 * (cs - cm):.1f}"
    _require(W + " S5", s5, drop, "CLEAN acc_L1 drop standard->MechSplit", verbose)
    i = s5.find(drop)
    near = s5[max(0, i - 40): i + 80] if i >= 0 else ""
    _slim_ok("exact-match" not in near and "exact match" not in near,
             f"the {drop} pp drop is CLEAN's acc_L1 drop, but it is labelled exact-match",
             verbose, f"S5 {drop} pp labelled as acc_L1")

    # ---- S6 provenance --------------------------------------------------
    s6 = sec("sec:supp_provenance")
    res = json.loads(SUBSETS.read_text())["results"]
    N_, P_ = "NEW-392 (AlphaFold + cofactors)", "Price-149 (ESMFold + zero cofactors)"
    g = lambda r, sub, m: res[r][sub][m]["mean"] if isinstance(res[r][sub][m], dict) \
        else res[r][sub][m]
    cd = g("CLEAN", N_, "accuracy") - g("CLEAN", P_, "accuracy")
    ratios = [(g(r, N_, "accuracy") - g(r, P_, "accuracy")) / cd
              for r in res if r != "CLEAN"]
    full = "EF + G + AR + FA"
    for want, what in (
            (f"{100 * cd:.1f}", "CLEAN subset drop"),
            (f"{min(ratios):.2f}", "smallest EF/CLEAN drop ratio"),
            (f"{max(ratios):.2f}", "largest EF/CLEAN drop ratio"),
            (f"{abs(100 * (g(full, P_, 'accuracy') - g('CLEAN', P_, 'accuracy'))):.1f}",
             "full model Price-149 accuracy gap"),
            (f"{abs(100 * (g(full, P_, 'macro_f1') - g('CLEAN', P_, 'macro_f1'))):.1f}",
             "full model Price-149 macro-F1 gap")):
        _require(W + " S6", s6, want, what, verbose)
    lead = all(g(full, N_, m) > g("CLEAN", N_, m)
               for m in ("accuracy", "macro_f1", "acc_L1", "f1_L1"))
    _slim_ok(lead or "all four metrics" not in s6,
             "claims the full model leads CLEAN on all four NEW-392 metrics; it does not",
             verbose, "S6 NEW-392 lead on all four metrics")

    # Server-only evidence (data/enzymeforge/processed is not in this checkout).
    # Recorded from paper/revision_jbhi/supp_server_evidence{,2,3}.py run on the
    # server 2026-11-30; rerun those scripts if the processed pickles change.
    for want, what in (("382", "NEW-392 proteins with AlphaFold-DB headers"),
                       ("280", "NEW-392 proteins with a non-zero descriptor")):
        _require(W + " S6 (server evidence)", s6, want, what, verbose)
    _slim_ok(re.search(r"\b387 carry AlphaFold", s6) is None,
             "says 387 NEW-392 proteins carry AlphaFold models; the server count is "
             "382 (5 ESMFold, 5 of unrecorded source)", verbose, "S6 AlphaFold count")
    prov = s1[s1.find("Provenance"):]
    _require(W + " S1 (server evidence)", prov, "502",
             "clusters from the surviving mechsplit.py at its default threshold", verbose)
    _slim_ok("originally produced the split is not preserved" not in prov,
             "says the split script is not preserved; a later uncommitted clustering "
             "script survives and must be disclosed", verbose, "S1 provenance disclosure")

    # ---- S7 variance wording (counts/table are in check_combined_statements)
    s7 = sec("sec:supp_significance") + " " + _flat(
        slim[slim.find("\\begin{table*}"):])
    _slim_ok(re.search(r"carr(y|ies) no training-variance term", s7) is None,
             "says comparisons with CLEAN carry no training-variance term; the "
             "EnzymeForge arm's seed variance is included, only CLEAN's is absent",
             verbose, "S7 CLEAN variance wording")

    # ---- S8 GraphEC -------------------------------------------------------
    s8 = sec("sec:supp_graphec")
    gacc = json.loads(GRAPHEC_DIFF.read_text())["by_lambda"]["1"]["accuracy"]
    m_ = re.search(r"Feature coverage: (\d+)/(\d+) \(([\d.]+)%\)", GRAPHEC_LOG.read_text())
    _require(W + " S8", s8, f"{gacc:.3f}", "GraphEC accuracy at lambda=1", verbose)
    ncls = json.loads((ROOT / "reports/ablation_sweep_mechsplit/baseline_no_forgeas/"
                       "metrics.json").read_text())["num_ec_classes"]
    _require(W + " S8", s8, _thou(ncls), "CLEAN label space", verbose)
    if m_:
        for want, what in ((m_.group(1), "GraphEC feature coverage n"),
                           (_thou(int(m_.group(2))), "GraphEC feature coverage N"),
                           (m_.group(3), "GraphEC feature coverage %")):
            _require(W + " S8", s8, want, what, verbose)
    else:
        _slim_fail("GraphEC feature-coverage line not found in the log")

    # ---- Every supplement table is cited --------------------------------
    cite_src = slim + "".join(p.read_text() for p in (PAPER("sections")).glob("*.tex")) \
        + (PAPER("main.tex")).read_text()
    for lab in re.findall(r"\\label\{(tab:[^}]+)\}", slim):
        _slim_ok(re.search(r"\\ref\{" + re.escape(lab) + r"\}", cite_src) is not None,
                 f"Table {lab} is never cited (IEEE requires every table to be cited)",
                 verbose, f"{lab} cited")

    # ---- Every \path{} in the supplement is tracked (any directory) ------
    paths = sorted({p.replace("\\_", "_") for p in re.findall(r"\\path\{([^}]+)\}", slim)})
    paths = [p for p in paths if not p.startswith(SLIM_PATH_EXEMPT)]
    try:
        out = subprocess.run(["git", "ls-files", "--", *paths], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        skipped.append(f"slim cited-path check: git unavailable ({exc})")
        return
    if out.returncode != 0:
        skipped.append("slim cited-path check: not a git work tree")
        return
    tracked = out.stdout.split()
    for p in paths:
        hit = any(t == p or t.startswith(p.rstrip("/") + "/") for t in tracked)
        _slim_ok(hit, f"cites {p}, which git does not track", verbose, f"path {p} tracked")


def main() -> int:
    if sys.platform == "win32" and not sys.flags.utf8_mode:
        import subprocess                                  # result logs are UTF-8; cp1252 cannot read them
        return subprocess.call([sys.executable, "-X", "utf8", *sys.argv])
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--paper", default="paper_bmc",
                    help="manuscript folder to check: paper_bmc (default) or paper")
    args = ap.parse_args()

    if not GT.exists():
        print(f"ERROR: {GT.relative_to(ROOT)} missing. Run "
              f"scripts/recompute_ground_truth.py first.")
        return 1

    tex = (PAPER("sections/results.tex")).read_text()
    check_table(tex, "tab:standard", STANDARD_ROWS, STANDARD_COLS, "standard", args.verbose)
    check_table(tex, "tab:mechsplit", MECHSPLIT_ROWS, MECHSPLIT_COLS, "mechsplit", args.verbose)
    check_ablation(tex, args.verbose)
    # check_graphec_row retired with the GraphEC row of Table 1 (J-BHI revision)
    check_clean_rows(tex, args.verbose)
    check_trivial_floors(tex, args.verbose)
    check_abstract(args.verbose)
    check_cluster_prose(tex, args.verbose)
    check_clean4_prose(tex, args.verbose)
    check_forgeas_overlap(args.verbose)
    check_resolved_standard(args.verbose)
    check_controls(tex, args.verbose)
    check_new_abstract(args.verbose)

    # The full supplement now lives in paper/technical_report.tex (J-BHI page
    # limit); the slim supplementary.tex is appended so section lookups hit
    # the full text first.
    supp = ((PAPER("technical_report.tex")).read_text() + "\n"
            + (PAPER("supplementary.tex")).read_text())
    check_supp_table(supp, "tab:supp_sweep_standard", SUPP_STANDARD_COLS,
                     "standard", args.verbose)
    check_supp_table(supp, "tab:supp_sweep_mechsplit", SUPP_MECHSPLIT_COLS,
                     "mechsplit", args.verbose)

    check_convergent(tex, supp, ABSTRACT.read_text(),
                     (PAPER("sections/introduction.tex")).read_text(),
                     args.verbose)
    check_training_sizes((PAPER("sections/methods.tex")).read_text(),
                         tex, args.verbose)

    # Round-5 additions: the regions round 4 found defects in.
    check_provenance_table(supp, args.verbose)
    check_epoch_budget(supp, args.verbose)
    check_discussion_margins(args.verbose)
    check_cofactor_ablation(args.verbose)
    check_replicate_sd(args.verbose)
    check_homology_table(supp, args.verbose)
    check_cofactor_coverage(supp, args.verbose)
    check_prose_numbers(supp, (PAPER("sections/methods.tex")).read_text(),
                        tex, args.verbose)
    check_round5b_numbers((PAPER("sections/methods.tex")).read_text(),
                          supp, args.verbose)
    check_budget_matched(tex, _disc_text(), supp, args.verbose)
    check_run_scale(tex, _disc_text(), args.verbose)
    check_no_conflict_markers(args.verbose)
    check_cofactor_power(_disc_text(), args.verbose)
    check_alphafill_leakage(_disc_text(), args.verbose)
    check_combined_statements(args.verbose)
    check_slim_supplement(args.verbose)
    check_cofactor_testtime(_disc_text(), args.verbose)
    check_homology_matched(_disc_text(),
                           (PAPER("technical_report.tex")).read_text(), args.verbose)
    check_cited_paths_are_tracked({
        "results.tex": tex,
        "supplementary.tex": supp,
        "main.tex": ABSTRACT.read_text(),
        "methods.tex": (PAPER("sections/methods.tex")).read_text(),
        "discussion.tex": DISCUSSION.read_text(),
        "introduction.tex": (PAPER("sections/introduction.tex")).read_text(),
    }, args.verbose)

    check_figure1_against_code(args.verbose)
    check_figure1_exports_current(args.verbose)
    check_superseded_docx(args.verbose)
    check_docx_scripts(args.verbose)
    check_docx_baseline_rows(args.verbose)

    print(f"\nchecked {checked} values in {PAPER_DIR}/ against the result files")
    if skipped:
        print(f"{len(skipped)} SKIPPED (evidence not in this checkout):")
        for s_ in skipped:
            print(f"  - {s_}")
    if relocated:
        print(f"{len(relocated)} found outside the passage the earlier layout kept them in "
              f"(--verbose lists them)")
        if args.verbose:
            for r_ in relocated:
                print(f"  - {r_}")
    if not_stated:
        print(f"{len(not_stated)} NOT STATED in this manuscript (claims of the earlier layout):")
        for n_ in not_stated:
            print(f"  - {n_}")
    if failures:
        print(f"{len(failures)} MISMATCH(ES):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("all EnzymeForge table cells match the ground truth")
    return 0


if __name__ == "__main__":
    sys.exit(main())
