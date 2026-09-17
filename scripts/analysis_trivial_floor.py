#!/usr/bin/env python3
"""Constant-predictor (modal-class) accuracy floors for the MechSplit test set.

Why this exists
---------------
results.tex compares acc_L3 against a most-frequent-class predictor (0.147) but
makes no such comparison at L1 or L2 -- the two levels the paper's claims rest
on. At L2 that comparison matters: retrained CLEAN's acc_L2 = 0.202 sits at or
below the floor computed here. This script re-derives the floors from committed
artifacts so the numbers in Table 2 cannot drift.

Source of truth
---------------
reports/per_ec_breakdown/mechsplit/*_summary.json. Each file records, per class,
the ground-truth `total_support` at L1 and L2. Those supports are a property of
the test set, not of the model, so every configuration must report the same
vector -- this script asserts that rather than trusting one file.

L3 is NOT computable from committed artifacts: per_ec_breakdown carries L1/L2
only, and reports/ground_truth/mechsplit/*.json carries aggregate metrics with
no per-protein labels. It is emitted as null and must be filled by a pass over
the saved per-protein MechSplit predictions, which live outside the repo.

Usage:
    python scripts/analysis_trivial_floor.py
    python scripts/analysis_trivial_floor.py --out reports/trivial_floor/summary.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PER_EC = ROOT / "reports" / "per_ec_breakdown" / "mechsplit"
DEFAULT_OUT = ROOT / "reports" / "trivial_floor" / "summary.json"
LEVELS = ("L1", "L2")


def _rel(path: Path) -> str:
    """Repo-relative path when possible, absolute otherwise (tolerates --per-ec-dir
    pointing outside the checkout)."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def supports(path: Path, level: str) -> dict[str, int]:
    """Ground-truth support per class, dropping zero-support entries.

    The per-class files are keyed over y_true union y_pred, so the CLASS SET
    varies by model: a class the model predicted but that is absent from the
    test set appears with total_support 0. Those entries are not test-set
    properties and are excluded, which is what makes the vector comparable
    across configurations.
    """
    block = json.loads(path.read_text())[level]
    return {cls: int(v["total_support"]) for cls, v in block.items()
            if int(v["total_support"]) > 0}


def floors(per_ec_dir: Path) -> dict:
    files = sorted(per_ec_dir.glob("*_summary.json"))
    if not files:
        raise SystemExit(f"no *_summary.json under {per_ec_dir}")

    out: dict = {
        "split": "mechsplit",
        "source": _rel(per_ec_dir) + "/*_summary.json",
        "n_configs_agreeing": len(files),
    }
    n_test = None
    for level in LEVELS:
        ref = supports(files[0], level)
        for f in files[1:]:
            got = supports(f, level)
            if got != ref:
                raise SystemExit(
                    f"{level} ground-truth supports differ between "
                    f"{files[0].name} and {f.name}: nonzero supports are a "
                    f"property of the test set and must be identical"
                )
        total = sum(ref.values())
        if n_test is None:
            n_test = total
        elif total != n_test:
            raise SystemExit(f"{level} supports sum to {total}, L1 summed to {n_test}")
        modal, support = Counter(ref).most_common(1)[0]
        out[level] = {
            "modal_class": modal,
            "support": support,
            "n_classes_with_support": len(ref),
            "floor_acc": round(support / total, 4),
        }
    out["n_test"] = n_test
    out["L3"] = {
        "modal_class": None,
        "support": None,
        "floor_acc": None,
        "note": "not derivable from committed artifacts; requires the saved "
                "per-protein MechSplit predictions. results.tex currently "
                "quotes 0.147 from an unpreserved computation.",
    }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-ec-dir", type=Path, default=DEFAULT_PER_EC)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args()

    result = floors(a.per_ec_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")

    print(f"wrote {a.out}")
    for level in LEVELS:
        d = result[level]
        print(f"  {level}: modal class {d['modal_class']!r} "
              f"support {d['support']}/{result['n_test']} "
              f"-> floor acc {d['floor_acc']}")
    print(f"  L3: null ({result['L3']['note'].split(';')[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
