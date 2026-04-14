"""
Statistical significance testing module for EnzymeForge.

Provides paired bootstrap tests, seed aggregation, Wilcoxon signed-rank
tests, confidence intervals, and the 8 key comparisons from the paper plan.

Usage as a script:
    python -m enzymeforge.evaluate.statistics --results-dir ./results --output significance.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Paired bootstrap test
# ---------------------------------------------------------------------------

def paired_bootstrap_test(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    targets: torch.Tensor,
    metric_fn: Optional[Callable[[torch.Tensor, torch.Tensor], float]] = None,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap significance test comparing two models.

    Resamples (with replacement) paired predictions from model A and model B,
    computes the per-sample metric delta, and derives a two-sided p-value plus
    a 95 % confidence interval for the difference (B - A).

    Parameters
    ----------
    logits_a : torch.Tensor
        Predictions (logits or probabilities) from model A, shape ``(N, C)``.
    logits_b : torch.Tensor
        Predictions from model B, same shape as *logits_a*.
    targets : torch.Tensor
        Ground-truth labels, shape ``(N,)``.
    metric_fn : callable, optional
        ``metric_fn(logits, targets) -> float``.  Defaults to macro-averaged
        accuracy (argmax correctness averaged over classes).
    n_bootstrap : int
        Number of bootstrap iterations.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        ``{"observed_delta": float, "p_value": float,
          "ci_lower": float, "ci_upper": float, "n_bootstrap": int}``
    """
    if metric_fn is None:
        metric_fn = _default_macro_accuracy

    logits_a = logits_a.detach().cpu()
    logits_b = logits_b.detach().cpu()
    targets = targets.detach().cpu()

    n_samples = logits_a.shape[0]
    assert logits_b.shape[0] == n_samples and targets.shape[0] == n_samples, (
        "logits_a, logits_b, and targets must have the same number of samples"
    )

    observed_a = metric_fn(logits_a, targets)
    observed_b = metric_fn(logits_b, targets)
    observed_delta = float(observed_b - observed_a)

    rng = torch.Generator().manual_seed(seed)
    deltas = torch.zeros(n_bootstrap, dtype=torch.float64)

    for i in range(n_bootstrap):
        idx = torch.randint(0, n_samples, (n_samples,), generator=rng)
        score_a = metric_fn(logits_a[idx], targets[idx])
        score_b = metric_fn(logits_b[idx], targets[idx])
        deltas[i] = score_b - score_a

    # Two-sided p-value: fraction of bootstrap deltas at least as extreme as
    # observed delta (under the shifted null where delta == 0).
    shifted = deltas - deltas.mean()
    p_value = float((shifted.abs() >= abs(observed_delta)).float().mean())
    p_value = max(p_value, 1.0 / n_bootstrap)  # floor at 1/n_bootstrap

    ci_lower = float(torch.quantile(deltas, 0.025))
    ci_upper = float(torch.quantile(deltas, 0.975))

    return {
        "observed_delta": observed_delta,
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_bootstrap": n_bootstrap,
    }


def _default_macro_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Macro-averaged accuracy (mean per-class accuracy)."""
    preds = logits.argmax(dim=-1)
    classes = targets.unique()
    if len(classes) == 0:
        return 0.0
    per_class = []
    for c in classes:
        mask = targets == c
        if mask.sum() > 0:
            per_class.append(float((preds[mask] == c).float().mean()))
    return float(np.mean(per_class)) if per_class else 0.0


# ---------------------------------------------------------------------------
# 2. Aggregate results across seeds
# ---------------------------------------------------------------------------

def aggregate_seeds(
    results_dir: str | Path,
    pattern: str = "*.json",
) -> pd.DataFrame:
    """Read JSON result files across seeds and compute summary statistics.

    Each JSON file is expected to contain at least ``variant``, ``split``,
    ``seed``, and one or more metric keys (e.g. ``macro_f1``, ``accuracy``).

    Parameters
    ----------
    results_dir : str or Path
        Directory containing per-seed JSON result files.
    pattern : str
        Glob pattern for result files.

    Returns
    -------
    pd.DataFrame
        One row per (variant, split) with columns for mean, std, and 95 %
        confidence interval bounds for every metric found.
    """
    results_dir = Path(results_dir)
    files = sorted(results_dir.glob(pattern))
    if not files:
        logger.warning("No files matching '%s' in %s", pattern, results_dir)
        return pd.DataFrame()

    records: List[Dict[str, Any]] = []
    for fp in files:
        with open(fp, "r") as f:
            data = json.load(f)
        # Support both flat dicts and lists of dicts
        if isinstance(data, list):
            records.extend(data)
        else:
            records.append(data)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    group_cols = [c for c in ("variant", "split") if c in df.columns]
    if not group_cols:
        logger.warning("JSON files lack 'variant'/'split' keys; returning raw frame")
        return df

    metric_cols = [
        c for c in df.columns if c not in group_cols + ["seed", "epoch", "step"]
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    agg_rows: List[Dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: Dict[str, Any] = dict(zip(group_cols, keys))
        row["n_seeds"] = len(grp)
        for m in metric_cols:
            vals = grp[m].dropna().values
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci_lo, ci_hi = compute_confidence_interval(vals.tolist())
            row[f"{m}_ci_lower"] = ci_lo
            row[f"{m}_ci_upper"] = ci_hi
        agg_rows.append(row)

    return pd.DataFrame(agg_rows)


# ---------------------------------------------------------------------------
# 3. Wilcoxon signed-rank test across seeds
# ---------------------------------------------------------------------------

def wilcoxon_across_seeds(
    results_a: List[float],
    results_b: List[float],
    metric: str = "macro_f1",
) -> Dict[str, Any]:
    """Wilcoxon signed-rank test on paired seed-level metric values.

    Parameters
    ----------
    results_a : list of float
        Metric values for variant A across seeds (length >= 5 recommended).
    results_b : list of float
        Metric values for variant B, same length as *results_a*.
    metric : str
        Name of the metric (used only in the returned dict for clarity).

    Returns
    -------
    dict
        ``{"metric": str, "statistic": float, "p_value": float,
          "mean_a": float, "mean_b": float, "mean_delta": float,
          "n_seeds": int, "significant_at_005": bool}``
    """
    a = np.asarray(results_a, dtype=np.float64)
    b = np.asarray(results_b, dtype=np.float64)
    assert len(a) == len(b), "results_a and results_b must have the same length"

    diffs = b - a

    # If all differences are zero the test is undefined
    if np.allclose(diffs, 0.0):
        return {
            "metric": metric,
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "mean_delta": 0.0,
            "n_seeds": len(a),
            "significant_at_005": False,
        }

    stat, p = stats.wilcoxon(a, b, alternative="two-sided")

    return {
        "metric": metric,
        "statistic": float(stat),
        "p_value": float(p),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_delta": float(diffs.mean()),
        "n_seeds": len(a),
        "significant_at_005": float(p) < 0.05,
    }


# ---------------------------------------------------------------------------
# 4. Confidence interval via t-distribution
# ---------------------------------------------------------------------------

def compute_confidence_interval(
    values: List[float],
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Compute a confidence interval from a list of values using the t-distribution.

    Parameters
    ----------
    values : list of float
        Sample values (e.g. metric scores across seeds).
    confidence : float
        Confidence level, default 0.95 for a 95 % CI.

    Returns
    -------
    tuple of (float, float)
        ``(ci_lower, ci_upper)``
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 2:
        mean = float(arr.mean()) if n == 1 else 0.0
        return (mean, mean)

    mean = float(arr.mean())
    se = float(stats.sem(arr))
    h = se * float(stats.t.ppf((1 + confidence) / 2.0, df=n - 1))
    return (mean - h, mean + h)


# ---------------------------------------------------------------------------
# 5. Run the 8 key comparisons from the paper plan
# ---------------------------------------------------------------------------

# Descriptive labels for each comparison
KEY_COMPARISONS: List[Dict[str, str]] = [
    {
        "id": "1",
        "variant_a": "baseline",
        "variant_b": "v3_crossattn",
        "split": "standard",
        "label": "baseline vs v3_crossattn (cofactor effect)",
    },
    {
        "id": "2",
        "variant_a": "baseline",
        "variant_b": "enzymeforge",
        "split": "standard",
        "label": "baseline vs enzymeforge (minimal cofactor)",
    },
    {
        "id": "3",
        "variant_a": "enzymeforge",
        "variant_b": "v3_crossattn",
        "split": "standard",
        "label": "enzymeforge vs v3_crossattn (cross-attention effect)",
    },
    {
        "id": "4",
        "variant_a": "v3_crossattn",
        "variant_b": "v3_film",
        "split": "standard",
        "label": "v3_crossattn vs v3_film (arch comparison)",
    },
    {
        "id": "5",
        "variant_a": "v3_crossattn",
        "variant_b": "v3_full",
        "split": "standard",
        "label": "v3_crossattn vs v3_full (diminishing returns?)",
    },
    {
        "id": "6",
        "variant_a": "v3_crossattn_standard",
        "variant_b": "v3_crossattn_mechsplit",
        "split": None,
        "label": "v3_crossattn: standard vs MechSplit (degradation)",
        "variant_a_raw": "v3_crossattn",
        "variant_b_raw": "v3_crossattn",
        "split_a": "standard",
        "split_b": "mechsplit",
    },
    {
        "id": "7",
        "variant_a_raw": "baseline",
        "variant_b_raw": "baseline",
        "split_a": "standard",
        "split_b": "mechsplit",
        "split": None,
        "label": "baseline: standard vs MechSplit (degradation)",
    },
    {
        "id": "8",
        "variant_a_raw": "mechsplit",
        "variant_b_raw": "matched_frequency",
        "split_a": "mechsplit",
        "split_b": "matched_frequency",
        "split": None,
        "label": "MechSplit vs matched-frequency (mechanism vs rarity)",
    },
]


def _extract_seed_metrics(
    records: List[Dict[str, Any]],
    variant: str,
    split: str,
    metric: str,
) -> List[float]:
    """Pull per-seed metric values for a given (variant, split) pair."""
    vals = []
    for r in records:
        v = r.get("variant", "")
        s = r.get("split", "")
        if v == variant and s == split and metric in r:
            vals.append(float(r[metric]))
    vals.sort()  # deterministic ordering by value
    return vals


def run_all_significance_tests(
    results_dir: str | Path,
    output_path: str | Path | None = None,
    metric: str = "macro_f1",
    pattern: str = "*.json",
) -> List[Dict[str, Any]]:
    """Run the 8 key significance comparisons from the EnzymeForge paper plan.

    For each comparison the function attempts a Wilcoxon signed-rank test
    (if at least 5 paired seeds are available) and reports mean/std/CI for
    both sides.

    Parameters
    ----------
    results_dir : str or Path
        Directory with per-seed JSON result files.
    output_path : str or Path or None
        If given, write a JSON report to this path.
    metric : str
        Metric key to use for comparisons.
    pattern : str
        Glob pattern for result files.

    Returns
    -------
    list of dict
        One entry per comparison with Wilcoxon results and descriptive info.
    """
    results_dir = Path(results_dir)
    files = sorted(results_dir.glob(pattern))
    records: List[Dict[str, Any]] = []
    for fp in files:
        with open(fp, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            records.extend(data)
        else:
            records.append(data)

    if not records:
        logger.warning("No result records found in %s", results_dir)
        return []

    report: List[Dict[str, Any]] = []

    for comp in KEY_COMPARISONS:
        entry: Dict[str, Any] = {
            "id": comp["id"],
            "label": comp["label"],
            "metric": metric,
        }

        # Determine variant/split for each side
        if comp.get("split") is not None:
            # Same split, different variants
            va = comp["variant_a"]
            vb = comp["variant_b"]
            sa = sb = comp["split"]
        else:
            # Cross-split or cross-variant+split comparison
            va = comp.get("variant_a_raw", comp.get("variant_a", ""))
            vb = comp.get("variant_b_raw", comp.get("variant_b", ""))
            sa = comp.get("split_a", "standard")
            sb = comp.get("split_b", "standard")

        vals_a = _extract_seed_metrics(records, va, sa, metric)
        vals_b = _extract_seed_metrics(records, vb, sb, metric)

        entry["variant_a"] = va
        entry["split_a"] = sa
        entry["variant_b"] = vb
        entry["split_b"] = sb
        entry["n_seeds_a"] = len(vals_a)
        entry["n_seeds_b"] = len(vals_b)

        if vals_a:
            ci_a = compute_confidence_interval(vals_a)
            entry["mean_a"] = float(np.mean(vals_a))
            entry["std_a"] = float(np.std(vals_a, ddof=1)) if len(vals_a) > 1 else 0.0
            entry["ci_a"] = list(ci_a)
        else:
            entry["mean_a"] = None
            entry["std_a"] = None
            entry["ci_a"] = None

        if vals_b:
            ci_b = compute_confidence_interval(vals_b)
            entry["mean_b"] = float(np.mean(vals_b))
            entry["std_b"] = float(np.std(vals_b, ddof=1)) if len(vals_b) > 1 else 0.0
            entry["ci_b"] = list(ci_b)
        else:
            entry["mean_b"] = None
            entry["std_b"] = None
            entry["ci_b"] = None

        # Wilcoxon test requires equal-length paired samples
        n_paired = min(len(vals_a), len(vals_b))
        if n_paired >= 5:
            wilcox = wilcoxon_across_seeds(vals_a[:n_paired], vals_b[:n_paired], metric=metric)
            entry["wilcoxon"] = wilcox
        elif n_paired > 0:
            entry["wilcoxon"] = None
            entry["note"] = (
                f"Only {n_paired} paired seeds available; need >= 5 for Wilcoxon test"
            )
        else:
            entry["wilcoxon"] = None
            entry["note"] = "No paired seed results found for this comparison"

        report.append(entry)
        logger.info(
            "Comparison %s (%s): n_a=%d, n_b=%d, wilcoxon=%s",
            comp["id"],
            comp["label"],
            len(vals_a),
            len(vals_b),
            "done" if entry.get("wilcoxon") else "skipped",
        )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Significance report written to %s", output_path)

    return report


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run EnzymeForge statistical significance tests",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        required=True,
        help="Directory containing per-seed JSON result files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="significance_report.json",
        help="Path for the output JSON report (default: significance_report.json)",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="macro_f1",
        help="Metric key to compare (default: macro_f1)",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.json",
        help="Glob pattern for result files (default: *.json)",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Only aggregate seeds without running pairwise comparisons",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    if args.aggregate_only:
        df = aggregate_seeds(args.results_dir, pattern=args.pattern)
        if df.empty:
            logger.warning("No results to aggregate")
        else:
            print(df.to_string(index=False))
            csv_path = Path(args.output).with_suffix(".csv")
            df.to_csv(csv_path, index=False)
            logger.info("Aggregated results saved to %s", csv_path)
    else:
        report = run_all_significance_tests(
            results_dir=args.results_dir,
            output_path=args.output,
            metric=args.metric,
            pattern=args.pattern,
        )
        print(f"\nCompleted {len(report)} comparisons.")
        for entry in report:
            status = "SIGNIFICANT" if (
                entry.get("wilcoxon") and entry["wilcoxon"].get("significant_at_005")
            ) else "n.s."
            p_str = (
                f"p={entry['wilcoxon']['p_value']:.4f}"
                if entry.get("wilcoxon")
                else "no test"
            )
            print(f"  [{entry['id']}] {entry['label']}: {status} ({p_str})")
        print(f"\nFull report: {args.output}")


if __name__ == "__main__":
    main()
