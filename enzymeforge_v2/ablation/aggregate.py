"""Aggregate ablation sweep results into a single table.

Reads every ``metrics.json`` under a sweep output directory and combines
them into a dict of per-row metrics, with missing rows represented as
``None`` so the downstream analysis script can still render a complete
table.

## Expected directory layout (from ``run_sweep.py``)

::

    <output_dir>/
    ├── baseline_no_forgeas/metrics.json
    ├── forgeas_full_frozen/metrics.json
    ├── forgeas_scalar_only/metrics.json
    └── sweep_manifest.json

## Output

:func:`aggregate_sweep` returns a dict with one entry per known row
name (see :data:`enzymeforge_v2.ablation.rows.ROWS`). Each entry is
either a ``dict`` with the row's eval metrics, or ``None`` if that row
has not been run yet. This lets the analysis script render a full 12-row
table with clear "not yet run" placeholders for the disabled / pending rows.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from enzymeforge_v2.ablation.rows import ROWS

logger = logging.getLogger(__name__)


def load_row_metrics(row_dir: Path) -> Optional[dict[str, Any]]:
    """Load ``<row_dir>/metrics.json`` if it exists, else return ``None``."""
    metrics_path = row_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text())
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse %s: %s", metrics_path, exc)
        return None


def aggregate_sweep(output_dir: Path) -> dict[str, Optional[dict[str, Any]]]:
    """Aggregate one ablation sweep's results into a ``{row_name: metrics}`` dict.

    Every row in :data:`ROWS` appears as a key. Rows whose ``metrics.json``
    is missing or unparseable are set to ``None``. This lets the analysis
    script render a full ablation table even mid-sweep.
    """
    output_dir = Path(output_dir)
    results: dict[str, Optional[dict[str, Any]]] = {}
    for row in ROWS:
        row_dir = output_dir / row.name
        results[row.name] = load_row_metrics(row_dir)
    return results


def compute_deltas(
    results: dict[str, Optional[dict[str, Any]]],
    *,
    baseline_row_name: str = "baseline_no_forgeas",
    split: str = "mechsplit",
    metric: str = "macro_f1",
) -> dict[str, Optional[float]]:
    """Return ``{row_name: delta_vs_baseline}`` for the specified split + metric.

    A row's delta is ``None`` if either the baseline row or the row itself
    is missing from ``results``. Used by the analysis script to compute the
    "Δ vs row 0" column of the final table.
    """
    baseline = results.get(baseline_row_name)
    if baseline is None or "eval" not in baseline:
        return {row_name: None for row_name in results}

    baseline_eval = baseline["eval"].get(split)
    if baseline_eval is None:
        return {row_name: None for row_name in results}

    baseline_value = float(baseline_eval.get(metric, 0.0))

    deltas: dict[str, Optional[float]] = {}
    for row_name, entry in results.items():
        if entry is None or "eval" not in entry:
            deltas[row_name] = None
            continue
        split_eval = entry["eval"].get(split)
        if split_eval is None or metric not in split_eval:
            deltas[row_name] = None
            continue
        deltas[row_name] = float(split_eval[metric]) - baseline_value
    return deltas


def sweep_summary(output_dir: Path) -> dict[str, Any]:
    """Return a one-line-per-row flat summary for the ``sweep_manifest.json``.

    Unlike :func:`aggregate_sweep`, which returns the full nested
    ``metrics.json`` content, this helper produces a flat list suitable
    for quick inspection (e.g. in a markdown table or a CI log).

    Each entry has keys: ``name``, ``index``, ``status``, ``num_train_records``,
    ``mechsplit_f1``, ``mechsplit_acc``, ``standard_f1``, ``standard_acc``.
    ``status`` is ``"done"`` if the row has metrics, ``"pending"`` otherwise.
    """
    results = aggregate_sweep(output_dir)
    rows: list[dict[str, Any]] = []
    for row in ROWS:
        entry = results.get(row.name)
        item: dict[str, Any] = {
            "name": row.name,
            "index": row.index,
            "description": row.description,
            "status": "pending" if entry is None else "done",
        }
        if entry is not None:
            item["num_train_records"] = entry.get("num_train_records")
            eval_block = entry.get("eval", {})
            for split in ("mechsplit", "standard"):
                split_metrics = eval_block.get(split) or {}
                item[f"{split}_f1"] = split_metrics.get("macro_f1")
                item[f"{split}_acc"] = split_metrics.get("accuracy")
        rows.append(item)
    return {"rows": rows, "num_rows": len(rows)}
