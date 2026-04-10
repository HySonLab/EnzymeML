"""Render ablation sweep results as the paper-ready markdown table + CSV.

Consumes the output of :func:`enzymeforge_v2.ablation.aggregate.aggregate_sweep`
and emits:

- ``ablation_table.md`` — the full 12-row ablation matrix with MechSplit
  F1 / standard F1 / delta-vs-baseline columns. Rows with no results yet
  show ``—`` instead of a number.
- ``ablation_table.csv`` — same data in CSV form for downstream plotting
  or import into paper figures.

## CLI

.. code-block:: bash

    python -m enzymeforge_v2.ablation.analysis \\
        --sweep-dir reports/ablation_sweep/ \\
        --output-dir reports/ablation_sweep/

Generates both files in the given ``--output-dir``.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from enzymeforge_v2.ablation.aggregate import (
    aggregate_sweep,
    compute_deltas,
)
from enzymeforge_v2.ablation.rows import ROWS

logger = logging.getLogger(__name__)


DASH = "—"  # shown when a cell has no data yet


def _format_f1(value: Optional[float]) -> str:
    if value is None:
        return DASH
    return f"{value:.4f}"


def _format_delta(value: Optional[float]) -> str:
    if value is None:
        return DASH
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.4f}"


def render_markdown_table(
    results: dict[str, Optional[dict[str, Any]]],
    *,
    baseline_row_name: str = "baseline_no_forgeas",
) -> str:
    """Return the ablation table as a markdown-formatted string.

    Columns: Row index, name, MechSplit F1, Δ vs baseline (MechSplit),
    Standard F1, Δ vs baseline (standard), status.
    """
    mechsplit_deltas = compute_deltas(
        results, baseline_row_name=baseline_row_name, split="mechsplit",
    )
    standard_deltas = compute_deltas(
        results, baseline_row_name=baseline_row_name, split="standard",
    )

    lines: list[str] = [
        "| #  | Row | MechSplit F1 | Δ vs baseline | Standard F1 | Δ vs baseline | Status |",
        "|---:|:---|---:|---:|---:|---:|:---|",
    ]
    for row in ROWS:
        entry = results.get(row.name)
        mech_f1 = None
        std_f1 = None
        status = "pending"
        if entry is not None:
            eval_block = entry.get("eval", {})
            mech_eval = eval_block.get("mechsplit")
            std_eval = eval_block.get("standard")
            if mech_eval is not None:
                mech_f1 = mech_eval.get("macro_f1")
            if std_eval is not None:
                std_f1 = std_eval.get("macro_f1")
            status = "done" if (mech_f1 is not None or std_f1 is not None) else "pending"

        mech_delta_str = _format_delta(mechsplit_deltas.get(row.name))
        std_delta_str = _format_delta(standard_deltas.get(row.name))
        lines.append(
            f"| {row.index} | `{row.name}` | {_format_f1(mech_f1)} | "
            f"{mech_delta_str} | {_format_f1(std_f1)} | {std_delta_str} | {status} |"
        )
    return "\n".join(lines) + "\n"


def render_markdown_report(
    results: dict[str, Optional[dict[str, Any]]],
    *,
    baseline_row_name: str = "baseline_no_forgeas",
    sweep_dir: Path,
) -> str:
    """Return a full markdown report with the table + per-row status bullets."""
    from datetime import datetime, timezone

    header = (
        "# ForgeAS v2 Ablation Sweep\n\n"
        f"Rendered at: {datetime.now(timezone.utc).isoformat()}\n"
        f"Source: `{sweep_dir}`\n\n"
        "## Results\n\n"
    )
    table = render_markdown_table(results, baseline_row_name=baseline_row_name)

    # Per-row notes + status
    notes_lines = ["\n## Per-row status\n"]
    for row in ROWS:
        entry = results.get(row.name)
        status = "pending" if entry is None else "done"
        notes_lines.append(
            f"- **Row {row.index} — `{row.name}`** ({status}): {row.description}"
        )
        if not row.enabled:
            notes_lines.append("  - Marked `enabled=False` by default.")
        if row.required_artifacts:
            notes_lines.append(
                f"  - Required artifacts: {', '.join(row.required_artifacts)}"
            )

    return header + table + "\n".join(notes_lines) + "\n"


def write_csv(
    results: dict[str, Optional[dict[str, Any]]],
    output_path: Path,
    *,
    baseline_row_name: str = "baseline_no_forgeas",
) -> None:
    """Write the combined results as a CSV for downstream plotting."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mechsplit_deltas = compute_deltas(
        results, baseline_row_name=baseline_row_name, split="mechsplit",
    )
    standard_deltas = compute_deltas(
        results, baseline_row_name=baseline_row_name, split="standard",
    )

    with output_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "row_index",
            "row_name",
            "description",
            "enabled_default",
            "status",
            "num_train_records",
            "mechsplit_macro_f1",
            "mechsplit_delta",
            "mechsplit_accuracy",
            "mechsplit_top_1",
            "mechsplit_top_3",
            "mechsplit_top_5",
            "standard_macro_f1",
            "standard_delta",
            "standard_accuracy",
            "standard_top_1",
            "standard_top_3",
            "standard_top_5",
        ])

        for row in ROWS:
            entry = results.get(row.name)
            mech = (entry or {}).get("eval", {}).get("mechsplit") or {}
            std = (entry or {}).get("eval", {}).get("standard") or {}

            writer.writerow([
                row.index,
                row.name,
                row.description,
                row.enabled,
                "done" if entry is not None else "pending",
                (entry or {}).get("num_train_records"),
                mech.get("macro_f1"),
                mechsplit_deltas.get(row.name),
                mech.get("accuracy"),
                mech.get("top_1"),
                mech.get("top_3"),
                mech.get("top_5"),
                std.get("macro_f1"),
                standard_deltas.get(row.name),
                std.get("accuracy"),
                std.get("top_1"),
                std.get("top_3"),
                std.get("top_5"),
            ])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m enzymeforge_v2.ablation.analysis",
        description="Render ablation sweep results as markdown + CSV for the paper.",
    )
    parser.add_argument("--sweep-dir", type=Path, required=True,
                        help="Directory containing per-row metrics.json files.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Where to write ablation_table.md + ablation_table.csv. "
                             "Defaults to --sweep-dir.")
    parser.add_argument("--baseline-row", default="baseline_no_forgeas",
                        help="Row name to use as the delta baseline.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    sweep_dir = Path(args.sweep_dir).resolve()
    if not sweep_dir.exists():
        logger.error("sweep dir does not exist: %s", sweep_dir)
        return 2
    output_dir = Path(args.output_dir or sweep_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results = aggregate_sweep(sweep_dir)
    logger.info(
        "Loaded results for %d/%d rows",
        sum(1 for v in results.values() if v is not None),
        len(results),
    )

    md_path = output_dir / "ablation_table.md"
    md_path.write_text(render_markdown_report(
        results, baseline_row_name=args.baseline_row, sweep_dir=sweep_dir,
    ))
    logger.info("Wrote %s", md_path)

    csv_path = output_dir / "ablation_table.csv"
    write_csv(results, csv_path, baseline_row_name=args.baseline_row)
    logger.info("Wrote %s", csv_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
