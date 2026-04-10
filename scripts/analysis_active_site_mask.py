"""Analysis script for v2 Experiment 4: active_site_mask.

Reads training artifacts from a checkpoint + run directory for the
active_site_mask experiment, re-runs evaluation on both MechSplit and
the standard split, and emits figures + a metrics JSON into
reports/active_site_mask/. Run AFTER training completes.

Baseline to beat (from implementation_directions.md Exp 2):
    MechSplit macro F1 ≈ 0.52
Target (Exp 4):
    MechSplit macro F1 ≈ 0.62 (+10 %)

The script is intentionally a stub — fill in the TODOs once the
feature extraction pipeline and first training run have landed.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORT_DIR = PROJECT_ROOT / "reports" / "active_site_mask"

# Baselines from the 12-cell ablation matrix in
# new_enzyme_function_prediction/docs/implementation_directions.md
BASELINE_F1_MECHSPLIT = 0.52
TARGET_F1_MECHSPLIT = 0.62
BASELINE_F1_STANDARD = 0.78
TARGET_F1_STANDARD = 0.84


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize the active_site_mask (v2 Exp 4) training run."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the trained checkpoint (.pt) — typically "
        "enzymeforge/checkpoints/active_site_mask/best.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORT_DIR,
        help="Where to write figures and metrics.json (default: reports/active_site_mask/)",
    )
    parser.add_argument(
        "--split",
        choices=["mechsplit", "standard", "both"],
        default="both",
        help="Which evaluation split(s) to run. 'both' is the default for the "
        "final report; use a single split for faster iteration.",
    )
    parser.add_argument(
        "--timestamp-subdir",
        action="store_true",
        help="Nest output under a UTC timestamp so repeated runs do not overwrite",
    )
    return parser.parse_args()


def load_checkpoint_metadata(checkpoint_path: Path) -> dict:
    """Return a small metadata dict describing the checkpoint.

    TODO: once training runs, inspect the real state dict keys and
    pull out: variant, split, best_epoch, best_f1, config_path.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Placeholder — swap for torch.load once we know the checkpoint layout.
    return {
        "checkpoint": str(checkpoint_path),
        "size_bytes": checkpoint_path.stat().st_size,
        "mtime": checkpoint_path.stat().st_mtime,
    }


def run_evaluation(checkpoint_path: Path, split: str) -> dict:
    """Invoke enzymeforge/evaluate/evaluate.py for a given split.

    TODO: parse the CLI output or the JSON side-car it emits and
    return a dict with keys: macro_f1, f1_max, accuracy, top_1, top_3, top_5.
    For now, return placeholders so the downstream report generation
    can be tested end-to-end.
    """
    raise NotImplementedError(
        f"run_evaluation({checkpoint_path}, {split!r}) — fill in once Exp 4 runs"
    )


def build_metrics_table(mechsplit: dict | None, standard: dict | None) -> str:
    """Render a markdown comparison table vs. the Exp 2 baseline."""
    rows = [
        "| Split      | Baseline F1 | Target F1 | Measured F1 | Δ vs baseline |",
        "|------------|-------------|-----------|-------------|---------------|",
    ]

    if mechsplit is not None:
        measured = mechsplit.get("macro_f1")
        delta = (measured - BASELINE_F1_MECHSPLIT) if measured is not None else None
        rows.append(
            f"| MechSplit  | {BASELINE_F1_MECHSPLIT:.2f}        | "
            f"{TARGET_F1_MECHSPLIT:.2f}      | "
            f"{measured if measured is not None else '—'}         | "
            f"{delta:+.3f}        |" if delta is not None else
            f"| MechSplit  | {BASELINE_F1_MECHSPLIT:.2f}        | "
            f"{TARGET_F1_MECHSPLIT:.2f}      | —           | —            |"
        )

    if standard is not None:
        measured = standard.get("macro_f1")
        delta = (measured - BASELINE_F1_STANDARD) if measured is not None else None
        rows.append(
            f"| Standard   | {BASELINE_F1_STANDARD:.2f}        | "
            f"{TARGET_F1_STANDARD:.2f}      | "
            f"{measured if measured is not None else '—'}         | "
            f"{delta:+.3f}        |" if delta is not None else
            f"| Standard   | {BASELINE_F1_STANDARD:.2f}        | "
            f"{TARGET_F1_STANDARD:.2f}      | —           | —            |"
        )

    return "\n".join(rows)


def main() -> None:
    args = parse_args()

    output_dir = args.output_dir
    if args.timestamp_subdir:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = output_dir / stamp
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_checkpoint_metadata(args.checkpoint)
    print(f"Loaded checkpoint metadata: {metadata}")

    mechsplit_results: dict | None = None
    standard_results: dict | None = None

    if args.split in ("mechsplit", "both"):
        try:
            mechsplit_results = run_evaluation(args.checkpoint, "mechsplit")
        except NotImplementedError as exc:
            print(f"[stub] MechSplit eval skipped: {exc}")

    if args.split in ("standard", "both"):
        try:
            standard_results = run_evaluation(args.checkpoint, "standard")
        except NotImplementedError as exc:
            print(f"[stub] Standard eval skipped: {exc}")

    metrics = {
        "experiment": "active_site_mask",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": metadata,
        "mechsplit": mechsplit_results,
        "standard": standard_results,
    }

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    print(f"Wrote {metrics_path}")

    table_path = output_dir / "metrics_table.md"
    table_path.write_text(build_metrics_table(mechsplit_results, standard_results) + "\n")
    print(f"Wrote {table_path}")


if __name__ == "__main__":
    main()
