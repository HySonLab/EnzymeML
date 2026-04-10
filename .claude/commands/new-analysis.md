---
description: Create scripts/analysis_<name>.py with a standard argparse/paths/output header
argument-hint: <analysis_name>
---

Create a new analysis script at `scripts/analysis_{analysis_name}.py`. Per the notebook policy in `CLAUDE.md`, new analyses go in `.py` scripts, not in notebooks.

Argument:
1. `{analysis_name}` — short kebab-case name, e.g. `per-ec-f1`, `embedding-drift`, `cofactor-coverage`.

Steps:

1. If `scripts/analysis_{analysis_name}.py` already exists, stop and ask whether to overwrite.
2. Create the file with this header:

```python
"""Analysis: {analysis_name}.

One-paragraph description of what this analysis measures and why.
Reads from data/ and reports/, writes figures/tables to reports/analysis_{analysis_name}/.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Canonical paths (do not hardcode absolute paths).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "enzymeforge" / "processed"
DATA_GENERATED = PROJECT_ROOT / "data" / "generated"
REPORT_ROOT = PROJECT_ROOT / "reports" / "analysis_{analysis_name}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="{analysis_name} analysis")
    parser.add_argument("--input", type=Path, required=True,
                        help="Path to the input artifact (pickle, json, tsv, etc.)")
    parser.add_argument("--output-dir", type=Path, default=REPORT_ROOT,
                        help="Where to write figures and the metrics JSON")
    parser.add_argument("--timestamp", action="store_true",
                        help="Append a UTC timestamp to the output dir")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    if args.timestamp:
        stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        output_dir = output_dir / stamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load input ---
    if not args.input.exists():
        raise FileNotFoundError(f"Input not found: {{args.input}}")

    # --- Compute ---
    # TODO: fill in the actual analysis.

    # --- Save ---
    metrics = {{"placeholder": True}}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Wrote metrics to {{output_dir / 'metrics.json'}}")


if __name__ == "__main__":
    main()
```

3. Tell the user the script is a stub — they need to fill in the TODO before running it.
