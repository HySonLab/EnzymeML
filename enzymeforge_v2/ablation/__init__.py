"""Ablation sweep infrastructure for ForgeAS v2 (milestone M8).

This package orchestrates the 11-row ablation matrix from
``new_enzyme_function_prediction/docs/forgeas_design.md`` §8. It is
deliberately split into four small modules:

- :mod:`rows` — static definitions of every ablation row (name,
  description, which v2 training knobs to override, which upstream
  artifacts must exist).
- :mod:`run_sweep` — driver that runs one row or every row, writes
  per-row checkpoints and ``metrics.json`` files, and surfaces clear
  errors when a required artifact is missing.
- :mod:`aggregate` — reads every ``metrics.json`` from a sweep output
  directory and produces a combined table keyed by row name.
- :mod:`analysis` — renders the combined table as markdown / CSV for
  the paper, including delta-vs-baseline columns.

See ``enzymeforge_v2/ablation/README.md`` for the full runbook.
"""

from enzymeforge_v2.ablation.rows import ROWS, AblationRow, get_row_by_name

__all__ = ["ROWS", "AblationRow", "get_row_by_name"]
