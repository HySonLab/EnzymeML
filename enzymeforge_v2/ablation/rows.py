"""Ablation row definitions for the ForgeAS v2 sweep.

Each row in ``forgeas_design.md`` §8 is represented as an :class:`AblationRow`
dataclass. The sweep driver in :mod:`run_sweep` iterates over :data:`ROWS`,
applies each row's ``v2_config_overrides`` on top of the base
:class:`~enzymeforge_v2.train.V2TrainingConfig`, checks that every artifact
in ``required_artifacts`` exists on disk, and runs training.

## What each row isolates

Row names mirror the design-doc table so the paper's ablation column can
link directly back to the code:

| Row | Name                       | Isolates                                           |
|-----|----------------------------|----------------------------------------------------|
| 0   | ``baseline_no_forgeas``    | v1 equivalent (seq + struct + cofactor)            |
| 1   | ``squidly_only``           | Squidly features alone                             |
| 2   | ``graphec_only``           | GraphEC-AS features alone                          |
| 3   | ``screen_only``            | SCREEN features alone                              |
| 4   | ``forgeas_seq_only``       | ForgeAS with structure branch zeroed               |
| 5   | ``forgeas_struct_only``    | ForgeAS with sequence branch zeroed                |
| 6   | ``forgeas_no_ec_loss``     | ForgeAS with λ_ec = 0 (no triplet loss)            |
| 7   | ``forgeas_no_mlm``         | ForgeAS with λ_mlm = 0 (no MLM regularizer)        |
| 8   | ``forgeas_no_mc_dropout``  | ForgeAS with deterministic inference (std = 0)     |
| 9   | ``forgeas_scalar_only``    | ForgeAS with only the scalar score + uncertainty   |
| 10  | ``forgeas_full_frozen``    | **Headline**: full ForgeAS Mode 1 (frozen features)|
| 11  | ``forgeas_full_joint``     | Stretch: Mode 2 (joint training with EnzymeForge)  |

## Artifact dependencies

Each row declares the upstream artifacts it needs via
``required_artifacts``. The sweep driver aborts that row (with a clear
error) if any artifact is missing:

- ``"esm_cache"`` — cached ESM-2 embeddings under ``data/generated/esm2_650m_pt/``
  (needed by ForgeAS for ANY row that uses ForgeAS features, i.e. rows 4-11)
- ``"forgeas_main_features"`` — cached ``[L, 130]`` tensors under
  ``data/generated/forgeas_features/`` produced by the main ForgeAS
  checkpoint (rows 10, 11, 8, 9 all reuse this)
- ``"forgeas_main_checkpoint"`` — ``enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt``
  (only row 11 uses this directly, for joint training)
- ``"forgeas_seq_only_features"`` — cached features from a ForgeAS
  retrained with struct_feat zeroed (row 4)
- ``"forgeas_struct_only_features"`` — row 5
- ``"forgeas_no_ec_loss_features"`` — row 6
- ``"forgeas_no_mlm_features"`` — row 7
- ``"squidly_features"``, ``"graphec_features"``, ``"screen_features"``
  — rows 1, 2, 3 respectively; produced by running the corresponding
  external tools on our 36 786 training proteins
- ``"v1_baseline_cache"`` — any pre-computed v1 artifacts needed for
  row 0 (in practice: none, it just reruns v2 with active-site off)

## Why some rows are marked `enabled = False` by default

Rows 1-3 (published-baseline features) and rows 4-7 (ForgeAS architecture
ablations) require either (a) running external tools we don't have
installed, or (b) multiple full ForgeAS pretraining runs (~3 GPU hours
each). The default sweep runs rows 0, 8, 9, 10, 11 — everything that
uses the **single main ForgeAS checkpoint** — and marks the rest as
``enabled = False`` so they are skipped unless explicitly requested
with ``--run-disabled``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class AblationRow:
    """A single row in the ablation matrix.

    Attributes
    ----------
    index : int
        1-based row number matching §8 of the design doc. ``baseline_no_forgeas``
        is index 0; the rest follow in the design-doc order.
    name : str
        Machine-readable identifier used as both the results subdir and
        the key in the aggregated table. ``snake_case``.
    description : str
        Human-readable one-line summary of what the row isolates.
    v2_config_overrides : dict[str, Any]
        Keys that override defaults in :class:`V2TrainingConfig`. Values
        are coerced to the field's type by the sweep driver.
    active_site_cache_subdir : str or None
        Which subdirectory under ``data/generated/`` to read the
        active-site feature cache from. ``None`` disables the active-site
        modality entirely (and therefore requires ``use_active_site=False``
        in the overrides).
    required_artifacts : list[str]
        Human-readable list of artifacts this row depends on. See the
        module docstring for the full vocabulary.
    enabled : bool
        Whether the row runs by default in a full sweep. Rows that need
        external tools or extra pretraining runs default to ``False``.
    notes : str
        Free-form paragraph of implementation notes shown to the user
        when the sweep driver logs the row's status.
    """

    index: int
    name: str
    description: str
    v2_config_overrides: dict[str, Any] = field(default_factory=dict)
    active_site_cache_subdir: Optional[str] = None
    required_artifacts: list[str] = field(default_factory=list)
    enabled: bool = True
    notes: str = ""


# ---------------------------------------------------------------------------
# The 12 rows (0 through 11)
# ---------------------------------------------------------------------------

ROWS: list[AblationRow] = [
    # -----------------------------------------------------------------------
    # Row 0 — v1 baseline, no active-site modality
    # -----------------------------------------------------------------------
    AblationRow(
        index=0,
        name="baseline_no_forgeas",
        description="v1 baseline: seq + struct + cofactor (no active-site modality).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": False,
        },
        active_site_cache_subdir=None,
        required_artifacts=[],
        enabled=True,
        notes=(
            "This row produces the F1 baseline that every other row is "
            "compared against. No ForgeAS artifacts are needed — it runs "
            "v2 training with the active-site branch disabled."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 1-3 — published-baseline features (external tools)
    # -----------------------------------------------------------------------
    AblationRow(
        index=1,
        name="squidly_only",
        description="Squidly catalytic residue predictor features only.",
        v2_config_overrides={
            "use_cofactor": False,
            "use_active_site": True,
            "active_site_dim": 2,  # [L, 2]: (score, entropy)
        },
        active_site_cache_subdir="squidly_features",
        required_artifacts=["squidly_features"],
        enabled=False,
        notes=(
            "Requires running Squidly (https://github.com/WRiegs/Squidly) on "
            "the 36 786 filtered training proteins and writing per-protein "
            "[L, 2] cache files to data/generated/squidly_features/. "
            "Disabled by default until those features are generated."
        ),
    ),
    AblationRow(
        index=2,
        name="graphec_only",
        description="GraphEC-AS catalytic residue predictor features only.",
        v2_config_overrides={
            "use_cofactor": False,
            "use_active_site": True,
            "active_site_dim": 1,  # [L, 1]: per-residue probability
        },
        active_site_cache_subdir="graphec_features",
        required_artifacts=["graphec_features"],
        enabled=False,
        notes=(
            "Requires running GraphEC-AS on the 36 786 filtered training "
            "proteins. Disabled by default until features are generated."
        ),
    ),
    AblationRow(
        index=3,
        name="screen_only",
        description="SCREEN catalytic residue predictor features only.",
        v2_config_overrides={
            "use_cofactor": False,
            "use_active_site": True,
            "active_site_dim": 1,
        },
        active_site_cache_subdir="screen_features",
        required_artifacts=["screen_features"],
        enabled=False,
        notes=(
            "Requires running SCREEN on the 36 786 filtered training proteins. "
            "Disabled by default until features are generated."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 4-7 — ForgeAS architecture ablations (need separate pretraining)
    # -----------------------------------------------------------------------
    AblationRow(
        index=4,
        name="forgeas_seq_only",
        description="ForgeAS with structure branch zeroed at pretraining time.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
        },
        active_site_cache_subdir="forgeas_seq_only_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_seq_only_checkpoint",
            "forgeas_seq_only_features",
        ],
        enabled=False,
        notes=(
            "Requires pretraining a new ForgeAS checkpoint with the "
            "geometric GNN branch zeroed out (see design doc §8). Skipped "
            "by default to keep the default sweep runnable with a single "
            "ForgeAS checkpoint."
        ),
    ),
    AblationRow(
        index=5,
        name="forgeas_struct_only",
        description="ForgeAS with ESM sequence branch zeroed at pretraining time.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
        },
        active_site_cache_subdir="forgeas_struct_only_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_struct_only_checkpoint",
            "forgeas_struct_only_features",
        ],
        enabled=False,
        notes=(
            "Requires pretraining a new ForgeAS checkpoint with the "
            "ESM sequence branch zeroed out. Skipped by default."
        ),
    ),
    AblationRow(
        index=6,
        name="forgeas_no_ec_loss",
        description="ForgeAS with λ_ec = 0 (no EC-level triplet contrastive loss).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
        },
        active_site_cache_subdir="forgeas_no_ec_loss_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_no_ec_loss_checkpoint",
            "forgeas_no_ec_loss_features",
        ],
        enabled=False,
        notes=(
            "Requires re-pretraining ForgeAS with --lambda-ec=0. Tests the "
            "value of SCREEN's inherited EC contrastive objective."
        ),
    ),
    AblationRow(
        index=7,
        name="forgeas_no_mlm",
        description="ForgeAS with λ_mlm = 0 (no masked-LM regularizer).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
        },
        active_site_cache_subdir="forgeas_no_mlm_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_no_mlm_checkpoint",
            "forgeas_no_mlm_features",
        ],
        enabled=False,
        notes=(
            "Requires re-pretraining ForgeAS with --lambda-mlm=0. Tests "
            "whether the masked-LM head prevents embedding collapse."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 8-9 — ForgeAS inference-protocol variations (main checkpoint OK)
    # -----------------------------------------------------------------------
    AblationRow(
        index=8,
        name="forgeas_no_mc_dropout",
        description="ForgeAS with deterministic inference (no MC dropout).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
        },
        active_site_cache_subdir="forgeas_features_det",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features_det",
        ],
        enabled=True,
        notes=(
            "Reuses the main ForgeAS checkpoint but re-runs feature "
            "extraction with --num-mc-passes 1 so the uncertainty column "
            "is zeroed. Tests whether MC-dropout uncertainty helps the "
            "downstream EC classifier."
        ),
    ),
    AblationRow(
        index=9,
        name="forgeas_scalar_only",
        description="ForgeAS scalar score + uncertainty only (128-d embedding dropped).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,  # only calibrated score + uncertainty
        },
        active_site_cache_subdir="forgeas_features",  # reuse main cache
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Reuses the main ForgeAS cache but slices the [L, 130] tensor "
            "to [L, :2] inside the data loader. Tests whether the 128-d "
            "active-site embedding carries information beyond the scalar "
            "score. Requires a small data-loader adapter (see runbook)."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 10-11 — headline + stretch goal
    # -----------------------------------------------------------------------
    AblationRow(
        index=10,
        name="forgeas_full_frozen",
        description="Full ForgeAS, Mode 1 (frozen features). Headline row.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "The main result: v2 with the full ForgeAS active-site "
            "modality (scalar score + uncertainty + 128-d embedding) "
            "loaded from the pretrained main checkpoint's feature cache. "
            "Compare macro F1 against row 0 to report the ForgeAS gain."
        ),
    ),
    AblationRow(
        index=11,
        name="forgeas_full_joint",
        description="Full ForgeAS, Mode 2 (joint training with EnzymeForge).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
        },
        active_site_cache_subdir=None,  # joint training reads from pretrained, not cache
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
        ],
        enabled=False,
        notes=(
            "Stretch goal. Mode 2 loads the pretrained ForgeAS weights as "
            "a submodule of the v2 predictor and co-trains both with the "
            "EC focal loss as the primary objective + ForgeAS Heads A/B "
            "as auxiliary losses. Requires code changes in "
            "enzymeforge_v2/model.py to accept a ForgeAS submodule — not "
            "yet implemented. Disabled by default."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def get_row_by_name(name: str) -> AblationRow:
    """Return the :class:`AblationRow` whose ``name`` matches ``name``.

    Raises ``KeyError`` if no such row exists. Used by the sweep driver
    when the user passes ``--row <name>`` to run a single ablation.
    """
    for row in ROWS:
        if row.name == name:
            return row
    raise KeyError(
        f"No ablation row named {name!r}. Available rows: "
        f"{sorted(r.name for r in ROWS)}"
    )


def enabled_rows() -> list[AblationRow]:
    """Return the subset of rows that run by default."""
    return [r for r in ROWS if r.enabled]


def row_count() -> int:
    """Total number of rows (enabled + disabled)."""
    return len(ROWS)
