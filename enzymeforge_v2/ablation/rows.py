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
    # Path (relative to the project root) of an alternative cofactor pickle
    # for this row; None uses the sweep's --cofactors-pkl.
    cofactors_pkl: Optional[str] = None


# ---------------------------------------------------------------------------
# The 39 rows (0 through 38)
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
        enabled=False,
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

    # -----------------------------------------------------------------------
    # Rows 12-17 — v2 training improvements (AR head, contrastive, stage 2)
    # -----------------------------------------------------------------------
    AblationRow(
        index=12,
        name="ar_baseline",
        description="Autoregressive EC head, no ForgeAS active-site features.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": False,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir=None,
        required_artifacts=[],
        enabled=True,
        notes=(
            "Tests the AR head (local+global dual flow) in isolation "
            "against the flat classifier baseline (row 0). No ForgeAS "
            "artifacts needed."
        ),
    ),
    AblationRow(
        index=13,
        name="ar_forgeas",
        description="Autoregressive EC head + full ForgeAS features.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Combines the AR head with full ForgeAS features. Expected to "
            "improve MechSplit acc_L1/L2 significantly since the AR head "
            "can predict coarse EC levels even when L4 is unseen."
        ),
    ),
    AblationRow(
        index=14,
        name="mechcon_forgeas",
        description="MechCon contrastive co-training (w=0.3) + ForgeAS.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "contrastive_weight": 0.3,
            "contrastive_type": "mechcon",
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Mechanism-level contrastive loss pulls together enzymes "
            "sharing the same L1/L2 EC prefix. Works well with small "
            "batch sizes (bs=4) because L1 has only 7 classes."
        ),
    ),
    AblationRow(
        index=15,
        name="mechcon_ar_forgeas",
        description="MechCon + AR head + ForgeAS — all improvements combined.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "autoregressive_head": True,
            "contrastive_weight": 0.3,
            "contrastive_type": "mechcon",
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=False,
        notes=(
            "Combined AR head + MechCon contrastive + ForgeAS. Tests "
            "whether the improvements are complementary."
        ),
    ),
    AblationRow(
        index=16,
        name="stage2_forgeas",
        description="Stage 2 class-balanced classifier retraining (5 ep) + ForgeAS.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "stage2_epochs": 5,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "After stage 1, freeze backbone and retrain classifier with "
            "class-balanced sampling to debias toward rare EC classes."
        ),
    ),
    AblationRow(
        index=17,
        name="stage2_ar_forgeas",
        description="Stage 2 + AR head + ForgeAS.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "autoregressive_head": True,
            "stage2_epochs": 5,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=False,
        notes=(
            "Combines AR head + stage 2 class-balanced retraining + "
            "ForgeAS features."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 18-21 — Gated fusion experiments
    # -----------------------------------------------------------------------
    AblationRow(
        index=18,
        name="gated_baseline",
        description="Gated fusion (3-modality), no ForgeAS — gated vs concat baseline.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": False,
            "bridge_type": "gated",
        },
        active_site_cache_subdir=None,
        required_artifacts=[],
        enabled=True,
        notes=(
            "Tests gated fusion vs concat for the 3-modality baseline "
            "(seq + struct + cofactor). Uses existing BridgeNetQuadGated. "
            "Compare against row 0 to isolate the effect of gated fusion."
        ),
    ),
    AblationRow(
        index=19,
        name="gated_forgeas",
        description="Gated fusion + full ForgeAS — primary gated hypothesis.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "bridge_type": "gated",
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Primary hypothesis: gated fusion fixes ForgeAS dilution seen "
            "with concat (row 10). Gated attention can upweight ForgeAS "
            "where it helps coarse-level prediction and downweight it "
            "for proteins without active-site signal."
        ),
    ),
    AblationRow(
        index=20,
        name="gated_ar_baseline",
        description="Gated fusion + AR head, no ForgeAS (50 epochs).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": False,
            "bridge_type": "gated",
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir=None,
        required_artifacts=[],
        enabled=True,
        notes=(
            "Gated fusion + AR head for the 3-modality case. Tests whether "
            "gated fusion and AR head are complementary improvements. "
            "50 epochs to allow AR head to converge."
        ),
    ),
    AblationRow(
        index=21,
        name="gated_ar_forgeas",
        description="Gated fusion + AR head + ForgeAS (50 epochs) — best expected.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "bridge_type": "gated",
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Best expected combination: gated fusion to handle ForgeAS "
            "dilution + AR head for hierarchical EC prediction + full "
            "ForgeAS features. 50 epochs for AR convergence."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 22-23 — Post-sweep P0 experiments from analyst recommendations
    # -----------------------------------------------------------------------
    AblationRow(
        index=22,
        name="ar_scalar_forgeas",
        description="AR head + ForgeAS scalar only (128-d embedding dropped).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Combines the two independently best components: AR head "
            "(+7pp f1_L1 on MechSplit) and scalar-only ForgeAS (+5.7pp "
            "f1_L1). Drops the 128-d embedding that hurts OOD-EC "
            "generalization. Expected +9.5-11pp f1_L1 on MechSplit."
        ),
    ),
    AblationRow(
        index=23,
        name="mechcon_low_weight",
        description="MechCon contrastive (w=0.1) + ForgeAS — reduced contrastive weight.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "contrastive_weight": 0.1,
            "contrastive_type": "mechcon",
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Row 14 (mechcon_forgeas, w=0.3) showed non-converging "
            "contrastive loss causing gradient interference with focal "
            "loss. Reducing to w=0.1 treats contrastive as a regularizer "
            "rather than a co-equal objective."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 24-25 — EDL (Evidential Deep Learning) from HIT-EC
    # -----------------------------------------------------------------------
    AblationRow(
        index=24,
        name="edl_forgeas",
        description="EDL uncertainty head + ForgeAS (HIT-EC-inspired).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "use_edl": True,
            "edl_annealing_epochs": 10,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Replaces the flat MLP classifier with a Dirichlet-based "
            "evidential classifier (HIT-EC, Nat Comm 2026). Outputs "
            "calibrated uncertainty without ensemble overhead. The EDL "
            "loss anneals the KL regularizer over 10 epochs. Compare "
            "against row 10 (same features, focal loss) to isolate the "
            "effect of evidential learning."
        ),
    ),
    AblationRow(
        index=25,
        name="edl_baseline",
        description="EDL uncertainty head, no ForgeAS — EDL-only ablation.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": False,
            "use_edl": True,
            "edl_annealing_epochs": 10,
        },
        active_site_cache_subdir=None,
        required_artifacts=[],
        enabled=True,
        notes=(
            "EDL head without ForgeAS features. Compare against row 0 "
            "(flat focal) to isolate the EDL contribution, and against "
            "row 24 to see ForgeAS + EDL interaction."
        ),
    ),

    # -----------------------------------------------------------------------
    # Row 26 — Label diffusion (GraphEC-inspired post-processing)
    # -----------------------------------------------------------------------
    AblationRow(
        index=26,
        name="diffusion_forgeas",
        description="ForgeAS + label diffusion post-processing (standard split only).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "use_label_diffusion": True,
            "label_diffusion_lam": 1.0,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Post-hoc label diffusion (GraphEC, Nat Comm 2024): refine model "
            "predictions using DIAMOND blastp homology against training set. "
            "Standard split ONLY — MechSplit has zero EC overlap so homologs "
            "propagate wrong labels. Reuses existing forgeas_full_frozen "
            "checkpoint; no retraining needed."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 27-29 — GraphEC GNN & MAPred two-phase pretraining experiments
    # -----------------------------------------------------------------------
    AblationRow(
        index=27,
        name="graphec_gnn_scalar",
        description="ForgeAS pretrained with GraphEC GNN enhancements, scalar only.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
        },
        active_site_cache_subdir="forgeas_features_graphec_gnn",
        required_artifacts=[
            "esm_cache",
            "forgeas_features_graphec_gnn",
        ],
        enabled=False,
        notes=(
            "Requires ForgeAS pretraining with --conv-type transformer "
            "--use-context-gate --use-edge-update, then feature extraction "
            "to data/generated/forgeas_features_graphec_gnn/. ~3h GPU."
        ),
    ),
    AblationRow(
        index=28,
        name="ar_graphec_gnn_scalar",
        description="AR head + ForgeAS scalar (GraphEC GNN pretrained).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features_graphec_gnn",
        required_artifacts=[
            "esm_cache",
            "forgeas_features_graphec_gnn",
        ],
        enabled=False,
        notes=(
            "Best MechSplit combo (AR + scalar) with improved ForgeAS "
            "pretrained using GraphEC's TransformerConv + context gate + "
            "edge update. Compare against row 22 (ar_scalar_forgeas)."
        ),
    ),
    AblationRow(
        index=29,
        name="two_phase_ar_scalar",
        description="ForgeAS two-phase pretrained (triplet-first) + AR + scalar.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features_two_phase",
        required_artifacts=[
            "esm_cache",
            "forgeas_features_two_phase",
        ],
        enabled=False,
        notes=(
            "ForgeAS pretrained with --phase1-epochs 10 (triplet-only for "
            "10 epochs, then all losses for 20 epochs). MAPred (Briefings "
            "in Bioinf, 2025) shows phase separation improves EC embedding "
            "clustering quality. Compare against row 22."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 30-31 — Sigmoid BCE loss (GraphEC/ProteInfer-style)
    # -----------------------------------------------------------------------
    AblationRow(
        index=30,
        name="sigmoid_forgeas",
        description="Sigmoid BCE loss + ForgeAS (per-class independent, no softmax).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "loss_type": "sigmoid_bce",
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Replaces softmax focal loss with per-class sigmoid BCE "
            "(GraphEC/ProteInfer-style). With 73% of training ECs having "
            "<=5 samples, sigmoid avoids 5106-way softmax competition "
            "that dilutes predictions for well-represented classes. "
            "Compare against row 10 (same features, softmax focal)."
        ),
    ),
    AblationRow(
        index=31,
        name="sigmoid_baseline",
        description="Sigmoid BCE loss, no ForgeAS — loss-type ablation.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": False,
            "loss_type": "sigmoid_bce",
        },
        active_site_cache_subdir=None,
        required_artifacts=[],
        enabled=True,
        notes=(
            "Sigmoid BCE without ForgeAS. Compare against row 0 "
            "(softmax focal baseline) to isolate the loss function effect."
        ),
    ),
    AblationRow(
        index=32,
        name="sigmoid_ar_forgeas",
        description="Sigmoid BCE + AR head + ForgeAS scalar — best combo candidate.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "loss_type": "sigmoid_bce",
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes=(
            "Combines sigmoid BCE (avoids softmax dilution) with AR head "
            "(hierarchical prediction) and scalar ForgeAS (best on "
            "MechSplit). Expected to be the best overall combination."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 33-34 — GearNet layer ablation (reviewer request)
    # -----------------------------------------------------------------------
    AblationRow(
        index=33,
        name="gearnet_2layer",
        description="AR + scalar ForgeAS with GearNet 2 layers (reviewer ablation).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "gearnet_steps": 2,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes="GearNet 2-layer ablation. Compare against row 22 (1-layer).",
    ),
    AblationRow(
        index=34,
        name="gearnet_3layer",
        description="AR + scalar ForgeAS with GearNet 3 layers (reviewer ablation).",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "gearnet_steps": 3,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=True,
        notes="GearNet 3-layer ablation. Compare against row 22 (1-layer).",
    ),
    AblationRow(
        index=35,
        name="ar_scalar_forgeas_noleak",
        description="Leakage ablation: row 22 with ForgeAS features from a "
        "model pretrained WITHOUT proteins sharing a test EC.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features_noleak",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features_noleak",
        ],
        enabled=True,
        notes=(
            "ForgeAS leakage ablation (reviewer). Identical to row 22 "
            "(ar_scalar_forgeas) but features come from a ForgeAS checkpoint "
            "retrained after removing the 3,392 pretraining proteins that "
            "share an EC class with the MechSplit test set. Compares "
            "downstream acc_L1 against row 22 to bound EC leakage."
        ),
    ),
    AblationRow(
        index=36,
        name="ar_scalar_forgeas_randctrl",
        description="Data-quantity control for the leakage ablation: row 22 "
        "with features from a ForgeAS model pretrained on the same size set "
        "but with 3,392 RANDOM non-EC-overlapping proteins removed.",
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features_randctrl",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features_randctrl",
        ],
        enabled=True,
        notes=(
            "Control for row 35 (ar_scalar_forgeas_noleak). Removes the same "
            "number of pretraining proteins (3,392) but chosen at random from "
            "the NON-EC-overlapping pool (all EC-overlap proteins retained), "
            "isolating the data-quantity effect from genuine EC leakage."
        ),
    ),

    # -----------------------------------------------------------------------
    # Rows 37-38 — controlled cofactor ablation (reviewer request)
    #
    # NOT YET RUN. No results file under reports/ exists for either row and
    # no number from them appears in the paper. `enabled=False` keeps a
    # default sweep from silently producing half of the pair.
    #
    # The paper claims the AlphaFill cofactor stream as a contribution but
    # never isolates it: every other row with `use_cofactor=False`
    # (squidly_only, graphec_only, screen_only) also swaps the active-site
    # features for an external predictor's, so the cofactor branch is
    # confounded there. These two rows hold the best-performing config on
    # each split fixed and flip only `use_cofactor`.
    #
    # What the delta measures: removing the branch, not blanking its input.
    # `use_cofactor=False` drops the projection, its LayerNorm and one
    # BridgeNet branch (model.py num_branches 4 -> 3), so capacity and gate
    # arity move with the information. Measured at the production width
    # (embed_dim=256, cofactor_dim=21, num_ec_classes=5106) that is 71,680 of
    # 3,003,372 trainable parameters for the concat/FA(sc) pair and 71,937 of
    # 3,037,680 for the gated/FA(full) pair, i.e. 2.4% either way. An
    # input-only control (feed zeros, keep the branch) would separate the two
    # but needs a new config flag; AlphaFill already supplies an
    # identically-zero descriptor for the 149 Price proteins, so the zero
    # vector is in-distribution for the model.
    #
    # Epoch budget: each pair is matched to ITSELF (both arms 50/8), which is
    # what the delta needs. Do not compare across pairs or against the
    # published non-AR rows, which ran 30/5 or 60/5 (reports/epoch_budget/).
    # Report the last epoch each run actually reached so saturation is visible.
    #
    # Cost, measured not estimated (2x A100, GPFS, 8 cores): ~43 min/epoch for
    # a clean single run, so the full 4 configs x 3 seeds is ~130 h. The
    # bottleneck is opening ~66,735 individual .pt files per epoch, not
    # compute (GPU utilisation was 14%); packing each split's embeddings into
    # a few large shards is a one-off preprocessing job that all runs reuse
    # and that the model sees as byte-identical tensors.
    # -----------------------------------------------------------------------
    AblationRow(
        index=37,
        name="ar_scalar_forgeas_nocofactor",
        description="Cofactor ablation on the best MechSplit config: row 22 "
        "with the AlphaFill cofactor branch removed.",
        v2_config_overrides={
            "use_cofactor": False,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=False,
        notes=(
            "Paired with row 22 (ar_scalar_forgeas), which is identical "
            "except use_cofactor=True. Run on MechSplit over seeds 42/43/44 "
            "and report the 3-seed mean acc_L1/L2/L3 delta against row 22, "
            "with the pooled SD sqrt((s1^2+s2^2)/2) as the noise scale, "
            "matching how Table 3 deltas are read. Budget-matched by "
            "construction: same epochs (50) and patience (8) as row 22."
        ),
    ),
    AblationRow(
        index=38,
        name="gated_ar_forgeas_nocofactor",
        description="Cofactor ablation on the best standard-split config: "
        "row 21 with the AlphaFill cofactor branch removed.",
        v2_config_overrides={
            "use_cofactor": False,
            "use_active_site": True,
            "bridge_type": "gated",
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=False,
        notes=(
            "Paired with row 21 (gated_ar_forgeas), which is identical "
            "except use_cofactor=True. Run on the standard split over seeds "
            "42/43/44. This split is where the cofactor delta is hardest to "
            "read: only 51.8% of the 541 test proteins carry a cofactor "
            "descriptor and all 149 Price proteins carry none, so report the "
            "delta on the NEW-392 and Price-149 subsets separately as well "
            "as pooled. A near-zero pooled delta with a positive NEW-392 "
            "delta is the expected signature if the branch is doing work."
        ),
    ),
    AblationRow(
        index=39,
        name="seq_only_ar",
        description=(
            "Frozen ESM-2 sequence stream only (no structure, cofactor or "
            "ForgeAS) with the autoregressive EC head."
        ),
        v2_config_overrides={
            "use_structure": False,
            "use_cofactor": False,
            "use_active_site": False,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir=None,
        required_artifacts=[],
        enabled=False,
        notes=(
            "J-BHI review M2(a): tests whether structure, cofactor and "
            "ForgeAS add anything over a PLM with the hierarchical head. "
            "Same budget as ar_baseline (50 epochs, patience 8). Disabled "
            "by default so the standard sweep is unchanged; run with --row."
        ),
    ),
    AblationRow(
        index=40,
        name="ar_scalar_forgeas_cofzero",
        description=(
            "Row 22 with every cofactor matrix set to zero at train and test time (branch kept)."
        ),
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
            "cofactor_input_mode": "zero",
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=False,
        notes=(
            "J-BHI review M6: input-level cofactor control at matched capacity. "
            "Identical to row 22 (ar_scalar_forgeas) except cofactor_input_mode; "
            "the branch and its parameters are kept, unlike row 37 which removes "
            "the branch. Run on MechSplit, seeds 42/43/44, with --row."
        ),
    ),
    AblationRow(
        index=41,
        name="ar_scalar_forgeas_cofshuffle",
        description=(
            "Row 22 with cofactor matrices permuted across proteins at train and test time (branch kept)."
        ),
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
            "cofactor_input_mode": "shuffle",
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=False,
        notes=(
            "J-BHI review M6: input-level cofactor control at matched capacity. "
            "Identical to row 22 (ar_scalar_forgeas) except cofactor_input_mode; "
            "the branch and its parameters are kept, unlike row 37 which removes "
            "the branch. Run on MechSplit, seeds 42/43/44, with --row."
        ),
    ),
    AblationRow(
        index=42,
        name="ar_scalar_forgeas_cofnoleak",
        description=(
            "Row 22 with the cofactor descriptor rebuilt from AlphaFill transplants whose "
            "source PDB entry carries no MechSplit test-set EC (branch and input kept)."
        ),
        v2_config_overrides={
            "use_cofactor": True,
            "use_active_site": True,
            "active_site_dim": 2,
            "autoregressive_head": True,
            "epochs": 50,
            "patience": 8,
        },
        active_site_cache_subdir="forgeas_features",
        required_artifacts=[
            "esm_cache",
            "forgeas_main_checkpoint",
            "forgeas_features",
        ],
        enabled=False,
        cofactors_pkl="data/enzymeforge/processed/all_cofactors_noleak_mechsplit.pkl",
        notes=(
            "Leakage control for limitation (vi): identical to row 22 except the cofactor "
            "pickle, built by scripts/cofactor_descriptor_rebuild.py build --exclude-ec-file "
            "with the MechSplit test ECs, applied to train and test proteins alike. Only "
            "valid after the rebuild's verify step reproduces all_cofactors.pkl."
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
