"""Attention and gating weight extraction for the v2 ablation paper (Fig 6).

Loads a trained v2 checkpoint, runs inference with ``return_attention=True``,
and produces:

1. Per-residue pooling attention weights — which residues drive classification
2. Per-residue, per-modality gating weights (gated fusion only) — how much
   each modality contributes at each position
3. Overlay of attention on known catalytic residues (from M-CSA / UniProt)

Usage:
    python scripts/analysis_attention.py \
        --checkpoint reports/ablation_sweep_standard/gated_forgeas/checkpoint.pt \
        --uniprot-ids P00698 P69905 P07477 \
        --output-dir reports/attention_analysis/

    python scripts/analysis_attention.py \
        --sweep-dir reports/ablation_sweep_standard \
        --row gated_forgeas \
        --uniprot-ids P00698 P69905 P07477
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    V2Record,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.model import EnzymeForgeV2Predictor
from enzymeforge_v2.train import V2TrainingConfig

logger = logging.getLogger(__name__)

# Modality names matching the branch order in EnzymeForgeV2Predictor.forward.
MODALITY_NAMES_FULL = ["sequence", "structure", "cofactor", "active_site"]


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_attention_for_protein(
    model: EnzymeForgeV2Predictor,
    record: V2Record,
    *,
    device: str = "cpu",
    active_site_cache_dir: Path,
    active_site_dim: int = 130,
) -> dict:
    """Run a single protein through the model with return_attention=True.

    Returns a dict with:
        - uniprot_id: str
        - length: int
        - predicted_class: int
        - pool_attn: [L] numpy array (attention pooling weights)
        - gate_weights: [L, N] numpy array or None (gated fusion weights)
        - modality_names: list of str
    """
    device = torch.device(device)
    model.to(device)
    model.eval()

    # Build a single-protein dataset to get the collated batch
    dataset = EnzymeForgeV2Dataset(
        [record],
        active_site_cache_dir=active_site_cache_dir,
        active_site_dim=active_site_dim,
        missing_policy="zero",
    )
    item = dataset[0]

    # Manually create a batch of size 1
    batch = enzymeforge_v2_collate([item])
    L = record.length

    output, attn_info = model(
        embeddings=batch["embedding"].to(device),
        structure_feats=batch["structure"].to(device),
        adj_matrix=batch["adj_matrix"].to(device),
        cofactor_feats=batch["cofactor"].to(device) if model.use_cofactor else None,
        active_site_feats=batch["active_site"].to(device) if model.use_active_site else None,
        mask=batch["mask"].to(device),
        return_attention=True,
    )

    if isinstance(output, dict):
        logits = output["logits"]
    else:
        logits = output
    pred_class = int(logits.argmax(dim=-1).item())

    # Pool attention: [B, 1, L] → [L]
    pool_attn = None
    if attn_info.get("pool_attn") is not None:
        pool_attn = attn_info["pool_attn"][0, 0, :L].cpu().numpy()

    # Gate weights: [B, L, N] → [L, N]
    gate_weights = None
    modality_names = _get_modality_names(model)
    if attn_info.get("gate_weights") is not None:
        gate_weights = attn_info["gate_weights"][0, :L, :].cpu().numpy()

    return {
        "uniprot_id": record.uniprot_id,
        "length": L,
        "predicted_class": pred_class,
        "pool_attn": pool_attn,
        "gate_weights": gate_weights,
        "modality_names": modality_names,
    }


def _get_modality_names(model: EnzymeForgeV2Predictor) -> list[str]:
    """Return ordered list of modality names matching the branch order."""
    names = ["sequence", "structure"]
    if model.use_cofactor:
        names.append("cofactor")
    if model.use_active_site:
        names.append("active_site")
    return names


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_pool_attention(
    attn_data: dict,
    output_path: Path,
    *,
    catalytic_positions: list[int] | None = None,
) -> None:
    """Plot per-residue pooling attention as a bar chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plot")
        return

    pool_attn = attn_data["pool_attn"]
    if pool_attn is None:
        logger.warning("No pooling attention weights for %s", attn_data["uniprot_id"])
        return

    L = len(pool_attn)
    fig, ax = plt.subplots(figsize=(max(10, L * 0.05), 4))

    colors = ["#3498db"] * L
    if catalytic_positions:
        for pos in catalytic_positions:
            if 0 <= pos < L:
                colors[pos] = "#e74c3c"

    ax.bar(range(L), pool_attn, color=colors, width=1.0, edgecolor="none")
    ax.set_xlabel("Residue Position")
    ax.set_ylabel("Attention Weight")
    ax.set_title(f"Pooling Attention — {attn_data['uniprot_id']} (L={L})")

    if catalytic_positions:
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#e74c3c", label="Catalytic residue"),
            Patch(facecolor="#3498db", label="Non-catalytic"),
        ]
        ax.legend(handles=legend_elements, loc="upper right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote pooling attention plot: %s", output_path)


def plot_gate_weights(
    attn_data: dict,
    output_path: Path,
    *,
    catalytic_positions: list[int] | None = None,
) -> None:
    """Plot per-residue, per-modality gating weights as a stacked area chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plot")
        return

    gate_weights = attn_data["gate_weights"]
    if gate_weights is None:
        logger.warning("No gate weights for %s (concat fusion?)", attn_data["uniprot_id"])
        return

    L, N = gate_weights.shape
    modality_names = attn_data["modality_names"]
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"][:N]

    fig, ax = plt.subplots(figsize=(max(10, L * 0.05), 5))

    # Stacked area
    bottom = np.zeros(L)
    for i in range(N):
        label = modality_names[i] if i < len(modality_names) else f"branch_{i}"
        ax.fill_between(range(L), bottom, bottom + gate_weights[:, i],
                        label=label, color=colors[i], alpha=0.7)
        bottom += gate_weights[:, i]

    # Mark catalytic residues
    if catalytic_positions:
        for pos in catalytic_positions:
            if 0 <= pos < L:
                ax.axvline(pos, color="red", linewidth=0.5, alpha=0.5)

    ax.set_xlabel("Residue Position")
    ax.set_ylabel("Gate Weight (softmax)")
    ax.set_title(f"Modality Gating — {attn_data['uniprot_id']} (L={L})")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, L - 1)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote gating weights plot: %s", output_path)


def plot_gate_summary(
    all_attn_data: list[dict],
    output_path: Path,
) -> None:
    """Bar chart of mean gate weight per modality across all proteins."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plot")
        return

    gate_data = [d for d in all_attn_data if d["gate_weights"] is not None]
    if not gate_data:
        logger.warning("No gate weight data to summarize")
        return

    modality_names = gate_data[0]["modality_names"]
    N = len(modality_names)
    means = np.zeros(N)
    count = 0
    for d in gate_data:
        means += d["gate_weights"].mean(axis=0)
        count += 1
    means /= max(count, 1)

    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"][:N]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(modality_names, means, color=colors)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Mean Gate Weight")
    ax.set_title(f"Average Modality Importance ({count} proteins)")
    ax.set_ylim(0, max(means) * 1.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote gate summary: %s", output_path)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_from_checkpoint(
    checkpoint_path: Path, *, device: str = "cpu"
) -> tuple[EnzymeForgeV2Predictor, V2TrainingConfig]:
    """Load a trained model from a checkpoint file."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config_dict = ckpt.get("config", {})

    known = set(V2TrainingConfig.__dataclass_fields__)
    filtered = {k: v for k, v in config_dict.items() if k in known and v is not None}
    for k in ("active_site_cache_dir", "clean_records_pkl", "structures_pkl",
              "cofactors_pkl", "embeddings_pt_dir", "output_dir"):
        if k in filtered and filtered[k] is not None and not isinstance(filtered[k], Path):
            filtered[k] = Path(str(filtered[k]))
    config = V2TrainingConfig(**filtered)

    model = config.new_model()
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, config


def load_catalytic_positions(uniprot_id: str) -> list[int]:
    """Load known catalytic positions from UniProt active site annotations."""
    pkl_path = (
        PROJECT_ROOT / "new_enzyme_function_prediction/data/"
        "uniprot_active_sites/uniprot_active_sites.pkl"
    )
    if not pkl_path.exists():
        return []
    with open(pkl_path, "rb") as fh:
        data = pickle.load(fh)
    sites = data.get(uniprot_id, [])
    positions = []
    for site in sites:
        start = int(site.get("start", 0)) - 1
        end = int(site.get("end", start + 1)) - 1
        for pos in range(max(start, 0), end + 1):
            positions.append(pos)
    return sorted(set(positions))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract and visualize attention/gating weights from v2 models.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path,
                       help="Direct path to a v2 checkpoint.")
    group.add_argument("--sweep-dir", type=Path,
                       help="Sweep directory (use with --row).")
    parser.add_argument("--row", type=str, default=None,
                        help="Row name within --sweep-dir.")
    parser.add_argument("--uniprot-ids", nargs="+", required=True,
                        help="UniProt IDs to analyze.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    # Resolve checkpoint path
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        if args.row is None:
            parser.error("--row is required when using --sweep-dir")
        ckpt_path = args.sweep_dir / args.row / "checkpoint.pt"

    output_dir = args.output_dir or PROJECT_ROOT / "reports" / "attention_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading model from %s", ckpt_path)
    model, config = load_model_from_checkpoint(ckpt_path, device=args.device)

    # Load EC mapping
    ec_mapping_pkl = PROJECT_ROOT / "data/enzymeforge/processed/ec_mapping.pkl"
    ec_label_map: dict[str, int] = {}
    idx_to_ec: dict[int, str] = {}
    if ec_mapping_pkl.exists():
        with open(ec_mapping_pkl, "rb") as fh:
            ec_mapping = pickle.load(fh)
        ec_label_map = ec_mapping["ec_to_idx"]
        idx_to_ec = {v: k for k, v in ec_label_map.items()}

    # Build records for requested proteins
    records = build_records_from_pickles(
        args.uniprot_ids,
        clean_records_pkl=config.clean_records_pkl or (
            PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl"
        ),
        structures_pkl=config.structures_pkl or (
            PROJECT_ROOT / "data/enzymeforge/processed/all_structures.pkl"
        ),
        cofactors_pkl=config.cofactors_pkl or (
            PROJECT_ROOT / "data/enzymeforge/processed/all_cofactors.pkl"
        ),
        embeddings_pt_dir=config.embeddings_pt_dir or (
            PROJECT_ROOT / "data/generated/esm2_650m_pt"
        ),
        ec_label_map=ec_label_map if ec_label_map else None,
    )
    logger.info("Built %d records for %d requested IDs", len(records), len(args.uniprot_ids))

    cache_dir = config.active_site_cache_dir or (
        PROJECT_ROOT / "data/generated/forgeas_features"
    )

    all_attn_data = []
    for record in records:
        logger.info("Extracting attention for %s (L=%d)", record.uniprot_id, record.length)
        attn_data = extract_attention_for_protein(
            model, record,
            device=args.device,
            active_site_cache_dir=cache_dir,
            active_site_dim=config.active_site_dim,
        )

        pred_ec = idx_to_ec.get(attn_data["predicted_class"], "?")
        logger.info("  Predicted EC: %s (class %d)", pred_ec, attn_data["predicted_class"])

        # Load catalytic annotations for overlay
        cat_positions = load_catalytic_positions(record.uniprot_id)
        if cat_positions:
            logger.info("  Known catalytic positions: %s", cat_positions)

        # Save plots
        uid = record.uniprot_id
        plot_pool_attention(
            attn_data, output_dir / f"{uid}_pool_attn.png",
            catalytic_positions=cat_positions,
        )
        plot_gate_weights(
            attn_data, output_dir / f"{uid}_gate_weights.png",
            catalytic_positions=cat_positions,
        )

        # Save raw data as JSON-compatible dict
        save_data = {
            "uniprot_id": uid,
            "length": attn_data["length"],
            "predicted_class": attn_data["predicted_class"],
            "predicted_ec": pred_ec,
            "modality_names": attn_data["modality_names"],
            "catalytic_positions": cat_positions,
        }
        if attn_data["pool_attn"] is not None:
            save_data["pool_attn"] = attn_data["pool_attn"].tolist()
        if attn_data["gate_weights"] is not None:
            save_data["gate_weights_mean"] = attn_data["gate_weights"].mean(axis=0).tolist()
            # Mean gate weight at catalytic vs non-catalytic positions
            if cat_positions:
                cat_set = set(cat_positions)
                cat_mask = np.array([i in cat_set for i in range(attn_data["length"])])
                if cat_mask.any():
                    save_data["gate_weights_catalytic_mean"] = (
                        attn_data["gate_weights"][cat_mask].mean(axis=0).tolist()
                    )
                if (~cat_mask).any():
                    save_data["gate_weights_noncatalytic_mean"] = (
                        attn_data["gate_weights"][~cat_mask].mean(axis=0).tolist()
                    )

        json_path = output_dir / f"{uid}_attention.json"
        with open(json_path, "w") as f:
            json.dump(save_data, f, indent=2)
        logger.info("  Wrote %s", json_path)

        all_attn_data.append(attn_data)

    # Summary plot across all proteins
    if all_attn_data:
        plot_gate_summary(all_attn_data, output_dir / "gate_summary.png")

    logger.info("Done. Results in %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
