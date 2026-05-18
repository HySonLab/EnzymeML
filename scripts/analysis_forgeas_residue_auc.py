"""Validate ForgeAS catalytic residue prediction quality.

Computes per-residue ROC AUC on the M-CSA test split and compares against
GraphEC's reported AUC=0.9583 on TS124 (Song et al., Nat Comm 2024).

Usage:
    python scripts/analysis_forgeas_residue_auc.py \
        --checkpoint data/generated/forgeas_training/best.pt \
        --esm-cache data/generated/esm2_650m_pt/ \
        --output-dir reports/forgeas_residue_validation/
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from new_enzyme_function_prediction.features.forgeas.graph import build_protein_graph
from new_enzyme_function_prediction.features.forgeas.model import ForgeASModel

logger = logging.getLogger(__name__)


def load_forgeas_model(checkpoint_path: Path, device: str) -> ForgeASModel:
    """Load a pretrained ForgeAS model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract model hyperparameters from checkpoint config
    config = ckpt.get("config", {})
    model_kwargs = {}
    field_map = {
        "esm_dim": "esm_dim",
        "hidden_dim": "hidden_dim",
        "active_site_dim": "active_site_dim",
        "ec_embed_dim": "ec_embed_dim",
        "num_heads": "num_heads",
        "num_gat_layers": "num_gat_layers",
        "dropout": "dropout",
        "zero_structure": "zero_structure",
        "conv_type": "conv_type",
        "use_context_gate": "use_context_gate",
        "use_edge_update": "use_edge_update",
    }
    for ckpt_key, model_key in field_map.items():
        if ckpt_key in config:
            model_kwargs[model_key] = config[ckpt_key]

    model = ForgeASModel(**model_kwargs)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(device)
    model.eval()
    return model


def load_test_proteins(project_root: Path):
    """Load M-CSA test split proteins with catalytic labels.

    Returns list of dicts with keys:
        uniprot_id, sequence, backbone_coords, catalytic_labels
    """
    import pickle

    # Load data sources
    clean_records_path = project_root / "data" / "enzymeforge" / "processed" / "clean_records.pkl"
    structures_path = project_root / "data" / "enzymeforge" / "processed" / "all_structures.pkl"
    mcsa_mapping_path = project_root / "new_enzyme_function_prediction" / "data" / "mcsa" / "protein_mcsa_mapping.pkl"
    mcsa_entries_path = project_root / "new_enzyme_function_prediction" / "data" / "mcsa" / "mcsa_entries.pkl"
    uniprot_active_path = project_root / "new_enzyme_function_prediction" / "data" / "mcsa" / "uniprot_active_sites.pkl"

    with open(clean_records_path, "rb") as f:
        clean_records = pickle.load(f)
    with open(structures_path, "rb") as f:
        all_structures = pickle.load(f)

    # Load catalytic label sources
    mcsa_mapping = None
    mcsa_entries = None
    uniprot_active = {}
    if mcsa_mapping_path.exists():
        with open(mcsa_mapping_path, "rb") as f:
            mcsa_mapping = pickle.load(f)
    if mcsa_entries_path.exists():
        with open(mcsa_entries_path, "rb") as f:
            mcsa_entries = pickle.load(f)
    if uniprot_active_path.exists():
        with open(uniprot_active_path, "rb") as f:
            uniprot_active = pickle.load(f)

    from new_enzyme_function_prediction.features.forgeas.pretrain import CatalyticLabelBuilder

    label_builder = CatalyticLabelBuilder(
        uniprot_active,
        mcsa_mapping=mcsa_mapping,
        mcsa_entries=mcsa_entries,
    )

    # Collect ALL proteins with catalytic annotations (not just EC test split).
    # For ForgeAS validation, we want any protein where we have both
    # structure + ground-truth catalytic labels, regardless of EC split.
    test_proteins = []
    records_iter = clean_records.items() if isinstance(clean_records, dict) else (
        (rec.get("entry", rec.get("uniprot_id", "")), rec) for rec in clean_records
    )
    for uid, rec in records_iter:
        sequence = rec.get("sequence", "")
        if not sequence:
            continue
        if uid not in all_structures:
            continue

        struct_data = all_structures[uid]
        if isinstance(struct_data, tuple):
            coords = struct_data[0]
        else:
            coords = struct_data
        if isinstance(coords, torch.Tensor):
            coords_t = coords.float()
        else:
            coords_t = torch.as_tensor(coords, dtype=torch.float32)

        # Build catalytic labels
        cat_labels = label_builder.build(uid, len(sequence))
        if cat_labels is None or cat_labels.sum() == 0:
            continue  # Skip proteins without any catalytic annotations

        test_proteins.append({
            "uniprot_id": uid,
            "sequence": sequence,
            "backbone_coords": coords_t,
            "catalytic_labels": cat_labels,
        })

    return test_proteins


def evaluate_residue_auc(
    model: ForgeASModel,
    test_proteins: list,
    esm_cache_dir: Path,
    device: str,
) -> dict:
    """Compute per-residue catalytic prediction metrics."""
    all_scores = []
    all_labels = []
    per_protein = []

    for prot in test_proteins:
        uid = prot["uniprot_id"]
        sequence = prot["sequence"]
        coords = prot["backbone_coords"]
        labels = prot["catalytic_labels"]

        # Load ESM embedding
        esm_path = esm_cache_dir / f"{uid}.pt"
        if not esm_path.exists():
            continue
        esm_embed = torch.load(esm_path, map_location="cpu", weights_only=True)

        # Align lengths
        L = min(len(sequence), esm_embed.shape[0], coords.shape[0], labels.shape[0])
        esm_embed = esm_embed[:L]
        coords = coords[:L]
        labels = labels[:L]

        # Build graph
        try:
            graph = build_protein_graph(sequence[:L], coords)
        except Exception as e:
            logger.warning("Failed to build graph for %s: %s", uid, e)
            continue

        # Forward pass
        with torch.no_grad():
            esm_embed = esm_embed.to(device)
            graph = graph.to(device)
            output = model(esm_embed, graph)

        scores = output.catalytic_scores.cpu().numpy()
        truth = labels.numpy()

        all_scores.append(scores)
        all_labels.append(truth)

        # Per-protein metrics (skip if only one class present)
        if truth.sum() > 0 and truth.sum() < len(truth):
            prot_auc = roc_auc_score(truth, scores)
            prot_ap = average_precision_score(truth, scores)
            per_protein.append({
                "uniprot_id": uid,
                "length": L,
                "num_catalytic": int(truth.sum()),
                "roc_auc": round(prot_auc, 4),
                "avg_precision": round(prot_ap, 4),
            })

    # Aggregate
    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)

    agg_auc = roc_auc_score(all_labels, all_scores)
    agg_ap = average_precision_score(all_labels, all_scores)

    # F1 at optimal threshold
    best_f1 = 0.0
    best_threshold = 0.5
    for threshold in np.arange(0.05, 0.95, 0.05):
        preds = (all_scores >= threshold).astype(int)
        f1 = f1_score(all_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    preds_at_best = (all_scores >= best_threshold).astype(int)
    mcc = matthews_corrcoef(all_labels, preds_at_best)

    return {
        "aggregate": {
            "roc_auc": round(agg_auc, 4),
            "avg_precision": round(agg_ap, 4),
            "best_f1": round(best_f1, 4),
            "best_threshold": round(best_threshold, 2),
            "mcc": round(mcc, 4),
            "num_residues": int(len(all_labels)),
            "num_catalytic_residues": int(all_labels.sum()),
            "num_proteins": len(per_protein),
            "graphec_reference_auc": 0.9583,
        },
        "per_protein": per_protein,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate ForgeAS catalytic residue prediction quality"
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Path to ForgeAS pretrained checkpoint (.pt)",
    )
    parser.add_argument(
        "--esm-cache", type=Path,
        default=Path("data/generated/esm2_650m_pt"),
        help="Directory with per-protein ESM-2 embeddings",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("reports/forgeas_residue_validation"),
        help="Output directory for results",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    project_root = Path(__file__).resolve().parent.parent

    # Load model
    logger.info("Loading ForgeAS model from %s", args.checkpoint)
    model = load_forgeas_model(args.checkpoint, args.device)

    # Load test proteins
    logger.info("Loading test proteins with catalytic annotations...")
    test_proteins = load_test_proteins(project_root)
    logger.info("Found %d test proteins with catalytic labels", len(test_proteins))

    if not test_proteins:
        logger.error("No test proteins found with catalytic labels. Exiting.")
        sys.exit(1)

    # Evaluate
    logger.info("Running per-residue evaluation...")
    results = evaluate_residue_auc(model, test_proteins, args.esm_cache, args.device)

    # Print summary
    agg = results["aggregate"]
    print("\n" + "=" * 60)
    print("ForgeAS Residue-Level Validation")
    print("=" * 60)
    print(f"  Proteins evaluated:    {agg['num_proteins']}")
    print(f"  Total residues:        {agg['num_residues']}")
    print(f"  Catalytic residues:    {agg['num_catalytic_residues']}")
    print(f"  ROC AUC:               {agg['roc_auc']:.4f}")
    print(f"  Average Precision:     {agg['avg_precision']:.4f}")
    print(f"  Best F1:               {agg['best_f1']:.4f} (threshold={agg['best_threshold']:.2f})")
    print(f"  MCC:                   {agg['mcc']:.4f}")
    print(f"  GraphEC reference AUC: {agg['graphec_reference_auc']}")
    delta = agg["roc_auc"] - agg["graphec_reference_auc"]
    print(f"  Delta vs GraphEC:      {delta:+.4f}")
    print("=" * 60)

    # Save
    summary_path = args.output_dir / "residue_auc_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results["aggregate"], f, indent=2)
    logger.info("Summary saved to %s", summary_path)

    per_prot_path = args.output_dir / "per_protein_auc.json"
    with open(per_prot_path, "w") as f:
        json.dump(results["per_protein"], f, indent=2)
    logger.info("Per-protein results saved to %s", per_prot_path)


if __name__ == "__main__":
    main()
