"""Evaluation script for EnzymeForgePredictor.

Loads a trained checkpoint, evaluates on standard and MechSplit test sets,
and writes per-class and aggregate metrics to JSON.

Usage:
    python evaluate.py --checkpoint checkpoints/enzymeforge/best.pt
    python evaluate.py --checkpoint checkpoints/enzymeforge/best.pt --mechsplit data/mechsplit
"""

import argparse
import json
import logging
import os
import sys

import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from enzymeforge.models import EnzymeForgePredictor
from enzymeforge.train.data_loader_ec import create_dataloaders
from enzymeforge.utils.features_extractors import get_adjacency_matrix

logger = logging.getLogger(__name__)


def load_checkpoint(path, device):
    """Load model and config from checkpoint.

    Returns:
        ``(model, config, config_path)``
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    config_path = checkpoint.get("config_path")

    model_cfg = config["model"]
    seq_cfg = config["sequence_encoder"]

    variant = model_cfg.get("variant")
    if variant:
        model = EnzymeForgePredictor(
            input_dim=seq_cfg["input_dim"],
            cofactor_dim=model_cfg.get("cofactor_dim", 21),
            num_ec_classes=model_cfg["num_ec_classes"],
            variant=variant,
        )
    else:
        model = EnzymeForgePredictor(
            input_dim=seq_cfg["input_dim"],
            cofactor_dim=model_cfg.get("cofactor_dim", 21),
            num_ec_classes=model_cfg["num_ec_classes"],
            embed_dim=model_cfg.get("embed_dim", 256),
            num_heads=model_cfg.get("num_heads", 4),
            gearnet_steps=model_cfg.get("gearnet_steps", 1),
            bridge_type=model_cfg.get("bridge_type", "concat"),
            use_cofactor=model_cfg.get("use_cofactor", True),
            bridge_dropout=model_cfg.get("bridge_dropout", 0.2),
            classifier_dropout=model_cfg.get("classifier_dropout", 0.1),
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, config, config_path


def evaluate_loader(model, loader, device, num_classes):
    """Run evaluation on a single data loader.

    Returns:
        Dict with ``aggregate`` and ``per_class`` metrics.
    """
    all_logits = []
    all_targets = []

    with torch.no_grad():
        for embeddings, ec_labels, mask, structure, cofactor in tqdm(loader, desc="Evaluating"):
            embeddings = embeddings.to(device)
            mask = mask.to(device).float()
            structure = structure.to(device).float()
            cofactor = cofactor.to(device).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            logits = model(embeddings, structure, adj, cofactor, mask.bool())

            all_logits.append(logits.cpu())
            all_targets.append(ec_labels.cpu())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)

    return _compute_full_metrics(logits, targets, num_classes)


def _compute_full_metrics(logits, targets, num_classes):
    """Compute aggregate and per-class metrics for single-label classification."""
    preds = logits.argmax(dim=-1)
    accuracy = (preds == targets).float().mean().item()

    per_class = {}
    f1_scores = []

    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).float().sum().item()
        fp = ((preds == c) & (targets != c)).float().sum().item()
        fn = ((preds != c) & (targets == c)).float().sum().item()
        support = int((targets == c).sum().item())

        precision = tp / max(tp + fp, 1e-8)
        recall = tp / max(tp + fn, 1e-8)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        f1_scores.append(f1)

        per_class[f"class_{c}"] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    macro_f1 = sum(f1_scores) / max(len(f1_scores), 1)

    # Top-k accuracy
    top_k_acc = {}
    for k in [1, 3, 5]:
        if k <= num_classes:
            top_k_preds = logits.topk(k, dim=-1).indices
            hits = (top_k_preds == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
            top_k_acc[f"top_{k}"] = round(hits, 4)

    # AUROC (one-vs-rest)
    auroc_scores = _compute_auroc_ovr(logits, targets, num_classes)
    macro_auroc = sum(auroc_scores.values()) / max(len(auroc_scores), 1) if auroc_scores else 0.0

    for c_name, auc_val in auroc_scores.items():
        if c_name in per_class:
            per_class[c_name]["auroc"] = round(auc_val, 4)

    return {
        "aggregate": {
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "f1_max": round(max(f1_scores) if f1_scores else 0.0, 4),
            "macro_auroc": round(macro_auroc, 4),
            **top_k_acc,
        },
        "per_class": per_class,
    }


def _compute_auroc_ovr(logits, targets, num_classes):
    """Compute one-vs-rest AUROC per class via trapezoidal rule."""
    probs = torch.softmax(logits, dim=-1)
    auroc = {}

    for c in range(num_classes):
        y_true = (targets == c).float()
        y_score = probs[:, c]

        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            continue

        sorted_indices = y_score.argsort(descending=True)
        sorted_true = y_true[sorted_indices]

        tps = sorted_true.cumsum(0)
        fps = (1 - sorted_true).cumsum(0)

        total_pos = y_true.sum()
        total_neg = len(y_true) - total_pos

        tpr = tps / total_pos.clamp(min=1)
        fpr = fps / total_neg.clamp(min=1)

        tpr = torch.cat([torch.zeros(1), tpr])
        fpr = torch.cat([torch.zeros(1), fpr])

        auc = torch.trapezoid(tpr, fpr).item()
        auroc[f"class_{c}"] = auc

    return auroc


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate EnzymeForgePredictor")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pt)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Config path override (uses checkpoint's saved config_path by default)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.json",
        help="Output JSON path for results",
    )
    parser.add_argument(
        "--mechsplit",
        type=str,
        default=None,
        help="Path to MechSplit config YAML (optional)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    device_str = args.device or "cpu"
    model, config, saved_config_path = load_checkpoint(args.checkpoint, device_str)

    config_path = args.config or saved_config_path
    if config_path is None:
        raise ValueError(
            "No config path found in checkpoint. Use --config to specify one."
        )

    num_ec_classes = config["model"]["num_ec_classes"]
    results = {}

    # --- Standard test set ---
    loaders = create_dataloaders(config_path)
    standard_metrics = evaluate_loader(model, loaders["test"], device_str, num_ec_classes)
    results["standard_split"] = standard_metrics

    tqdm.write(
        f"Standard split — "
        f"macro-F1: {standard_metrics['aggregate']['macro_f1']} | "
        f"accuracy: {standard_metrics['aggregate']['accuracy']}"
    )

    # --- MechSplit (if provided) ---
    if args.mechsplit:
        mechsplit_loaders = create_dataloaders(args.mechsplit)
        mechsplit_metrics = evaluate_loader(
            model, mechsplit_loaders["test"], device_str, num_ec_classes
        )
        results["mechsplit"] = mechsplit_metrics

        tqdm.write(
            f"MechSplit     — "
            f"macro-F1: {mechsplit_metrics['aggregate']['macro_f1']} | "
            f"accuracy: {mechsplit_metrics['aggregate']['accuracy']}"
        )

    # --- Save results ---
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    tqdm.write(f"Results saved to {args.output}")
