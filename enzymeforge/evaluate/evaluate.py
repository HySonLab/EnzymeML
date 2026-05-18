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
import pickle
import sys
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from enzymeforge.evaluate.metrics import compute_metrics
from enzymeforge.models import EnzymeForgePredictor
from enzymeforge.train.data_loader_ec import create_dataloaders
from enzymeforge.train.train_enzymeforge import build_ec_hierarchy, build_ec_tree
from enzymeforge.utils.features_extractors import get_adjacency_matrix

logger = logging.getLogger(__name__)


def _infer_num_ec_classes(state_dict):
    """Infer num_ec_classes from checkpoint state_dict.

    Checks the output layer of ec_classifier, cosine_head, or evidential_head.
    Returns the inferred count, or None if not inferrable.
    """
    # Flat classifier: ec_classifier.3.weight has shape [num_ec_classes, hidden]
    key = "ec_classifier.3.weight"
    if key in state_dict:
        return state_dict[key].shape[0]
    # Cosine classifier: cosine_head.weight has shape [num_ec_classes, hidden]
    key = "cosine_head.weight"
    if key in state_dict:
        return state_dict[key].shape[0]
    # Evidential head: evidential_head_module.output.weight
    key = "evidential_head_module.output.weight"
    if key in state_dict:
        return state_dict[key].shape[0]
    return None


def load_checkpoint(path, device, variant_override=None, num_ec_classes_override=None):
    """Load model and config from checkpoint.

    Args:
        path: Checkpoint ``.pt`` path.
        device: Target device string.
        variant_override: If provided, use this variant name instead of the
            one stored in the checkpoint config (useful when the training
            script did not persist the variant).
        num_ec_classes_override: If provided, use this instead of the value
            in the checkpoint config.

    Returns:
        ``(model, config, config_path)``
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    config_path = checkpoint.get("config_path")

    model_cfg = config["model"]
    seq_cfg = config["sequence_encoder"]

    # Infer input_dim from state_dict when config is stale
    state_dict = checkpoint["model_state_dict"]
    if "embedding_proj.weight" in state_dict:
        actual_input_dim = state_dict["embedding_proj.weight"].shape[1]
        if seq_cfg["input_dim"] != actual_input_dim:
            logger.warning(
                "Config input_dim=%d != checkpoint weight dim=%d; using %d",
                seq_cfg["input_dim"], actual_input_dim, actual_input_dim,
            )
            seq_cfg["input_dim"] = actual_input_dim

    # Infer num_ec_classes: CLI override > state_dict inference > config value
    if num_ec_classes_override is not None:
        num_ec_classes = num_ec_classes_override
    else:
        inferred = _infer_num_ec_classes(state_dict)
        if inferred is not None and inferred != model_cfg.get("num_ec_classes"):
            logger.warning(
                "Config num_ec_classes=%s != checkpoint weight dim=%d; using %d",
                model_cfg.get("num_ec_classes"), inferred, inferred,
            )
            num_ec_classes = inferred
        else:
            num_ec_classes = inferred or model_cfg["num_ec_classes"]
    model_cfg["num_ec_classes"] = num_ec_classes

    variant = variant_override or model_cfg.get("variant")

    # Build EC hierarchy/tree if needed (required for hierarchical/AR heads)
    ec_level_sizes = None
    ec_tree = None
    if variant and config_path:
        _, ec_level_sizes = build_ec_hierarchy(config_path)
        tree, ar_sizes = build_ec_tree(config_path)
        if ar_sizes is not None:
            ec_tree = tree
            ec_level_sizes = ar_sizes

    if variant:
        model = EnzymeForgePredictor(
            input_dim=seq_cfg["input_dim"],
            cofactor_dim=model_cfg.get("cofactor_dim", 21),
            num_ec_classes=num_ec_classes,
            variant=variant,
            ec_level_sizes=ec_level_sizes,
            ec_tree=ec_tree,
        )
    else:
        model = EnzymeForgePredictor(
            input_dim=seq_cfg["input_dim"],
            cofactor_dim=model_cfg.get("cofactor_dim", 21),
            num_ec_classes=num_ec_classes,
            embed_dim=model_cfg.get("embed_dim", 256),
            num_heads=model_cfg.get("num_heads", 4),
            gearnet_steps=model_cfg.get("gearnet_steps", 1),
            bridge_type=model_cfg.get("bridge_type", "concat"),
            use_cofactor=model_cfg.get("use_cofactor", True),
            bridge_dropout=model_cfg.get("bridge_dropout", 0.2),
            classifier_dropout=model_cfg.get("classifier_dropout", 0.1),
        )

    # Load with strict=False to handle architecture drift (missing/unexpected keys)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning("Missing keys in checkpoint (new components): %s", missing)
    if unexpected:
        logger.warning("Unexpected keys in checkpoint (removed components): %s", unexpected)

    model.to(device)
    model.eval()

    return model, config, config_path


def evaluate_loader(model, loader, device, num_classes):
    """Run evaluation on a single data loader.

    Handles both standard models (return tensor) and AR models (return dict
    with ``global_level_4`` logits and per-level outputs).

    Returns:
        Dict with ``aggregate`` and ``per_class`` metrics.
    """
    use_ar = (getattr(model, 'use_autoregressive_head', False)
              and model.autoregressive_head_module is not None)

    all_logits = []
    all_targets = []
    level_logits = {lvl: [] for lvl in range(1, 5)} if use_ar else None
    ar_full_to_levels = None
    if use_ar:
        ar_full_to_levels = model.autoregressive_head_module.full_to_levels

    with torch.no_grad():
        for embeddings, ec_labels, mask, structure, cofactor in tqdm(loader, desc="Evaluating"):
            embeddings = embeddings.to(device)
            mask = mask.to(device).float()
            structure = structure.to(device).float()
            cofactor = cofactor.to(device).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            output = model(embeddings, structure, adj, cofactor, mask.bool())

            if isinstance(output, dict):
                if use_ar and "global_level_4" in output:
                    logits = output["global_level_4"]
                else:
                    logits = output["logits"]
                if use_ar:
                    for lvl in range(1, 5):
                        key = f"global_level_{lvl}"
                        if key in output:
                            level_logits[lvl].append(output[key].cpu())
            else:
                logits = output

            all_logits.append(logits.cpu())
            all_targets.append(ec_labels.cpu())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)

    metrics = compute_metrics(logits, targets, num_classes,
                              per_class=True, auroc=True)
    per_class_data = metrics.pop("per_class", {})
    results = {
        "aggregate": {k: round(v, 4) if isinstance(v, float) else v
                      for k, v in metrics.items()},
        "per_class": per_class_data,
        "_logits": logits,
        "_targets": targets,
    }

    # Add per-level accuracy for AR models
    if use_ar and ar_full_to_levels is not None:
        targets_per_level = ar_full_to_levels[targets]
        for lvl in range(1, 5):
            if level_logits[lvl]:
                lvl_logits = torch.cat(level_logits[lvl])
                lvl_preds = lvl_logits.argmax(dim=-1)
                lvl_acc = (lvl_preds == targets_per_level[:, lvl - 1]).float().mean().item()
                results["aggregate"][f"acc_L{lvl}"] = round(lvl_acc, 4)

    return results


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
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Model variant override (e.g. 'baseline_ar', 'enzymeforge_v4_ar'). "
             "Use when the checkpoint config does not store the variant.",
    )
    parser.add_argument(
        "--num-ec-classes",
        type=int,
        default=None,
        help="Override num_ec_classes (auto-inferred from checkpoint by default)",
    )
    parser.add_argument(
        "--label-diffusion",
        action="store_true",
        help="Apply GraphEC-style label diffusion post-processing (standard split only)",
    )
    parser.add_argument(
        "--label-diffusion-lam",
        type=float,
        default=1.0,
        help="Label diffusion regularization strength (higher = more homology influence)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="standard",
        choices=["standard", "mechsplit"],
        help="Which split is being evaluated (guards against diffusion on mechsplit)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    device_str = args.device or "cpu"
    model, config, saved_config_path = load_checkpoint(
        args.checkpoint, device_str, variant_override=args.variant,
        num_ec_classes_override=args.num_ec_classes,
    )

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

    agg = standard_metrics["aggregate"]
    level_str = ""
    if any(k.startswith("acc_L") for k in agg):
        levels = ", ".join(f"L{i}={agg.get(f'acc_L{i}', 0):.4f}" for i in range(1, 5))
        level_str = f" | levels=[{levels}]"
    tqdm.write(
        f"Standard split — "
        f"macro-F1: {agg['macro_f1']} | "
        f"F1-max: {agg['f1_max']} | "
        f"accuracy: {agg['accuracy']}"
        f"{level_str}"
    )

    # --- Label diffusion (GraphEC-style post-processing, standard split only) ---
    if args.label_diffusion:
        if args.split == "mechsplit" or args.mechsplit:
            raise ValueError(
                "Label diffusion must NOT be used on MechSplit (zero EC overlap "
                "between train/test — homologs propagate wrong labels). "
                "Remove --label-diffusion or use --split standard."
            )

        from enzymeforge_v2.label_diffusion import LabelDiffuser

        # Load training data for diffusion
        project_root = Path(config_path).resolve().parent.parent
        clean_records_path = project_root / "data" / "enzymeforge" / "processed" / "clean_records.pkl"
        ec_mapping_path = project_root / "data" / "enzymeforge" / "processed" / "ec_mapping.pkl"

        with open(clean_records_path, "rb") as f:
            clean_records = pickle.load(f)
        with open(ec_mapping_path, "rb") as f:
            ec_mapping = pickle.load(f)

        # Build ec_to_idx from mapping
        if isinstance(ec_mapping, dict):
            ec_to_idx = ec_mapping
        else:
            ec_to_idx = {ec: i for i, ec in enumerate(ec_mapping)}

        # Separate train vs test records
        train_sequences = {}
        train_labels = {}
        test_uids = []
        test_sequences = {}
        for uid, rec in clean_records.items():
            split = rec.get("split", "train")
            seq = rec.get("sequence", "")
            ec = rec.get("ec", rec.get("ec_number", ""))
            if split in ("new392", "price149"):
                test_uids.append(uid)
                test_sequences[uid] = seq
            elif split == "train":
                if ec in ec_to_idx:
                    train_sequences[uid] = seq
                    train_labels[uid] = ec_to_idx[ec]

        raw_logits = standard_metrics["_logits"]
        raw_probs = torch.softmax(raw_logits, dim=-1)

        diffuser = LabelDiffuser(
            train_sequences=train_sequences,
            train_labels=train_labels,
            num_classes=num_ec_classes,
        )
        refined_probs = diffuser.refine(
            test_uids=test_uids,
            test_sequences=test_sequences,
            initial_probs=raw_probs,
            lam=args.label_diffusion_lam,
        )

        # Recompute metrics on refined probabilities (use log-probs as logits)
        refined_logits = torch.log(refined_probs.clamp(min=1e-8))
        targets = standard_metrics["_targets"]
        refined_metrics = compute_metrics(
            refined_logits, targets, num_ec_classes,
            per_class=True, auroc=True,
        )
        refined_per_class = refined_metrics.pop("per_class", {})
        results["standard_split_diffusion"] = {
            "aggregate": {k: round(v, 4) if isinstance(v, float) else v
                          for k, v in refined_metrics.items()},
            "per_class": refined_per_class,
            "diffusion_params": {
                "lam": args.label_diffusion_lam,
                "num_train_sequences": len(train_sequences),
                "num_test_sequences": len(test_uids),
            },
        }

        ragg = results["standard_split_diffusion"]["aggregate"]
        delta_f1 = ragg["macro_f1"] - agg["macro_f1"]
        tqdm.write(
            f"+ Diffusion   — "
            f"macro-F1: {ragg['macro_f1']} | "
            f"F1-max: {ragg['f1_max']} | "
            f"accuracy: {ragg['accuracy']} | "
            f"delta-F1: {delta_f1:+.4f}"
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

    # --- Save results (strip internal tensor fields) ---
    serializable = {}
    for key, val in results.items():
        if isinstance(val, dict):
            serializable[key] = {
                k: v for k, v in val.items() if not k.startswith("_")
            }
        else:
            serializable[key] = val

    with open(args.output, "w") as f:
        json.dump(serializable, f, indent=2)

    tqdm.write(f"Results saved to {args.output}")
