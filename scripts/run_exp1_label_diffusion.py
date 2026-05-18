"""Exp 1: Evaluate label diffusion on existing forgeas_full_frozen checkpoint.

Re-runs the v2 evaluation on standard split with and without GraphEC-style
label diffusion post-processing, and reports the delta.

Usage:
    conda run -n enzymeml_venv_3.10 python scripts/run_exp1_label_diffusion.py \
        --row-dir reports/ablation_sweep_standard/forgeas_full_frozen \
        --device cuda:0
"""
import argparse
import json
import logging
import pickle
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.label_diffusion import LabelDiffuser
from enzymeforge_v2.model import EnzymeForgeV2Predictor
from enzymeforge_v2.train import V2TrainingConfig, evaluate_on_loader

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_v2_checkpoint(row_dir: Path, device: str):
    """Load a v2 checkpoint and reconstruct the model."""
    ckpt_path = row_dir / "checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config_dict = ckpt["config"]

    # Reconstruct V2TrainingConfig from saved config
    config = V2TrainingConfig(**{
        k: v for k, v in config_dict.items()
        if k in V2TrainingConfig.__dataclass_fields__
    })

    model = config.new_model()
    # Load best model state if available, else model_state_dict
    state = ckpt.get("best_model_state", ckpt.get("model_state_dict"))
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model, config


def build_test_loader(config: V2TrainingConfig):
    """Build a test-only DataLoader from the standard split."""
    processed = PROJECT_ROOT / "data" / "enzymeforge" / "processed"

    # Load clean_records to get test UIDs and EC mapping
    with open(processed / "clean_records.pkl", "rb") as f:
        clean_records = pickle.load(f)

    # Build EC label map (same format as sweep uses)
    ec_mapping_path = processed / "ec_mapping.pkl"
    with open(ec_mapping_path, "rb") as f:
        ec_mapping = pickle.load(f)
    if isinstance(ec_mapping, dict) and "ec_to_idx" in ec_mapping:
        ec_to_idx = ec_mapping["ec_to_idx"]
    elif isinstance(ec_mapping, dict):
        ec_to_idx = ec_mapping
    else:
        ec_to_idx = {ec: i for i, ec in enumerate(ec_mapping)}

    # Identify test UIDs
    test_uids = []
    records_iter = clean_records if isinstance(clean_records, list) else clean_records.values()
    for rec in records_iter:
        uid = rec.get("entry", rec.get("uniprot_id", ""))
        split = rec.get("split", "train")
        if split in ("new392", "price149"):
            test_uids.append(uid)

    logger.info("Found %d test UIDs, ec_to_idx has %d classes", len(test_uids), len(ec_to_idx))

    # Use ESM-2 650M embeddings (1280-dim) which match the v2 sweep checkpoints
    esm2_embed_dir = PROJECT_ROOT / "data" / "generated" / "esm2_650m_pt"
    if not esm2_embed_dir.exists():
        # Fallback to v1 embeddings (1152-dim ESM-C)
        esm2_embed_dir = processed / "embeddings_pt"
    logger.info("Using embeddings from %s", esm2_embed_dir)

    records = build_records_from_pickles(
        test_uids,
        clean_records_pkl=processed / "clean_records.pkl",
        structures_pkl=processed / "all_structures.pkl",
        cofactors_pkl=processed / "all_cofactors.pkl",
        embeddings_pt_dir=esm2_embed_dir,
        ec_label_map=ec_to_idx,
    )
    logger.info("Test records: %d", len(records))

    active_site_cache = (
        PROJECT_ROOT / "data" / "generated" / "forgeas_features"
        if config.use_active_site else None
    )
    ds = EnzymeForgeV2Dataset(
        records,
        active_site_cache_dir=active_site_cache,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=16, shuffle=False, num_workers=0,
        collate_fn=enzymeforge_v2_collate,
    )
    return loader, records


def collect_probs_and_targets(model, loader, device, config):
    """Run inference and collect probabilities + targets."""
    model.eval()
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            output = model(
                embeddings=batch["embedding"].to(device),
                structure_feats=batch["structure"].to(device),
                adj_matrix=batch["adj_matrix"].to(device),
                cofactor_feats=batch["cofactor"].to(device) if config.use_cofactor else None,
                active_site_feats=batch["active_site"].to(device) if config.use_active_site else None,
                mask=batch["mask"].to(device),
            )
            if isinstance(output, dict):
                logits = output["logits"]
            else:
                logits = output
            probs = torch.softmax(logits, dim=-1).detach().cpu()
            all_probs.append(probs)
            all_targets.append(batch["ec_labels"].detach().cpu())

    return torch.cat(all_probs), torch.cat(all_targets)


def compute_metrics_from_probs(probs, targets):
    """Compute macro F1, accuracy, f1_max from prob tensor."""
    from enzymeforge_v2.train import _macro_f1_from_labels, _threshold_sweep_f1_max

    preds = probs.argmax(dim=-1)
    acc = float((preds == targets).float().mean().item())
    macro_f1 = _macro_f1_from_labels(preds, targets)
    f1_max = _threshold_sweep_f1_max(probs, targets)

    n, C = probs.shape
    top_k = {}
    for k in (1, 3, 5):
        k_eff = min(k, C)
        topk = probs.topk(k_eff, dim=-1).indices
        correct = (topk == targets.unsqueeze(-1)).any(dim=-1)
        top_k[k] = float(correct.float().mean().item())

    return {
        "num_samples": int(n),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "f1_max": round(f1_max, 4),
        "top_1": round(top_k[1], 4),
        "top_3": round(top_k[3], 4),
        "top_5": round(top_k[5], 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Exp 1: Label diffusion evaluation")
    parser.add_argument("--row-dir", type=Path, required=True,
                        help="Path to a completed sweep row dir (e.g., reports/ablation_sweep_standard/forgeas_full_frozen)")
    parser.add_argument("--lam", type=float, default=1.0,
                        help="Label diffusion lambda (higher = more homology influence)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output dir (default: reports/ablation_sweep_standard/diffusion_forgeas/)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    output_dir = args.output_dir or (PROJECT_ROOT / "reports" / "ablation_sweep_standard" / "diffusion_forgeas")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load model
    logger.info("Loading checkpoint from %s", args.row_dir)
    model, config = load_v2_checkpoint(args.row_dir, args.device)

    # 2. Build test loader
    logger.info("Building test loader...")
    loader, test_records = build_test_loader(config)

    # 3. Collect raw predictions
    logger.info("Running inference...")
    raw_probs, targets = collect_probs_and_targets(model, loader, args.device, config)
    raw_metrics = compute_metrics_from_probs(raw_probs, targets)
    logger.info("Raw metrics: acc=%.4f, macro_f1=%.4f, f1_max=%.4f",
                raw_metrics["accuracy"], raw_metrics["macro_f1"], raw_metrics["f1_max"])

    # 4. Run label diffusion
    logger.info("Loading training data for label diffusion...")
    processed = PROJECT_ROOT / "data" / "enzymeforge" / "processed"
    with open(processed / "clean_records.pkl", "rb") as f:
        clean_records_raw = pickle.load(f)

    # Build ec_to_idx (same format as sweep)
    ec_mapping_path = processed / "ec_mapping.pkl"
    with open(ec_mapping_path, "rb") as f:
        ec_mapping_raw = pickle.load(f)
    if isinstance(ec_mapping_raw, dict) and "ec_to_idx" in ec_mapping_raw:
        ec_to_idx_diff = ec_mapping_raw["ec_to_idx"]
    elif isinstance(ec_mapping_raw, dict):
        ec_to_idx_diff = ec_mapping_raw
    else:
        ec_to_idx_diff = {ec: i for i, ec in enumerate(ec_mapping_raw)}

    train_sequences = {}
    train_labels = {}
    test_uids_diff = []
    test_sequences = {}

    records_iter = clean_records_raw if isinstance(clean_records_raw, list) else clean_records_raw.values()
    for rec in records_iter:
        uid = rec.get("entry", rec.get("uniprot_id", ""))
        split = rec.get("split", "train")
        seq = rec.get("sequence", "")
        ec = rec.get("ec", rec.get("ec_number", ""))
        if split in ("new392", "price149"):
            test_uids_diff.append(uid)
            test_sequences[uid] = seq
        elif split == "train":
            if ec in ec_to_idx_diff:
                train_sequences[uid] = seq
                train_labels[uid] = ec_to_idx_diff[ec]

    num_classes = int(raw_probs.shape[1])
    logger.info("Diffusion: %d train seqs, %d test seqs, %d classes, lam=%.2f",
                len(train_sequences), len(test_uids_diff), num_classes, args.lam)

    diffuser = LabelDiffuser(
        train_sequences=train_sequences,
        train_labels=train_labels,
        num_classes=num_classes,
    )
    refined_probs = diffuser.refine(
        test_uids=test_uids_diff,
        test_sequences=test_sequences,
        initial_probs=raw_probs,
        lam=args.lam,
    )

    # 5. Compute refined metrics
    refined_metrics = compute_metrics_from_probs(refined_probs, targets)
    logger.info("Refined metrics: acc=%.4f, macro_f1=%.4f, f1_max=%.4f",
                refined_metrics["accuracy"], refined_metrics["macro_f1"], refined_metrics["f1_max"])

    # 6. Report
    delta_f1 = refined_metrics["macro_f1"] - raw_metrics["macro_f1"]
    delta_acc = refined_metrics["accuracy"] - raw_metrics["accuracy"]

    print("\n" + "=" * 70)
    print("Exp 1: Label Diffusion Results (Standard Split)")
    print("=" * 70)
    print(f"  Source checkpoint: {args.row_dir.name}")
    print(f"  Lambda:            {args.lam}")
    print(f"  Train sequences:   {len(train_sequences)}")
    print(f"  Test sequences:    {len(test_uids_diff)}")
    print()
    print(f"  {'Metric':<15} {'Raw':>10} {'+ Diffusion':>12} {'Delta':>10}")
    print(f"  {'-'*15} {'-'*10} {'-'*12} {'-'*10}")
    for key in ("accuracy", "macro_f1", "f1_max", "top_1", "top_3", "top_5"):
        raw_v = raw_metrics[key]
        ref_v = refined_metrics[key]
        d = ref_v - raw_v
        print(f"  {key:<15} {raw_v:>10.4f} {ref_v:>12.4f} {d:>+10.4f}")
    print("=" * 70)

    # 7. Save
    results = {
        "raw": raw_metrics,
        "diffusion": refined_metrics,
        "delta": {k: round(refined_metrics[k] - raw_metrics[k], 4)
                  for k in ("accuracy", "macro_f1", "f1_max", "top_1", "top_3", "top_5")},
        "params": {
            "lam": args.lam,
            "source_row": args.row_dir.name,
            "num_train_sequences": len(train_sequences),
            "num_test_sequences": len(test_uids_diff),
        },
    }
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", metrics_path)


if __name__ == "__main__":
    main()
