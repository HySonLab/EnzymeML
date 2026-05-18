"""Per-EC-class performance breakdown for the v2 ablation paper (Fig 5).

Loads a trained v2 checkpoint and test split, runs inference, and computes
per-EC-class metrics (precision, recall, F1, support) grouped by L1 enzyme
category. Produces:

1. A heatmap of F1 by EC L1 class × ablation row
2. A CSV of per-class metrics for the supplement
3. A JSON summary of which enzyme classes benefit most from ForgeAS

Usage:
    python scripts/analysis_per_ec_breakdown.py \
        --sweep-dir reports/ablation_sweep_standard \
        --rows baseline_no_forgeas forgeas_full_frozen \
        --split standard

    python scripts/analysis_per_ec_breakdown.py \
        --sweep-dir reports/ablation_sweep_mechsplit \
        --rows baseline_no_forgeas forgeas_full_frozen \
        --split mechsplit
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.model import EnzymeForgeV2Predictor
from enzymeforge_v2.train import V2TrainingConfig

logger = logging.getLogger(__name__)

REPORT_DIR = PROJECT_ROOT / "reports" / "per_ec_breakdown"

# The 7 top-level EC classes.
EC_L1_NAMES = {
    "1": "Oxidoreductases",
    "2": "Transferases",
    "3": "Hydrolases",
    "4": "Lyases",
    "5": "Isomerases",
    "6": "Ligases",
    "7": "Translocases",
}


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_predictions(
    model: EnzymeForgeV2Predictor,
    loader,
    *,
    device: str = "cpu",
    use_cofactor: bool = True,
    use_active_site: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Run inference and return (preds, targets, uniprot_ids)."""
    device = torch.device(device)
    model.to(device)
    model.eval()

    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_ids: list[str] = []

    for batch in loader:
        output = model(
            embeddings=batch["embedding"].to(device),
            structure_feats=batch["structure"].to(device),
            adj_matrix=batch["adj_matrix"].to(device),
            cofactor_feats=batch["cofactor"].to(device) if use_cofactor else None,
            active_site_feats=batch["active_site"].to(device) if use_active_site else None,
            mask=batch["mask"].to(device),
        )
        if isinstance(output, dict):
            logits = output["logits"]
        else:
            logits = output
        preds = logits.argmax(dim=-1).cpu()
        all_preds.append(preds)
        all_targets.append(batch["ec_labels"])
        all_ids.extend(batch["uniprot_ids"])

    return torch.cat(all_preds), torch.cat(all_targets), all_ids


def compute_per_class_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    idx_to_ec: dict[int, str],
) -> list[dict]:
    """Compute precision, recall, F1, support per EC class."""
    results = []
    classes_in_data = torch.cat([preds, targets]).unique().tolist()
    for c in sorted(classes_in_data):
        ec = idx_to_ec.get(c, f"unknown_{c}")
        tp = int(((preds == c) & (targets == c)).sum().item())
        fp = int(((preds == c) & (targets != c)).sum().item())
        fn = int(((preds != c) & (targets == c)).sum().item())
        support = tp + fn
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        parts = ec.split(".")
        results.append({
            "class_idx": c,
            "ec": ec,
            "L1": parts[0] if parts else "?",
            "L2": ".".join(parts[:2]) if len(parts) >= 2 else "?",
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        })
    return results


def aggregate_by_level(
    per_class: list[dict], level_key: str = "L1"
) -> dict[str, dict]:
    """Aggregate per-class metrics by EC level (L1 or L2)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in per_class:
        groups[entry[level_key]].append(entry)

    summary = {}
    for level, entries in sorted(groups.items()):
        f1s = [e["f1"] for e in entries]
        supports = [e["support"] for e in entries]
        total_support = sum(supports)
        macro_f1 = float(np.mean(f1s)) if f1s else 0.0
        weighted_f1 = (
            sum(f * s for f, s in zip(f1s, supports)) / max(total_support, 1)
        )
        summary[level] = {
            "num_classes": len(entries),
            "total_support": total_support,
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "min_f1": round(min(f1s), 4) if f1s else 0.0,
            "max_f1": round(max(f1s), 4) if f1s else 0.0,
        }
    return summary


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_from_sweep_row(
    sweep_dir: Path, row_name: str, *, device: str = "cpu"
) -> tuple[EnzymeForgeV2Predictor, V2TrainingConfig]:
    """Load a trained model from a sweep row directory."""
    row_dir = sweep_dir / row_name
    ckpt_path = row_dir / "checkpoint.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint at {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config_dict = ckpt.get("config", {})

    # Reconstruct config
    known = set(V2TrainingConfig.__dataclass_fields__)
    filtered = {k: v for k, v in config_dict.items() if k in known and v is not None}
    # Convert path strings back to Path objects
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


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_l1_heatmap(
    row_summaries: dict[str, dict[str, dict]],
    output_path: Path,
) -> None:
    """Plot a heatmap of macro F1 by EC L1 class × ablation row."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping heatmap plot")
        return

    rows = sorted(row_summaries.keys())
    l1_classes = sorted(
        {l1 for summary in row_summaries.values() for l1 in summary},
        key=lambda x: int(x) if x.isdigit() else 99,
    )

    data = np.zeros((len(rows), len(l1_classes)))
    for i, row in enumerate(rows):
        for j, l1 in enumerate(l1_classes):
            data[i, j] = row_summaries[row].get(l1, {}).get("macro_f1", 0.0)

    fig, ax = plt.subplots(figsize=(max(8, len(l1_classes) * 1.2), max(4, len(rows) * 0.8)))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)

    # Labels
    l1_labels = [f"EC {c}\n{EC_L1_NAMES.get(c, '')}" for c in l1_classes]
    ax.set_xticks(range(len(l1_classes)))
    ax.set_xticklabels(l1_labels, fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=9)

    # Annotate cells
    for i in range(len(rows)):
        for j in range(len(l1_classes)):
            val = data[i, j]
            color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=color)

    ax.set_title("Macro F1 by EC L1 Class × Ablation Row")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Macro F1")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote heatmap: %s", output_path)


def plot_forgeas_delta(
    baseline_summary: dict[str, dict],
    forgeas_summary: dict[str, dict],
    output_path: Path,
    *,
    baseline_name: str = "baseline",
    forgeas_name: str = "forgeas",
) -> None:
    """Bar chart of F1 delta (ForgeAS - baseline) per L1 class."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping delta plot")
        return

    l1_classes = sorted(
        set(baseline_summary) | set(forgeas_summary),
        key=lambda x: int(x) if x.isdigit() else 99,
    )
    deltas = []
    labels = []
    for l1 in l1_classes:
        b = baseline_summary.get(l1, {}).get("macro_f1", 0.0)
        f = forgeas_summary.get(l1, {}).get("macro_f1", 0.0)
        deltas.append(f - b)
        labels.append(f"EC {l1}\n{EC_L1_NAMES.get(l1, '')}")

    fig, ax = plt.subplots(figsize=(max(8, len(l1_classes) * 1.2), 5))
    colors = ["#2ecc71" if d >= 0 else "#e74c3c" for d in deltas]
    ax.bar(range(len(deltas)), deltas, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("F1 Delta")
    ax.set_title(f"F1 Improvement: {forgeas_name} vs {baseline_name}")
    ax.axhline(0, color="black", linewidth=0.5)
    for i, d in enumerate(deltas):
        ax.text(i, d + 0.005 * (1 if d >= 0 else -1), f"{d:+.3f}",
                ha="center", va="bottom" if d >= 0 else "top", fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote delta plot: %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Per-EC-class performance breakdown for the v2 ablation paper.",
    )
    parser.add_argument("--sweep-dir", type=Path, required=True,
                        help="Sweep output directory (e.g. reports/ablation_sweep_standard).")
    parser.add_argument("--rows", nargs="+", required=True,
                        help="Row names to analyze (e.g. baseline_no_forgeas forgeas_full_frozen).")
    parser.add_argument("--split", choices=["standard", "mechsplit"], required=True,
                        help="Which test split to evaluate on.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory for plots and CSVs. Default: reports/per_ec_breakdown/.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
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

    output_dir = args.output_dir or REPORT_DIR / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load EC mapping
    ec_mapping_pkl = PROJECT_ROOT / "data/enzymeforge/processed/ec_mapping.pkl"
    with open(ec_mapping_pkl, "rb") as fh:
        ec_mapping = pickle.load(fh)
    ec_label_map: dict[str, int] = ec_mapping["ec_to_idx"]
    idx_to_ec: dict[int, str] = {v: k for k, v in ec_label_map.items()}

    # Load test IDs
    if args.split == "standard":
        test_ids_file = PROJECT_ROOT / "data/enzymeforge/processed/standard_test_ids.txt"
    else:
        test_ids_file = PROJECT_ROOT / "data/enzymeforge/processed/mechsplit_test_ids.txt"

    if test_ids_file.exists():
        test_ids = [line.strip() for line in test_ids_file.read_text().splitlines() if line.strip()]
        logger.info("Loaded %d test IDs from %s", len(test_ids), test_ids_file)
    elif args.split == "mechsplit":
        split_pkl = PROJECT_ROOT / "data/enzymeforge/processed/mechsplit.pkl"
        if split_pkl.exists():
            with open(split_pkl, "rb") as fh:
                split_data = pickle.load(fh)
            test_ids = split_data.get("test_entries", [])
            logger.info("Loaded %d test IDs from %s", len(test_ids), split_pkl)
        else:
            logger.error("No test IDs file found for split %s", args.split)
            return 2
    elif args.split == "standard":
        # Standard test = new392 + price149 from clean_records.pkl
        clean_pkl = PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl"
        if clean_pkl.exists():
            with open(clean_pkl, "rb") as fh:
                clean_records = pickle.load(fh)
            test_ids = [
                r["entry"] for r in clean_records
                if r.get("split") in ("new392", "price149")
            ]
            logger.info("Loaded %d test IDs from %s (new392+price149)", len(test_ids), clean_pkl)
        else:
            logger.error("No test IDs file found for split %s", args.split)
            return 2
    else:
        logger.error("No test IDs file found for split %s", args.split)
        return 2

    # Process each row
    all_row_summaries: dict[str, dict[str, dict]] = {}
    all_per_class: dict[str, list[dict]] = {}

    for row_name in args.rows:
        logger.info("=== Processing row: %s ===", row_name)

        model, config = load_model_from_sweep_row(
            args.sweep_dir, row_name, device=args.device,
        )

        # Build test records
        records = build_records_from_pickles(
            test_ids,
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
            ec_label_map=ec_label_map,
        )
        logger.info("Built %d test records for row %s", len(records), row_name)

        cache_dir = config.active_site_cache_dir or (
            PROJECT_ROOT / "data/generated/forgeas_features"
        )
        dataset = EnzymeForgeV2Dataset(
            records,
            active_site_cache_dir=cache_dir,
            active_site_dim=config.active_site_dim,
            missing_policy="zero",
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=enzymeforge_v2_collate,
            num_workers=0,
        )

        preds, targets, uids = collect_predictions(
            model, loader,
            device=args.device,
            use_cofactor=config.use_cofactor,
            use_active_site=config.use_active_site,
        )

        per_class = compute_per_class_metrics(preds, targets, idx_to_ec)
        l1_summary = aggregate_by_level(per_class, "L1")
        l2_summary = aggregate_by_level(per_class, "L2")

        all_per_class[row_name] = per_class
        all_row_summaries[row_name] = l1_summary

        # Write per-class CSV
        csv_path = output_dir / f"{row_name}_per_class.csv"
        with open(csv_path, "w") as f:
            f.write("class_idx,ec,L1,L2,precision,recall,f1,support,tp,fp,fn\n")
            for entry in sorted(per_class, key=lambda e: e["ec"]):
                f.write(
                    f"{entry['class_idx']},{entry['ec']},{entry['L1']},"
                    f"{entry['L2']},{entry['precision']},{entry['recall']},"
                    f"{entry['f1']},{entry['support']},{entry['tp']},"
                    f"{entry['fp']},{entry['fn']}\n"
                )
        logger.info("Wrote per-class CSV: %s", csv_path)

        # Write L1/L2 summary JSON
        summary_path = output_dir / f"{row_name}_summary.json"
        with open(summary_path, "w") as f:
            json.dump({"L1": l1_summary, "L2": l2_summary}, f, indent=2)
        logger.info("Wrote summary: %s", summary_path)

        # Log L1 summary
        logger.info("  L1 breakdown for %s:", row_name)
        for l1 in sorted(l1_summary, key=lambda x: int(x) if x.isdigit() else 99):
            s = l1_summary[l1]
            logger.info(
                "    EC %s (%s): F1=%.3f, %d classes, %d samples",
                l1, EC_L1_NAMES.get(l1, ""), s["macro_f1"], s["num_classes"], s["total_support"],
            )

    # Plot heatmap across all rows
    if len(all_row_summaries) > 0:
        plot_l1_heatmap(all_row_summaries, output_dir / "l1_heatmap.png")

    # Plot delta if we have at least a baseline and ForgeAS row
    if len(args.rows) >= 2:
        plot_forgeas_delta(
            all_row_summaries[args.rows[0]],
            all_row_summaries[args.rows[-1]],
            output_dir / "forgeas_delta.png",
            baseline_name=args.rows[0],
            forgeas_name=args.rows[-1],
        )

    logger.info("Done. Results in %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
