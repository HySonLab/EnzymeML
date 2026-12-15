"""Train CLEAN on MechSplit training set and evaluate on MechSplit test set.

This gives a fair apples-to-apples comparison: same train/test split (0% EC overlap),
only the model architecture differs.

Steps:
1. Build MechSplit train CSV in CLEAN format
2. Compute ESM distance map for training set
3. Train CLEAN triplet model
4. Evaluate with maxsep inference on MechSplit test set
5. Compute our hierarchical metrics

Usage:
    python scripts/train_clean_mechsplit.py --device cuda:1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_ROOT = PROJECT_ROOT.parent / "CLEAN" / "app"

sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")
logger = logging.getLogger(__name__)


def _tag(seed):
    """File-name suffix for a seeded retrain; empty for the original unseeded call."""
    return "" if seed is None else f"_s{seed}"


def _load_saved_tensors_on_cpu():
    """Make torch.load default to the CPU for the rest of this process.

    The tensors pickled by the original run were saved from cuda:1. A batch job
    with one GPU only has cuda:0, so loading them fails ("Attempting to
    deserialize object on CUDA device 1"). Every caller here moves what it loads
    to the working device afterwards, so loading on the CPU changes no value.
    Used for seeded retrains only; the unseeded path is left as it was.
    """
    original = torch.load

    def load(*args, **kwargs):
        if len(args) < 2 and "map_location" not in kwargs:
            kwargs["map_location"] = "cpu"
        return original(*args, **kwargs)

    torch.load = load


def _require_prepared(train_data: str, test_data: str):
    """A seeded retrain reuses the CSVs and the initial distance map of the original run.

    They are deterministic (no model, no RNG), so rebuilding them per seed adds
    nothing and would let parallel jobs write the same files at once.
    """
    need = [
        CLEAN_ROOT / "data" / f"{train_data}.csv",
        CLEAN_ROOT / "data" / f"{test_data}.csv",
        CLEAN_ROOT / "data" / "distance_map" / f"{train_data}.pkl",
        CLEAN_ROOT / "data" / "distance_map" / f"{train_data}_esm.pkl",
    ]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        sys.exit("--seed needs these files from the original run, and they are missing. "
                 "Stop here and report this list; do not rebuild them with a job "
                 "running:\n  " + "\n  ".join(missing))


def build_mechsplit_csv():
    """Create CLEAN-format CSVs for MechSplit train and test sets."""
    with open(PROJECT_ROOT / "data" / "enzymeforge" / "processed" / "clean_records.pkl", "rb") as f:
        records = pickle.load(f)
    rec_by_id = {}
    for rec in records:
        rec_by_id[rec["entry"]] = rec

    for split_name, id_file in [
        ("mechsplit_train", "train_mechsplit.txt"),
        ("enzymeforge_mechsplit", "mechsplit.txt"),
    ]:
        ids = [line.strip() for line in (PROJECT_ROOT / "enzymeforge_v2" / "ablation" / "ids" / id_file).read_text().splitlines() if line.strip()]
        csv_path = CLEAN_ROOT / "data" / f"{split_name}.csv"
        lines = ["Entry\tEC number\tSequence"]
        for uid in ids:
            rec = rec_by_id.get(uid)
            if rec and rec.get("ec") and rec.get("sequence"):
                lines.append(f"{uid}\t{rec['ec']}\t{rec['sequence']}")
        csv_path.write_text("\n".join(lines))
        logger.info("Wrote %d entries to %s", len(lines) - 1, csv_path)


def compute_distance_map(train_data: str, device: str):
    """Compute ESM distance map for CLEAN training."""
    old_cwd = os.getcwd()
    os.chdir(str(CLEAN_ROOT))
    try:
        sys.path.insert(0, str(CLEAN_ROOT / "src"))
        from CLEAN.utils import get_ec_id_dict, esm_embedding, ensure_dirs, seed_everything
        from CLEAN.distance_map import get_dist_map

        ensure_dirs("./data/distance_map/")
        _, ec_id_dict = get_ec_id_dict(f"./data/{train_data}.csv")

        dev = torch.device(device)
        dtype = torch.float32

        logger.info("Loading ESM embeddings for %d EC classes...", len(ec_id_dict))
        esm_emb = esm_embedding(ec_id_dict, dev, dtype)
        logger.info("ESM embedding tensor: %s", esm_emb.shape)

        logger.info("Computing distance map...")
        dist_map = get_dist_map(ec_id_dict, esm_emb, dev, dtype)

        pickle.dump(dist_map, open(f"./data/distance_map/{train_data}.pkl", "wb"))
        pickle.dump(esm_emb, open(f"./data/distance_map/{train_data}_esm.pkl", "wb"))
        logger.info("Distance map saved (%d ECs)", len(dist_map))

    finally:
        os.chdir(old_cwd)


def train_clean(train_data: str, device: str, epochs: int = 2000, lr: float = 5e-4, seed=None):
    """Train CLEAN triplet model."""
    old_cwd = os.getcwd()
    os.chdir(str(CLEAN_ROOT))
    try:
        sys.path.insert(0, str(CLEAN_ROOT / "src"))
        from CLEAN.utils import get_ec_id_dict, ensure_dirs, seed_everything
        from CLEAN.model import LayerNormNet
        from CLEAN.dataloader import Triplet_dataset_with_mine_EC, mine_hard_negative
        from CLEAN.distance_map import get_dist_map
        import torch.nn as nn

        if seed is None:
            seed_everything()          # original behaviour: CLEAN's default seed
        else:
            seed_everything(seed)
        ensure_dirs("./data/model")

        id_ec, ec_id_dict = get_ec_id_dict(f"./data/{train_data}.csv")
        ec_id = {key: list(ec_id_dict[key]) for key in ec_id_dict.keys()}

        dev = torch.device(device)
        dtype = torch.float32

        esm_emb = pickle.load(
            open(f"./data/distance_map/{train_data}_esm.pkl", "rb")
        ).to(device=dev, dtype=dtype)
        dist_map = pickle.load(open(f"./data/distance_map/{train_data}.pkl", "rb"))

        model = LayerNormNet(512, 128, dev, dtype)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
        criterion = nn.TripletMarginLoss(margin=1, reduction="mean")

        model_name = f"{train_data}{_tag(seed)}_triplet"
        best_loss = float("inf")
        adaptive_rate = 100

        logger.info("Training CLEAN on %s (%d ECs, %d epochs)", train_data, len(dist_map), epochs)

        negative = mine_hard_negative(dist_map, 30)
        train_data_obj = Triplet_dataset_with_mine_EC(id_ec, ec_id, negative)
        train_loader = torch.utils.data.DataLoader(
            train_data_obj, batch_size=6000, shuffle=True
        )

        for epoch in range(1, epochs + 1):
            if epoch % adaptive_rate == 0 and epoch != epochs + 1:
                optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
                torch.save(model.state_dict(), f"./data/model/{model_name}_{epoch}.pth")
                if epoch != adaptive_rate:
                    prev = f"./data/model/{model_name}_{epoch - adaptive_rate}.pth"
                    if os.path.exists(prev):
                        os.remove(prev)
                dist_map = get_dist_map(ec_id_dict, esm_emb, dev, dtype, model=model)
                negative = mine_hard_negative(dist_map, 30)
                train_data_obj = Triplet_dataset_with_mine_EC(id_ec, ec_id, negative)
                train_loader = torch.utils.data.DataLoader(
                    train_data_obj, batch_size=6000, shuffle=True
                )

            model.train()
            total_loss = 0.0
            for batch_idx, data in enumerate(train_loader):
                optimizer.zero_grad()
                anchor, positive, negative_samp = data
                anchor_out = model(anchor.to(device=dev, dtype=dtype))
                positive_out = model(positive.to(device=dev, dtype=dtype))
                negative_out = model(negative_samp.to(device=dev, dtype=dtype))
                loss = criterion(anchor_out, positive_out, negative_out)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / max(batch_idx + 1, 1)
            if avg_loss < best_loss and epoch > 0.8 * epochs:
                torch.save(model.state_dict(), f"./data/model/{model_name}.pth")
                best_loss = avg_loss

            if epoch % 100 == 0 or epoch == 1:
                logger.info("Epoch %d/%d loss=%.4f (best=%.4f)", epoch, epochs, avg_loss, best_loss)

        # Final save
        final_path = f"./data/model/{model_name}.pth"
        torch.save(model.state_dict(), final_path)
        logger.info("Training complete. Model saved to %s", final_path)

        # Also compute and save the model embeddings for inference
        model.eval()
        with torch.no_grad():
            model_emb = model(esm_emb)
        torch.save(model_emb, f"./data/model/{train_data}{_tag(seed)}_emb.pt")
        logger.info("Model embeddings saved (%s)", model_emb.shape)

    finally:
        os.chdir(old_cwd)


def evaluate_clean(train_data: str, test_data: str, device: str, seed=None):
    """Run CLEAN inference using infer_maxsep and compute our metrics."""
    old_cwd = os.getcwd()
    os.chdir(str(CLEAN_ROOT))
    try:
        sys.path.insert(0, str(CLEAN_ROOT / "src"))
        from CLEAN.infer import infer_maxsep
        from CLEAN.evaluate import get_pred_labels, get_pred_probs, get_true_labels, get_eval_metrics

        model_name = f"{train_data}{_tag(seed)}_triplet"
        if seed is not None:
            # CLEAN names its output after the test set (results/<test_data>_maxsep.csv).
            # Evaluate a seed-named copy of the test CSV so the published run's
            # predictions are never overwritten.
            import shutil
            alias = f"{test_data}{_tag(seed)}"
            shutil.copyfile(f"./data/{test_data}.csv", f"./data/{alias}.csv")
            test_data = alias

        # Run CLEAN's built-in inference (computes train embeddings on-the-fly)
        logger.info("Running CLEAN inference (model=%s, test=%s)...", model_name, test_data)
        infer_maxsep(
            train_data, test_data,
            report_metrics=True,
            pretrained=False,
            model_name=model_name,
            gmm=None,  # no GMM — uses gradient-based maxsep
        )

        # Read predictions
        out_filename = f"results/{test_data}"
        pred_label = get_pred_labels(out_filename, pred_type="_maxsep")
        pred_probs = get_pred_probs(out_filename, pred_type="_maxsep")
        true_label, all_label = get_true_labels(f"./data/{test_data}")
        pre, rec, f1, roc, acc = get_eval_metrics(
            pred_label, pred_probs, true_label, all_label
        )
        logger.info(
            "CLEAN (trained on %s): P=%.3f R=%.3f F1=%.3f AUC=%.3f",
            train_data, pre, rec, f1, roc,
        )

        # Compute our hierarchical metrics
        from sklearn.metrics import f1_score as skf1
        pred_flat = [p[0] if isinstance(p, list) and p else str(p) for p in pred_label]
        true_flat = [t[0] if isinstance(t, list) and t else str(t) for t in true_label]
        n = len(true_flat)

        results = {
            "clean_precision": float(pre),
            "clean_recall": float(rec),
            "clean_f1": float(f1),
            "clean_auc": float(roc),
            "num_samples": n,
        }
        correct = sum(1 for p, t in zip(pred_flat, true_flat) if p == t)
        results["accuracy"] = correct / n if n else 0
        results["macro_f1"] = float(skf1(true_flat, pred_flat, average="macro", zero_division=0))

        for level in [1, 2, 3, 4]:
            pred_trunc = [".".join(p.split(".")[:level]) for p in pred_flat]
            true_trunc = [".".join(t.split(".")[:level]) for t in true_flat]
            correct_l = sum(1 for p, t in zip(pred_trunc, true_trunc) if p == t)
            results[f"acc_L{level}"] = correct_l / n if n else 0
            if level <= 3:
                results[f"f1_L{level}"] = float(skf1(
                    true_trunc, pred_trunc, average="macro", zero_division=0
                ))

        return results

    finally:
        os.chdir(old_cwd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--skip-csv", action="store_true")
    parser.add_argument("--skip-distmap", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seeded retrain: reuses the CSVs and initial distance map, "
                             "and writes model, predictions and results under seed-specific names.")
    args = parser.parse_args()

    train_data = "mechsplit_train"
    test_data = "enzymeforge_mechsplit"
    output_dir = PROJECT_ROOT / "reports" / "clean_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.seed is not None:
        _require_prepared(train_data, test_data)
        _load_saved_tensors_on_cpu()
        args.skip_csv = args.skip_distmap = True
        output_dir = output_dir / "retrains"
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"clean_mechsplit_seed{args.seed}_results.json"
        if out_path.exists():
            sys.exit(f"{out_path} exists; refusing to overwrite a finished retrain")

    # Step 1: Build CSVs
    if not args.skip_csv:
        logger.info("Step 1: Building MechSplit CSVs...")
        build_mechsplit_csv()

    # Step 2: Compute distance map
    if not args.skip_distmap:
        logger.info("Step 2: Computing distance map...")
        compute_distance_map(train_data, args.device)

    # Step 3: Train CLEAN
    if not args.skip_train:
        logger.info("Step 3: Training CLEAN...")
        train_clean(train_data, args.device, epochs=args.epochs, seed=args.seed)

    # Step 4: Evaluate
    logger.info("Step 4: Evaluating...")
    results = evaluate_clean(train_data, test_data, args.device, seed=args.seed)

    # Save results
    if args.seed is None:
        out_path = output_dir / "clean_mechsplit_trained_results.json"
    else:
        results["seed"] = args.seed
        results["epochs"] = args.epochs
        import shutil
        pred_csv = CLEAN_ROOT / "results" / f"{test_data}{_tag(args.seed)}_maxsep.csv"
        shutil.copyfile(pred_csv, output_dir / f"clean_mechsplit_seed{args.seed}_maxsep.csv")
    out_path.write_text(json.dumps(results, indent=2))
    logger.info("Results saved to %s", out_path)

    # Print comparison
    print("\n=== CLEAN trained on MechSplit (0% EC overlap) ===")
    for k, v in sorted(results.items()):
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
