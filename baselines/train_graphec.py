#!/usr/bin/env python3
"""Retrain GraphEC on custom splits (MechSplit / standard).

Trains 5-fold GraphEC models + active-site predictor, then evaluates
on the test set. Produces the same metrics as run_graphec_eval.py.

Usage:
    # MechSplit retraining (recommended use case)
    python baselines/train_graphec.py --split mechsplit --gpu 1

    # Standard split retraining
    python baselines/train_graphec.py --split standard --gpu 0

    # Skip active site training (use zero active sites)
    python baselines/train_graphec.py --split mechsplit --gpu 1 --skip-active-sites
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from torch_geometric.loader import DataLoader as PyGDataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHEC_ROOT = PROJECT_ROOT / "baselines" / "GraphEC"

sys.path.insert(0, str(GRAPHEC_ROOT / "EC_number"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def seed_everything(seed: int = 2023):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def build_split_data(split: str) -> tuple[dict, dict, dict]:
    """Build train and test data dicts in GraphEC format.

    Returns:
        (train_data, test_data, ec_idx)
        where each data dict is {uid: [sequence, [ec_label_idx]]}
    """
    with open(PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb") as f:
        records = pickle.load(f)
    with open(GRAPHEC_ROOT / "EC_number/data/EC_idx.pkl", "rb") as f:
        ec_idx = pickle.load(f)

    records_dict = {r["entry"]: r for r in records}

    if split == "standard":
        train_entries = [r["entry"] for r in records
                         if r["split"] not in ("new392", "price149")]
        test_entries = [r["entry"] for r in records
                        if r["split"] in ("new392", "price149")]
    elif split == "mechsplit":
        with open(PROJECT_ROOT / "data/enzymeforge/processed/mechsplit.pkl", "rb") as f:
            ms = pickle.load(f)
        train_entries = ms["train_entries"]
        test_entries = ms["test_entries"]
    else:
        raise ValueError(f"Unknown split: {split}")

    def _build(entries):
        data = {}
        skipped = 0
        for uid in entries:
            r = records_dict.get(uid)
            if r is None:
                skipped += 1
                continue
            ec = r["ec"].split(";")[0].strip()
            if ec not in ec_idx:
                skipped += 1
                continue
            # Only include proteins with features
            struct_dir = GRAPHEC_ROOT / "Data" / "Structures"
            prottrans_dir = GRAPHEC_ROOT / "Data" / "ProtTrans"
            dssp_dir = GRAPHEC_ROOT / "Data" / "DSSP"
            if not all([
                (struct_dir / f"{uid}.tensor").exists(),
                (prottrans_dir / f"{uid}.tensor").exists(),
                (dssp_dir / f"{uid}.tensor").exists(),
            ]):
                skipped += 1
                continue
            data[uid] = [r["sequence"], [ec_idx[ec]]]
        return data, skipped

    train_data, train_skipped = _build(train_entries)
    test_data, test_skipped = _build(test_entries)

    logger.info("Train: %d proteins (%d skipped)", len(train_data), train_skipped)
    logger.info("Test: %d proteins (%d skipped)", len(test_data), test_skipped)

    return train_data, test_data, ec_idx


# ---------------------------------------------------------------------------
# Active site prediction
# ---------------------------------------------------------------------------

def predict_active_sites(
    data: dict, device: str, batch_size: int = 1
) -> dict[str, list[torch.Tensor]]:
    """Run pretrained GraphEC-AS models on data to get active site predictions.

    Uses importlib.util to load Active_sites modules from specific file paths,
    avoiding conflicts with EC_number modules of the same name.
    """
    import importlib.util

    def _load_module_from_file(name: str, filepath: Path):
        spec = importlib.util.spec_from_file_location(name, str(filepath))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    # AS model.py does `from data import *`, so we need the AS data module
    # registered as 'data' in sys.modules during import
    saved_data_mod = sys.modules.pop("data", None)
    as_data_mod = _load_module_from_file(
        "data", GRAPHEC_ROOT / "Active_sites" / "data.py"
    )
    sys.modules["data"] = as_data_mod
    as_model_mod = _load_module_from_file(
        "graphec_as_model", GRAPHEC_ROOT / "Active_sites" / "model.py"
    )
    # Restore previous 'data' module if any
    if saved_data_mod is not None:
        sys.modules["data"] = saved_data_mod
    else:
        sys.modules.pop("data", None)

    ProteinGraphDatasetAS = as_data_mod.ProteinGraphDataset
    GraphEC_AS = as_model_mod.GraphEC_AS

    # Load 5-fold AS models
    as_models = []
    for fold in range(5):
        ckpt = GRAPHEC_ROOT / "Active_sites" / "model" / f"fold{fold}.ckpt"
        if not ckpt.exists():
            logger.warning("Active site model fold%d not found, using zeros", fold)
            return {uid: [torch.zeros(len(data[uid][0]), 1)] for uid in data}

        model = GraphEC_AS(
            node_input_dim=1024 + 9 + 184,
            edge_input_dim=450,
            hidden_dim=128,
            num_layers=4,
            dropout=0.2,
            augment_eps=0,
            task="ActiveSite",
        ).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.eval()
        as_models.append(model)

    logger.info("Loaded %d active site models", len(as_models))

    # Build dataset - need to be in GraphEC dir for hardcoded paths
    original_cwd = os.getcwd()
    os.chdir(str(GRAPHEC_ROOT))

    # AS dataset needs {uid: sequence} format
    as_data_dict = {uid: data[uid][0] for uid in data}
    dummy_args = argparse.Namespace()
    dataset = ProteinGraphDatasetAS(as_data_dict, range(len(as_data_dict)), dummy_args)
    loader = PyGDataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    import torch_geometric
    pred_dict = {}
    for batch in tqdm(loader, desc="Active sites", leave=False):
        batch = batch.to(device)
        with torch.no_grad():
            outputs = [
                m(batch.X, batch.node_feat, batch.edge_index, batch.seq, batch.batch).sigmoid()
                for m in as_models
            ]
            outputs = torch.stack(outputs, 0).mean(0)

        outputs_split = torch_geometric.utils.unbatch(outputs, batch.batch)
        for i, uid in enumerate(batch.name):
            pred_dict[uid] = [outputs_split[i].detach().cpu()]

    os.chdir(original_cwd)
    logger.info("Generated active site predictions for %d proteins", len(pred_dict))
    return pred_dict


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_fold(
    fold: int,
    train_data: dict,
    train_indices: list[int],
    val_indices: list[int],
    active_sites: dict,
    device: str,
    output_dir: Path,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-4,
    patience: int = 15,
) -> dict:
    """Train one fold of GraphEC, return best val metrics."""
    from model import GraphEC
    from data import ProteinGraphDataset
    from utils import padding_ver1

    original_cwd = os.getcwd()
    os.chdir(str(GRAPHEC_ROOT))

    train_dataset = ProteinGraphDataset(
        train_data, train_indices, argparse.Namespace(), active_sites
    )
    val_dataset = ProteinGraphDataset(
        train_data, val_indices, argparse.Namespace(), active_sites
    )
    train_loader = PyGDataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, drop_last=False,
    )
    val_loader = PyGDataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, drop_last=False,
    )

    model = GraphEC(
        node_input_dim=1024 + 9 + 184,
        edge_input_dim=450,
        hidden_dim=256,
        num_layers=3,
        dropout=0.1,
        augment_eps=0.05,
        device=device,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    ckpt_path = output_dir / f"fold{fold}.ckpt"

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        train_batches = 0
        for batch in train_loader:
            batch_data, mask_data, batch_activate_site = padding_ver1(
                batch.node_feat, batch.batch, batch.node_feat.shape[1],
                batch.activate_site,
            )
            batch.to(device)
            batch_activate_site = batch_activate_site.to(device)

            logits = model(
                batch.X, batch.node_feat, batch.edge_index, batch.seq,
                batch.batch, batch_data, mask_data, batch_activate_site,
            )

            # Build multi-label target
            names = batch.name
            target = torch.zeros(len(names), 5106, device=device)
            train_keys = list(train_data.keys())
            for i, name in enumerate(names):
                for lbl in train_data[name][1]:
                    target[i, lbl] = 1.0

            loss = criterion(logits, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss / max(train_batches, 1)

        # Validate
        model.eval()
        val_loss = 0.0
        val_batches = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                batch_data, mask_data, batch_activate_site = padding_ver1(
                    batch.node_feat, batch.batch, batch.node_feat.shape[1],
                    batch.activate_site,
                )
                batch.to(device)
                batch_activate_site = batch_activate_site.to(device)

                logits = model(
                    batch.X, batch.node_feat, batch.edge_index, batch.seq,
                    batch.batch, batch_data, mask_data, batch_activate_site,
                )

                target = torch.zeros(len(batch.name), 5106, device=device)
                for i, name in enumerate(batch.name):
                    for lbl in train_data[name][1]:
                        target[i, lbl] = 1.0

                loss = criterion(logits, target)
                val_loss += loss.item()
                val_batches += 1

                all_preds.append(logits.sigmoid().cpu().numpy())
                all_labels.extend(
                    [train_data[name][1][0] for name in batch.name]
                )

        avg_val_loss = val_loss / max(val_batches, 1)

        # Compute val accuracy
        preds_cat = np.concatenate(all_preds)
        pred_classes = preds_cat.argmax(axis=1)
        labels_arr = np.array(all_labels)
        val_acc = float((pred_classes == labels_arr).mean())

        if epoch % 5 == 0 or epoch == epochs - 1:
            logger.info(
                "Fold %d Epoch %d/%d: train_loss=%.4f val_loss=%.4f val_acc=%.4f lr=%.2e",
                fold, epoch + 1, epochs, avg_train_loss, avg_val_loss, val_acc,
                scheduler.get_last_lr()[0],
            )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1

        if no_improve >= patience:
            logger.info("Fold %d: early stopping at epoch %d (best=%d)",
                        fold, epoch + 1, best_epoch)
            break

    os.chdir(original_cwd)

    logger.info("Fold %d: best epoch %d, val_loss=%.4f, saved to %s",
                fold, best_epoch, best_val_loss, ckpt_path)
    return {"fold": fold, "best_epoch": best_epoch, "best_val_loss": best_val_loss}


def evaluate_test(
    test_data: dict,
    active_sites: dict,
    ec_idx: dict,
    model_dir: Path,
    device: str,
    num_folds: int = 5,
    batch_size: int = 32,
) -> dict:
    """Evaluate trained fold models on test data. Returns metrics dict."""
    from model import GraphEC
    from data import ProteinGraphDataset
    from utils import padding_ver1

    original_cwd = os.getcwd()
    os.chdir(str(GRAPHEC_ROOT))

    # Load models
    models = []
    for fold in range(num_folds):
        ckpt_path = model_dir / f"fold{fold}.ckpt"
        model = GraphEC(
            node_input_dim=1024 + 9 + 184,
            edge_input_dim=450,
            hidden_dim=256,
            num_layers=3,
            dropout=0.1,
            augment_eps=0,
            device=device,
        ).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    logger.info("Loaded %d fold models from %s", len(models), model_dir)

    # Build dataset
    dataset = ProteinGraphDataset(
        test_data, range(len(test_data)), argparse.Namespace(), active_sites
    )
    loader = PyGDataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    # Inference
    all_preds = []
    all_names = []
    for batch in tqdm(loader, desc="Test inference"):
        with torch.no_grad():
            batch_data, mask_data, batch_activate_site = padding_ver1(
                batch.node_feat, batch.batch, batch.node_feat.shape[1],
                batch.activate_site,
            )
            batch.to(device)
            batch_activate_site = batch_activate_site.to(device)

            preds = [
                m(batch.X, batch.node_feat, batch.edge_index, batch.seq,
                  batch.batch, batch_data, mask_data, batch_activate_site)
                for m in models
            ]
            preds = torch.stack(preds, 0).mean(0)
            all_preds.append(preds.sigmoid().detach().cpu().numpy())
            all_names.extend(batch.name)

    os.chdir(original_cwd)

    all_preds = np.concatenate(all_preds)
    labels = np.array([test_data[name][1][0] for name in all_names])

    metrics = _compute_metrics(all_preds, labels, ec_idx)
    return metrics


def _compute_metrics(
    preds: np.ndarray, labels: np.ndarray, ec_idx: dict
) -> dict:
    """Compute comprehensive metrics (same as run_graphec_eval.py)."""
    idx_to_ec = {v: k for k, v in ec_idx.items()}
    n = len(labels)
    num_classes = preds.shape[1]

    pred_classes = preds.argmax(axis=1)
    accuracy = float((pred_classes == labels).mean())

    # Macro F1
    unique_labels = np.unique(labels)
    f1s = []
    for c in unique_labels:
        tp = ((pred_classes == c) & (labels == c)).sum()
        fp = ((pred_classes == c) & (labels != c)).sum()
        fn = ((pred_classes != c) & (labels == c)).sum()
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        f1s.append(float(f1))
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    # AUROC
    try:
        labels_onehot = np.zeros((n, num_classes))
        labels_onehot[np.arange(n), labels] = 1
        present_mask = labels_onehot.sum(axis=0) > 0
        auroc = float(roc_auc_score(
            labels_onehot[:, present_mask],
            preds[:, present_mask],
            average="macro",
        ))
    except ValueError:
        auroc = 0.0

    # Top-k
    top_k = {}
    for k in (1, 3, 5):
        topk_preds = np.argsort(preds, axis=1)[:, -k:]
        correct = np.array([labels[i] in topk_preds[i] for i in range(n)])
        top_k[f"top_{k}"] = float(correct.mean())

    # F1-max (threshold-optimized)
    f1_max = 0.0
    for threshold in np.arange(0.1, 0.9, 0.05):
        pred_binary = (preds > threshold).astype(int)
        # Per-class F1
        thresh_f1s = []
        for c in unique_labels:
            pred_c = pred_binary[:, c]
            true_c = (labels == c).astype(int)
            tp = (pred_c * true_c).sum()
            fp = (pred_c * (1 - true_c)).sum()
            fn = ((1 - pred_c) * true_c).sum()
            if tp + fp + fn == 0:
                continue
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f1 = 2 * p * r / max(p + r, 1e-8)
            thresh_f1s.append(float(f1))
        if thresh_f1s:
            f1_max = max(f1_max, float(np.mean(thresh_f1s)))

    # Hierarchical metrics
    hier = {}
    for i in range(n):
        pred_ec = idx_to_ec.get(pred_classes[i], "0.0.0.0")
        true_ec = idx_to_ec.get(labels[i], "0.0.0.0")
        pred_parts = pred_ec.split(".")
        true_parts = true_ec.split(".")
        for lvl in range(4):
            key = f"acc_L{lvl+1}"
            if key not in hier:
                hier[key] = []
            hier[key].append(
                ".".join(pred_parts[:lvl+1]) == ".".join(true_parts[:lvl+1])
            )

    # Hierarchical F1 (L1, L2)
    hier_f1 = {}
    for lvl in (1, 2, 3):
        pred_hier = []
        true_hier = []
        for i in range(n):
            pred_ec = idx_to_ec.get(pred_classes[i], "0.0.0.0")
            true_ec = idx_to_ec.get(labels[i], "0.0.0.0")
            pred_hier.append(".".join(pred_ec.split(".")[:lvl]))
            true_hier.append(".".join(true_ec.split(".")[:lvl]))

        unique_true = set(true_hier)
        lvl_f1s = []
        for cls in unique_true:
            tp = sum(1 for p, t in zip(pred_hier, true_hier) if p == cls and t == cls)
            fp = sum(1 for p, t in zip(pred_hier, true_hier) if p == cls and t != cls)
            fn = sum(1 for p, t in zip(pred_hier, true_hier) if p != cls and t == cls)
            if tp + fp + fn == 0:
                continue
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f1 = 2 * p * r / max(p + r, 1e-8)
            lvl_f1s.append(float(f1))
        hier_f1[f"f1_L{lvl}"] = float(np.mean(lvl_f1s)) if lvl_f1s else 0.0

    hier_metrics = {k: float(np.mean(v)) for k, v in hier.items()}

    return {
        "num_samples": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "f1_max": f1_max,
        "auroc": auroc,
        **top_k,
        **hier_f1,
        **hier_metrics,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Retrain GraphEC on custom splits"
    )
    parser.add_argument("--split", required=True, choices=["standard", "mechsplit"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--skip-active-sites", action="store_true",
                        help="Use zero active sites instead of pretrained AS predictions")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training, only evaluate existing checkpoints")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    # Output directory
    output_dir = PROJECT_ROOT / "reports" / f"graphec_{args.split}"
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Build data
    train_data, test_data, ec_idx = build_split_data(args.split)

    # Generate active site predictions
    if args.skip_active_sites:
        logger.info("Using zero active sites")
        all_data = {**train_data, **test_data}
        active_sites = {
            uid: [torch.zeros(len(v[0]), 1)] for uid, v in all_data.items()
        }
    else:
        logger.info("Generating active site predictions...")
        all_data = {**train_data, **test_data}
        active_sites = predict_active_sites(all_data, device)
        # Fill missing with zeros
        for uid, v in all_data.items():
            if uid not in active_sites:
                active_sites[uid] = [torch.zeros(len(v[0]), 1)]

    # Save active sites for reproducibility
    as_cache = output_dir / "active_sites.pkl"
    if not as_cache.exists():
        with open(as_cache, "wb") as f:
            pickle.dump(active_sites, f)
        logger.info("Saved active site predictions to %s", as_cache)

    if not args.eval_only:
        # K-fold training
        train_keys = list(train_data.keys())
        kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

        fold_results = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(train_keys)):
            logger.info("=== Fold %d/%d ===", fold + 1, args.folds)
            result = train_one_fold(
                fold=fold,
                train_data=train_data,
                train_indices=train_idx.tolist(),
                val_indices=val_idx.tolist(),
                active_sites=active_sites,
                device=device,
                output_dir=model_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                patience=args.patience,
            )
            fold_results.append(result)

        # Save fold results
        with open(output_dir / "fold_results.json", "w") as f:
            json.dump(fold_results, f, indent=2)

    # Evaluate on test set
    logger.info("=== Evaluating on test set ===")
    metrics = evaluate_test(
        test_data=test_data,
        active_sites=active_sites,
        ec_idx=ec_idx,
        model_dir=model_dir,
        device=device,
        num_folds=args.folds,
        batch_size=args.batch_size,
    )

    # Save metrics
    metrics_path = output_dir / f"graphec_{args.split}_retrained.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Print results
    print(f"\nGraphEC retrained on {args.split}:")
    print("-" * 50)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
    print(f"\nResults saved to {metrics_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
