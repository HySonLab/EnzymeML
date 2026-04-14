"""
Fixed data preparation and evaluation for EnzymeForge autoresearch.
DO NOT MODIFY this file. It contains the fixed evaluation harness and data loading.

Loads real processed data from data/enzymeforge/processed/:
  - clean_records.pkl      : list of {entry, ec, sequence, ...}
  - ec_mapping.pkl         : {ec_to_idx, idx_to_ec, num_classes}
  - ec_labels.pkl          : {protein_id: multi-hot tensor [num_classes]}
  - all_structures.pkl     : {protein_id: (tensor[L,5,3], pdb_seq)}
  - all_cofactors.pkl      : {protein_id: tensor[L,21]}
  - embeddings_pt/         : lazy-loaded per-protein .pt files [L, 1152]
  - enzymeforge_metadata.pkl : split definitions (standard, mechsplit)

Usage:
    python prepare.py                          # verify data exists (standard split)
    ENZYMEFORGE_SPLIT=mechsplit python prepare.py   # verify mechsplit
    python prepare.py --time-budget 900        # set 15-min experiments
"""

import os
import sys
import pickle
import argparse
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = int(os.environ.get("ENZYMEFORGE_TIME_BUDGET", 900))  # 15 min default
SEED = 42
COFACTOR_DIM = 21
CA_ATOM_INDEX = 1  # Backbone: N=0, CA=1, C=2, O=3, R-group=4
INPUT_DIM = 1152   # ESM-C embedding dimension (fixed by processed data)

# Split: "standard" or "mechsplit"
SPLIT = os.environ.get("ENZYMEFORGE_SPLIT", "standard")


def get_device():
    """Auto-detect best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Paths — resolve relative to EnzymeML project root
# ---------------------------------------------------------------------------

ENZYMEML_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = ENZYMEML_ROOT / "data" / "enzymeforge" / "processed"


# ---------------------------------------------------------------------------
# Lazy embedding loader
# ---------------------------------------------------------------------------

class LazyEmbeddingDict:
    """Dict-like object that loads embeddings from individual .pt files on demand."""

    def __init__(self, embed_dir):
        self.embed_dir = Path(embed_dir)
        self._available = {
            f.stem for f in self.embed_dir.glob("*.pt")
        }

    def __contains__(self, key):
        return key in self._available

    def __getitem__(self, key):
        path = self.embed_dir / f"{key}.pt"
        if not path.exists():
            raise KeyError(f"Embedding not found: {key}")
        return torch.load(path, map_location="cpu", weights_only=True)

    def keys(self):
        return self._available

    def __len__(self):
        return len(self._available)


# ---------------------------------------------------------------------------
# Feature utilities (fixed)
# ---------------------------------------------------------------------------

def get_adjacency_matrix(structure, threshold=8.0):
    """Build binary adjacency from CA-CA distances. [B, L, 5, 3] -> [B, L, L]."""
    ca_coords = structure[:, :, CA_ATOM_INDEX, :]
    nan_mask = torch.isnan(ca_coords).any(dim=-1)
    safe_coords = torch.where(
        nan_mask.unsqueeze(-1),
        torch.full_like(ca_coords, 1e6),
        ca_coords,
    )
    distances = torch.cdist(safe_coords, safe_coords)
    adjacency = (distances < threshold).float()
    row_valid = (~nan_mask).float()
    valid_mask = row_valid.unsqueeze(-1) * row_valid.unsqueeze(-2)
    return adjacency * valid_mask


def align_embedding_to_structure(embedding, seq, pdb_seq):
    """Align embedding tensor to match PDB structure length."""
    target_len = len(pdb_seq)
    source_len = embedding.shape[0]

    if source_len == target_len:
        return embedding.clone()

    offset = seq.find(pdb_seq)
    if offset >= 0 and offset + target_len <= source_len:
        return embedding[offset:offset + target_len].clone()

    reverse_offset = pdb_seq.find(seq)
    if reverse_offset >= 0:
        pad_before = max(reverse_offset, 0)
        pad_after = max(target_len - source_len - pad_before, 0)
        if embedding.dim() == 1:
            return F.pad(embedding, (pad_before, pad_after))
        return F.pad(embedding, (0, 0, pad_before, pad_after))

    if source_len > target_len:
        return embedding[:target_len].clone()

    if embedding.dim() == 1:
        return F.pad(embedding, (0, target_len - source_len))
    return F.pad(embedding, (0, 0, 0, target_len - source_len))


# ---------------------------------------------------------------------------
# Dataset and DataLoader (fixed)
# ---------------------------------------------------------------------------

def _resize_features(features, target_len):
    current_len = features.shape[0]
    if current_len == target_len:
        return features.clone()
    if current_len > target_len:
        return features[:target_len].clone()
    padding = torch.zeros(
        target_len - current_len, features.shape[1], dtype=features.dtype,
    )
    return torch.cat([features, padding], dim=0)


class EnzymeForgeDataset(Dataset):
    """Dataset for EC prediction with cofactor features.

    Each sample: (aligned_embedding, ec_class_index, mask, structure, cofactor)
    """

    def __init__(self, protein_ids, records_by_id, ec_labels, embed_dict,
                 struct_dict, cofactor_dict):
        self.protein_ids = protein_ids
        self.records_by_id = records_by_id
        self.ec_labels = ec_labels
        self.embed_dict = embed_dict
        self.struct_dict = struct_dict
        self.cofactor_dict = cofactor_dict
        logger.info("Dataset: %d samples", len(self.protein_ids))

    def __len__(self):
        return len(self.protein_ids)

    def __getitem__(self, idx):
        protein_id = self.protein_ids[idx]
        record = self.records_by_id[protein_id]
        seq = record["sequence"]

        # EC label: multi-hot -> single class index
        ec_label_multihot = self.ec_labels[protein_id]
        ec_class = ec_label_multihot.argmax().long()

        # Embedding (lazy-loaded)
        embedding = self.embed_dict[protein_id]
        if not isinstance(embedding, torch.Tensor):
            embedding = torch.tensor(embedding, dtype=torch.float32)
        else:
            embedding = embedding.float()

        # Structure
        structure, pdb_seq = self.struct_dict[protein_id]
        if not isinstance(structure, torch.Tensor):
            structure = torch.tensor(structure, dtype=torch.float32)
        else:
            structure = structure.float()

        # Align embedding to structure length
        aligned_embedding = align_embedding_to_structure(embedding, seq, pdb_seq)
        seq_len = structure.shape[0]
        mask = torch.ones(seq_len, dtype=torch.float32)

        # Cofactor features
        cofactor_features = self.cofactor_dict.get(protein_id)
        if cofactor_features is None:
            cofactor_features = torch.zeros(seq_len, COFACTOR_DIM, dtype=torch.float32)
        else:
            if not isinstance(cofactor_features, torch.Tensor):
                cofactor_features = torch.tensor(cofactor_features, dtype=torch.float32)
            else:
                cofactor_features = cofactor_features.float()
            if cofactor_features.shape[0] != seq_len:
                cofactor_features = _resize_features(cofactor_features, seq_len)

        return aligned_embedding, ec_class, mask, structure, cofactor_features


def collate_fn(batch):
    """Pad variable-length tensors for batching."""
    embeddings, ec_labels, masks, structures, cofactors = zip(*batch)
    return (
        pad_sequence(embeddings, batch_first=True),
        torch.stack(ec_labels, dim=0),
        pad_sequence(masks, batch_first=True),
        pad_sequence(structures, batch_first=True),
        pad_sequence(cofactors, batch_first=True),
    )


def _load_pickle(path):
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    logger.info("Loading %s", filepath)
    with open(filepath, "rb") as f:
        return pickle.load(f)


def create_dataloaders(batch_size=4):
    """Build train, val, test DataLoaders from processed data.

    Split controlled by ENZYMEFORGE_SPLIT env var ("standard" or "mechsplit").
    Standard split: train from CLEAN train set (80/20 train/val), test from NEW-392+Price-149.
    MechSplit: mechanism-clustered train/test from mechsplit.pkl (80/20 train/val).

    Returns dict with keys 'train', 'val', 'test', plus 'num_ec_classes' and 'input_dim'.
    """
    # Load shared data
    records_list = _load_pickle(PROCESSED_DIR / "clean_records.pkl")
    ec_mapping = _load_pickle(PROCESSED_DIR / "ec_mapping.pkl")
    ec_labels = _load_pickle(PROCESSED_DIR / "ec_labels.pkl")
    struct_dict = _load_pickle(PROCESSED_DIR / "all_structures.pkl")
    cofactor_dict = _load_pickle(PROCESSED_DIR / "all_cofactors.pkl")
    metadata = _load_pickle(PROCESSED_DIR / "enzymeforge_metadata.pkl")

    # Lazy-load embeddings
    embed_dir = PROCESSED_DIR / "embeddings_pt"
    if not embed_dir.exists():
        raise FileNotFoundError(f"Embeddings directory not found: {embed_dir}")
    embed_dict = LazyEmbeddingDict(embed_dir)

    num_ec_classes = ec_mapping["num_classes"]
    input_dim = INPUT_DIM

    # Build records lookup
    records_by_id = {r["entry"]: r for r in records_list}

    # Determine available entries (intersection of all data sources)
    available = (
        set(records_by_id.keys())
        & set(ec_labels.keys())
        & set(embed_dict.keys())
        & set(struct_dict.keys())
    )
    logger.info("Available entries (all features): %d", len(available))

    # Get split assignments from metadata
    split = SPLIT.lower()
    if split == "mechsplit":
        split_info = metadata["mechsplit"]
        train_val_ids = sorted(set(split_info["train_entries"]) & available)
        test_ids = sorted(set(split_info["test_entries"]) & available)
    else:
        # Standard split
        split_info = metadata["standard_split"]
        train_val_ids = sorted(set(split_info["train_entries"]) & available)
        test_new392 = set(split_info["test_new392_entries"]) & available
        test_price149 = set(split_info["test_price149_entries"]) & available
        test_ids = sorted(test_new392 | test_price149)

    # Split train_val into train/val (80/20, deterministic)
    generator = torch.Generator().manual_seed(SEED)
    n = len(train_val_ids)
    perm = torch.randperm(n, generator=generator).tolist()
    train_size = int(0.8 * n)
    train_ids = [train_val_ids[i] for i in perm[:train_size]]
    val_ids = [train_val_ids[i] for i in perm[train_size:]]

    logger.info("Split=%s: train=%d, val=%d, test=%d",
                split, len(train_ids), len(val_ids), len(test_ids))

    # Build datasets
    train_dataset = EnzymeForgeDataset(
        train_ids, records_by_id, ec_labels, embed_dict, struct_dict, cofactor_dict,
    )
    val_dataset = EnzymeForgeDataset(
        val_ids, records_by_id, ec_labels, embed_dict, struct_dict, cofactor_dict,
    )
    test_dataset = EnzymeForgeDataset(
        test_ids, records_by_id, ec_labels, embed_dict, struct_dict, cofactor_dict,
    )

    loaders = {
        "train": DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=0,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=0,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=0,
            pin_memory=torch.cuda.is_available(),
        ),
        "num_ec_classes": num_ec_classes,
        "input_dim": input_dim,
    }

    logger.info(
        "DataLoaders: train=%d, val=%d, test=%d (batch=%d, classes=%d, input_dim=%d)",
        len(train_dataset), len(val_dataset), len(test_dataset),
        batch_size, num_ec_classes, input_dim,
    )
    return loaders


# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_macro_f1(model, loader, device, num_ec_classes):
    """Compute macro-F1 on a DataLoader. This is the ground truth metric.

    Returns dict with macro_f1, f1_max, accuracy, top_k, val_loss.
    """
    model.eval()
    all_logits = []
    all_targets = []
    total_loss = 0.0

    for embeddings, ec_labels, mask, structure, cofactor in loader:
        embeddings = embeddings.to(device)
        ec_labels = ec_labels.to(device)
        mask = mask.to(device).float()
        structure = structure.to(device).float()
        cofactor = cofactor.to(device).float()

        structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
        adj = get_adjacency_matrix(structure)

        logits = model(embeddings, structure, adj, cofactor, mask.bool())
        loss = F.cross_entropy(logits, ec_labels)
        total_loss += loss.item()

        all_logits.append(logits.cpu())
        all_targets.append(ec_labels.cpu())

    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    preds = all_logits.argmax(dim=-1)
    accuracy = (preds == all_targets).float().mean().item()

    # Macro-F1 over classes present in targets or preds (sklearn-style)
    present_classes = torch.unique(torch.cat([preds, all_targets])).tolist()
    f1_scores = []
    for c in present_classes:
        tp = ((preds == c) & (all_targets == c)).float().sum()
        fp = ((preds == c) & (all_targets != c)).float().sum()
        fn = ((preds != c) & (all_targets == c)).float().sum()
        precision = tp / (tp + fp).clamp(min=1e-8)
        recall = tp / (tp + fn).clamp(min=1e-8)
        f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
        f1_scores.append(f1.item())

    macro_f1 = sum(f1_scores) / max(len(f1_scores), 1)

    # Threshold-sweep F1-max (CLEAN-style)
    probs = torch.softmax(all_logits, dim=-1)
    max_probs, max_classes = probs.max(dim=-1)
    thresholds = torch.linspace(0.0, 1.0, 51)
    best_f1 = 0.0
    target_present = all_targets.unique()
    for t in thresholds:
        t_preds = torch.where(max_probs >= t, max_classes,
                              torch.full_like(max_classes, -1))
        f1_sum = 0.0
        count = 0
        for c in target_present:
            c = c.item()
            tp = ((t_preds == c) & (all_targets == c)).float().sum()
            fp = ((t_preds == c) & (all_targets != c)).float().sum()
            fn = ((t_preds != c) & (all_targets == c)).float().sum()
            prec = tp / (tp + fp).clamp(min=1e-8)
            rec = tp / (tp + fn).clamp(min=1e-8)
            f1_c = 2 * prec * rec / (prec + rec).clamp(min=1e-8)
            f1_sum += f1_c.item()
            count += 1
        best_f1 = max(best_f1, f1_sum / max(count, 1))

    top_k = {}
    for k in [1, 3, 5]:
        if k <= num_ec_classes:
            top_k_preds = all_logits.topk(k, dim=-1).indices
            hits = (top_k_preds == all_targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
            top_k[f"top_{k}"] = round(hits, 4)

    avg_loss = total_loss / max(len(loader), 1)

    return {
        "macro_f1": round(macro_f1, 6),
        "f1_max": round(best_f1, 6),
        "accuracy": round(accuracy, 6),
        "val_loss": round(avg_loss, 6),
        **top_k,
    }


# ---------------------------------------------------------------------------
# Main — verify data exists
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify EnzymeForge data for autoresearch")
    parser.add_argument("--time-budget", type=int, default=900,
                        help="Time budget per experiment in seconds (default: 900 = 15 min)")
    parser.add_argument("--split", type=str, default=SPLIT,
                        choices=["standard", "mechsplit"],
                        help="Which data split to use")
    args = parser.parse_args()

    # Override split from CLI
    SPLIT = args.split

    print(f"EnzymeML root: {ENZYMEML_ROOT}")
    print(f"Processed dir: {PROCESSED_DIR}")
    print(f"Split: {SPLIT}")
    print(f"Time budget: {args.time_budget}s ({args.time_budget / 60:.0f} min)")
    print()

    try:
        loaders = create_dataloaders(batch_size=4)
        print(f"\nData verified successfully!")
        print(f"  Train samples: {len(loaders['train'].dataset)}")
        print(f"  Val samples:   {len(loaders['val'].dataset)}")
        print(f"  Test samples:  {len(loaders['test'].dataset)}")
        print(f"  EC classes:    {loaders['num_ec_classes']}")
        print(f"  Input dim:     {loaders['input_dim']}")

        # Verify a batch loads correctly
        batch = next(iter(loaders["train"]))
        emb, ec, mask, struct, cof = batch
        print(f"\nSample batch shapes:")
        print(f"  embeddings:  {emb.shape}")
        print(f"  ec_labels:   {ec.shape}")
        print(f"  mask:        {mask.shape}")
        print(f"  structure:   {struct.shape}")
        print(f"  cofactor:    {cof.shape}")
        print(f"\nEC label values: {ec.tolist()}")
        print("\nReady to train! Run: python train.py")

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("\nPlease run the data preparation pipeline first:")
        print("  jupyter notebook enzymeforge_data_processing.ipynb")
        sys.exit(1)
