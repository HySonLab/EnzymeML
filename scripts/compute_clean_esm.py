"""Compute ESM-1b mean embeddings for CLEAN baseline evaluation.

CLEAN expects per-protein .pt files in data/esm_data/ with format:
    {'mean_representations': {33: tensor[1280]}}

Usage:
    python scripts/compute_clean_esm.py --device cuda:1
"""
from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_ROOT = PROJECT_ROOT.parent / "CLEAN" / "app"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s")
logger = logging.getLogger(__name__)


def load_test_sequences(split: str) -> dict[str, str]:
    """Load protein sequences from our data for a given split or ID file."""
    ids_path = PROJECT_ROOT / "enzymeforge_v2" / "ablation" / "ids"
    if split == "standard":
        id_file = ids_path / "standard.txt"
    elif split == "mechsplit":
        id_file = ids_path / "mechsplit.txt"
    elif split == "train_mechsplit":
        id_file = ids_path / "train_mechsplit.txt"
    elif split == "train_standard":
        id_file = ids_path / "train_standard.txt"
    else:
        id_file = ids_path / f"{split}.txt"

    test_ids = set(line.strip() for line in id_file.read_text().splitlines() if line.strip())

    with open(PROJECT_ROOT / "data" / "enzymeforge" / "processed" / "clean_records.pkl", "rb") as f:
        records = pickle.load(f)

    seqs = {}
    if isinstance(records, dict):
        for uid, rec in records.items():
            if uid in test_ids:
                seq = rec.get("sequence", rec.get("seq", ""))
                if seq:
                    seqs[uid] = seq
    elif isinstance(records, list):
        for rec in records:
            uid = rec.get("entry", rec.get("uniprot_id", rec.get("id", "")))
            if uid in test_ids:
                seq = rec.get("sequence", rec.get("seq", ""))
                if seq:
                    seqs[uid] = seq

    return seqs


def compute_esm1b_embeddings(sequences: dict[str, str], device: str, output_dir: Path, batch_size: int = 8):
    """Compute ESM-1b layer 33 mean embeddings."""
    import esm as esm_module

    output_dir.mkdir(parents=True, exist_ok=True)

    # Skip already computed
    todo = {uid: seq for uid, seq in sequences.items() if not (output_dir / f"{uid}.pt").exists()}
    logger.info("%d sequences to embed (%d already cached)", len(todo), len(sequences) - len(todo))

    if not todo:
        return

    # Load ESM-1b
    logger.info("Loading ESM-1b model...")
    model, alphabet = esm_module.pretrained.esm1b_t33_650M_UR50S()
    model = model.to(device)
    model.eval()
    batch_converter = alphabet.get_batch_converter()

    items = list(todo.items())
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        data = [(uid, seq[:1022]) for uid, seq in batch]  # ESM-1b max 1024 tokens

        batch_labels, batch_strs, batch_tokens = batch_converter(data)
        batch_tokens = batch_tokens.to(device)

        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[33], return_contacts=False)

        representations = results["representations"][33]  # [B, L, 1280]

        for j, (uid, seq) in enumerate(data):
            # Mean over sequence length (exclude BOS/EOS tokens)
            seq_len = min(len(seq), 1022)
            mean_repr = representations[j, 1:seq_len + 1].mean(0).cpu()
            torch.save({"mean_representations": {33: mean_repr}}, output_dir / f"{uid}.pt")

        if (i // batch_size) % 50 == 0:
            logger.info("  Embedded %d / %d", min(i + batch_size, len(items)), len(items))

    logger.info("Done: %d embeddings saved to %s", len(todo), output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--splits", nargs="+", default=["standard", "mechsplit"])
    args = parser.parse_args()

    esm_dir = CLEAN_ROOT / "data" / "esm_data"

    # Also need train set embeddings
    all_seqs = {}
    for split in args.splits:
        seqs = load_test_sequences(split)
        logger.info("Loaded %d sequences for %s split", len(seqs), split)
        all_seqs.update(seqs)

    logger.info("Total unique sequences to embed: %d", len(all_seqs))
    compute_esm1b_embeddings(all_seqs, args.device, esm_dir, args.batch_size)


if __name__ == "__main__":
    main()
