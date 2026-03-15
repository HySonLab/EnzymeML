"""Generate mock EnzymeForge data for local testing on Mac.

Creates synthetic pickle files that mimic the real data format so you can
test the autoresearch scaffold without the actual protein data.

Usage: python generate_mock_data.py [--num-proteins 200] [--num-classes 10]

After running, the autoresearch train.py should work immediately.
Replace with real data by copying pickles from your GPU server.
"""

import argparse
import os
import pickle
import random

import numpy as np

# Match the EnzymeForge config paths
DATA_DIR = os.path.join(
    os.path.dirname(__file__), "..", "enzymeforge", "data", "ec"
)

# Also update the config YAML to match
CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "enzymeforge", "configs",
    "enzymeforge_config.yaml",
)


def random_seq(length):
    """Generate random amino acid sequence."""
    return "".join(random.choices("ACDEFGHIKLMNPQRSTVWY", k=length))


def generate_data(num_proteins, num_classes, input_dim, min_len=50, max_len=300):
    """Generate mock protein data dicts."""
    data_dict = {}
    embed_dict = {}
    struct_dict = {}
    cofactor_dict = {}

    for i in range(num_proteins):
        pid = f"MOCK_{i:04d}"
        seq_len = random.randint(min_len, max_len)
        seq = random_seq(seq_len)
        ec_label = random.randint(0, num_classes - 1)

        data_dict[pid] = [seq, ec_label]

        # Embedding: [L, input_dim] — random but with some class-dependent signal
        base_embed = np.random.randn(seq_len, input_dim).astype(np.float32) * 0.1
        # Add weak class signal to first few dims
        base_embed[:, :num_classes] += np.eye(num_classes)[ec_label] * 0.5
        embed_dict[pid] = base_embed

        # Structure: [L, 5, 3] — random 3D coords with some spatial structure
        coords = np.cumsum(np.random.randn(seq_len, 5, 3).astype(np.float32) * 0.5, axis=0)
        pdb_seq = seq  # same as full seq for mock data
        struct_dict[pid] = (coords, pdb_seq)

        # Cofactor features: [L, 21] — mostly zeros with sparse cofactor signals
        cof = np.zeros((seq_len, 21), dtype=np.float32)
        # Randomly place 1-3 cofactor binding sites
        num_sites = random.randint(1, 3)
        for _ in range(num_sites):
            site = random.randint(0, seq_len - 1)
            cof_type = random.randint(1, 20)
            cof[site, 0] = random.uniform(0.1, 1.0)  # distance feature
            cof[site, cof_type] = 1.0  # one-hot type
        cofactor_dict[pid] = cof

    return data_dict, embed_dict, struct_dict, cofactor_dict


def main():
    parser = argparse.ArgumentParser(description="Generate mock EnzymeForge data")
    parser.add_argument("--num-proteins", type=int, default=200,
                        help="Total number of mock proteins")
    parser.add_argument("--num-classes", type=int, default=10,
                        help="Number of EC classes")
    parser.add_argument("--input-dim", type=int, default=1024,
                        help="Embedding dimension (1024=ProtTrans, 1152=ESM-C)")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                        help="Fraction for train+val vs test")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"Generating {args.num_proteins} mock proteins with {args.num_classes} EC classes...")

    # Split into train+val and test
    train_size = int(args.num_proteins * args.train_ratio)
    test_size = args.num_proteins - train_size

    train_data, train_embed, train_struct, cofactor_dict = generate_data(
        train_size, args.num_classes, args.input_dim,
    )
    test_data, test_embed, test_struct, test_cofactor = generate_data(
        test_size, args.num_classes, args.input_dim,
    )

    # Merge cofactor dicts (shared across train/test in real data)
    cofactor_dict.update(test_cofactor)

    # Save pickles
    files = {
        "train.pkl": train_data,
        "train_embeddings.pkl": train_embed,
        "train_structures.pkl": train_struct,
        "test.pkl": test_data,
        "test_embeddings.pkl": test_embed,
        "test_structures.pkl": test_struct,
        "cofactor_features.pkl": cofactor_dict,
    }

    for fname, data in files.items():
        path = os.path.join(DATA_DIR, fname)
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"  Saved {fname} ({len(data)} entries)")

    # Update config YAML with correct num_ec_classes
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            config_text = f.read()

        import re
        config_text = re.sub(
            r"num_ec_classes:\s*\d+",
            f"num_ec_classes: {args.num_classes}",
            config_text,
        )
        config_text = re.sub(
            r"input_dim:\s*\d+",
            f"input_dim: {args.input_dim}",
            config_text,
        )

        with open(CONFIG_PATH, "w") as f:
            f.write(config_text)
        print(f"\n  Updated config: num_ec_classes={args.num_classes}, input_dim={args.input_dim}")

    print(f"\nData saved to: {DATA_DIR}")
    print(f"  Train+val: {train_size} proteins")
    print(f"  Test:      {test_size} proteins")
    print(f"\nReady! Run: cd autoresearch_enzymeforge && python train.py")


if __name__ == "__main__":
    main()
