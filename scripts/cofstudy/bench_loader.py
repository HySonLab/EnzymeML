#!/usr/bin/env python3
"""Time the MechSplit training DataLoader with and without the packed stores.

CPU only (no model). Reads N training proteins in shuffled order, the access
pattern of an epoch, and reports samples/s per configuration plus the implied
data time per epoch for the full training list. Also asserts that the store
path returns the same batches as the file path.

  python scripts/cofstudy/bench_loader.py --n 800 --workers 0 4
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from enzymeforge_v2 import packed_store as ps  # noqa: E402
from enzymeforge_v2.ablation.run_sweep import _build_loader  # noqa: E402
from enzymeforge_v2.data_loader import build_records_from_pickles  # noqa: E402

P = "data/enzymeforge/processed/"
STORES = {"data/generated/esm2_650m_pt": "data/packed/esm2_650m_mechsplit",
          "data/generated/forgeas_features": "data/packed/forgeas_scalar2_mechsplit"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 4])
    a = ap.parse_args()
    import pickle
    ids = [l.strip() for l in open("enzymeforge_v2/ablation/ids/train_mechsplit.txt") if l.strip()]
    n_train = len(ids)
    random.Random(0).shuffle(ids)
    ids = ids[:a.n]
    ec = pickle.load(open(P + "ec_mapping.pkl", "rb"))["ec_to_idx"]
    recs = build_records_from_pickles(ids, clean_records_pkl=P + "clean_records.pkl",
                                      structures_pkl=P + "all_structures.pkl",
                                      cofactors_pkl=P + "all_cofactors.pkl",
                                      embeddings_pt_dir="data/generated/esm2_650m_pt",
                                      ec_label_map=ec)
    print(f"{len(recs)} records; full training list {n_train}")
    first = {}
    for use_store in (False, True):
        ps.clear_registry()
        if use_store:
            for src, pre in STORES.items():
                ps.register_store(src, pre)
        for w in a.workers:
            dl = _build_loader(recs, Path("data/generated/forgeas_features"), active_site_dim=2,
                               batch_size=16, shuffle=True, num_workers=w, seed=0,
                               persistent_workers=False)
            t = time.time()
            batches = [b for b in dl]
            dt = time.time() - t
            key = w
            if key in first:
                same = all(torch.equal(x["embedding"], y["embedding"]) and
                           torch.equal(x["active_site"], y["active_site"])
                           for x, y in zip(first[key], batches))
            else:
                first[key], same = batches, None
            rate = len(recs) / dt
            print(f"store={use_store!s:5} workers={w}: {rate:7.1f} samples/s -> "
                  f"{n_train / rate / 60:6.1f} min data time per epoch"
                  + ("" if same is None else f"; identical to file path: {same}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
