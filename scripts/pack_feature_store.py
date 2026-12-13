#!/usr/bin/env python3
"""Pack per-protein .pt feature files into one store, then verify it bitwise.

CPU only; run once on the cluster before the multi-seed cofactor study.

  # ESM-2 embeddings for MechSplit train + test (raw dtype kept)
  python scripts/pack_feature_store.py pack \
      --src-dir data/generated/esm2_650m_pt \
      --ids enzymeforge_v2/ablation/ids/train_mechsplit.txt \
      --ids enzymeforge_v2/ablation/ids/mechsplit.txt \
      --out data/packed/esm2_650m_mechsplit

  # ForgeAS features: ForgeAS-scalar rows read only the first 2 columns
  python scripts/pack_feature_store.py pack --max-cols 2 \
      --src-dir data/generated/forgeas_features \
      --ids enzymeforge_v2/ablation/ids/train_mechsplit.txt \
      --ids enzymeforge_v2/ablation/ids/mechsplit.txt \
      --out data/packed/forgeas_scalar2_mechsplit

  python scripts/pack_feature_store.py verify --out data/packed/esm2_650m_mechsplit

``verify`` re-reads every source file and compares dtype, shape and values
bitwise; it exits 1 on any mismatch, so a store that does not reproduce the
files is never used for training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from enzymeforge_v2.packed_store import pack, verify  # noqa: E402


def _read_ids(paths: list[Path]) -> list[str]:
    out: list[str] = []
    for p in paths:
        out += [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    return list(dict.fromkeys(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--src-dir", type=Path, required=True)
    p.add_argument("--ids", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True, help="prefix; writes .bin and .index.json")
    p.add_argument("--max-cols", type=int, default=None)
    v = sub.add_parser("verify")
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--src-dir", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "pack":
        ids = _read_ids(a.ids)
        meta = pack(a.src_dir, ids, a.out, max_cols=a.max_cols, progress_every=2000)
        meta = {k: (len(v) if k == "missing" else v) for k, v in meta.items()}
        print(json.dumps({"ids_requested": len(ids), **meta}, indent=1))
        return 0
    res = verify(a.out, a.src_dir)
    print(json.dumps({"checked": res["checked"], "mismatched": len(res["mismatched"]),
                      "first_mismatches": res["mismatched"][:10]}, indent=1))
    return 1 if res["mismatched"] else 0


if __name__ == "__main__":
    sys.exit(main())
