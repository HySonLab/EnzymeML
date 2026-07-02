"""Backfill missing structures via ESMFold and update processed pickles.

Generates structures for proteins that are in clean_records but missing
from all_structures.pkl. Covers both training proteins (AlphaFold DB
returned 404) and test-set proteins (NEW-392, Price-149) that were never
processed. Also generates ProtTrans embeddings for proteins missing from
embeddings_pt/. Adds zero cofactor features since AlphaFill requires
AlphaFold structures specifically.

Usage:
    # Backfill from a pre-built ID list (original behavior)
    python scripts/backfill_missing_structures.py --device cuda:1

    # Auto-detect missing test proteins from ablation ID files
    python scripts/backfill_missing_structures.py --device cuda:1 \
        --auto-detect-from enzymeforge_v2/ablation/ids/standard.txt \
                          enzymeforge_v2/ablation/ids/mechsplit.txt
"""
from __future__ import annotations

import argparse
import gc
import logging
import pickle
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCTURES_PKL = PROJECT_ROOT / "data/enzymeforge/processed/all_structures.pkl"
COFACTORS_PKL = PROJECT_ROOT / "data/enzymeforge/processed/all_cofactors.pkl"
CLEAN_RECORDS_PKL = PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl"
EMBEDDINGS_PT_DIR = PROJECT_ROOT / "data/enzymeforge/processed/embeddings_pt"
MISSING_IDS_FILE = PROJECT_ROOT / "data/generated/missing_structures.txt"
PDB_CACHE_DIR = PROJECT_ROOT / "data/generated/esmfold_pdbs"

# Backbone atom order matching v1 pipeline (N, CA, C, O, CB)
BACKBONE_ATOMS = ["N", "CA", "C", "O", "CB"]
COFACTOR_DIM = 21


def parse_pdb_backbone(pdb_path: Path, num_atoms: int = 5) -> np.ndarray:
    """Extract backbone atom coordinates from a PDB file.

    Returns [L, num_atoms, 3] numpy array. Missing atoms get NaN coords.
    """
    from collections import defaultdict

    residue_atoms: dict[int, dict[str, np.ndarray]] = defaultdict(dict)

    with open(pdb_path) as f:
        for line in f:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in BACKBONE_ATOMS:
                continue
            res_seq = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            residue_atoms[res_seq][atom_name] = np.array([x, y, z], dtype=np.float32)

    if not residue_atoms:
        return np.zeros((0, num_atoms, 3), dtype=np.float32)

    sorted_res = sorted(residue_atoms.keys())
    L = len(sorted_res)
    coords = np.full((L, num_atoms, 3), np.nan, dtype=np.float32)

    for i, res_idx in enumerate(sorted_res):
        atoms = residue_atoms[res_idx]
        for j, atom_name in enumerate(BACKBONE_ATOMS[:num_atoms]):
            if atom_name in atoms:
                coords[i, j] = atoms[atom_name]

    return coords


def _auto_detect_missing(id_files: list[Path]) -> list[str]:
    """Return IDs present in *id_files* but absent from all_structures.pkl."""
    with open(STRUCTURES_PKL, "rb") as f:
        structures = pickle.load(f)
    wanted: set[str] = set()
    for p in id_files:
        for line in p.read_text().splitlines():
            uid = line.strip()
            if uid:
                wanted.add(uid)
    missing = sorted(wanted - set(structures.keys()))
    del structures
    gc.collect()
    return missing


def main():
    parser = argparse.ArgumentParser(description="Backfill missing structures via ESMFold")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--missing-ids", type=Path, default=MISSING_IDS_FILE)
    parser.add_argument("--pdb-cache", type=Path, default=PDB_CACHE_DIR)
    parser.add_argument(
        "--auto-detect-from", type=Path, nargs="+", default=None,
        help="ID list files; missing IDs are auto-detected vs all_structures.pkl",
    )
    args = parser.parse_args()

    # Determine which IDs to backfill
    if args.auto_detect_from:
        missing_ids = _auto_detect_missing(args.auto_detect_from)
        logger.info("Auto-detected %d missing IDs from %d file(s)",
                     len(missing_ids), len(args.auto_detect_from))
    else:
        missing_ids = [line.strip() for line in args.missing_ids.read_text().splitlines() if line.strip()]
        logger.info("Missing IDs to backfill: %d", len(missing_ids))

    if not missing_ids:
        logger.info("Nothing to backfill.")
        return 0

    # Load sequences from clean_records (covers train + test splits)
    with open(CLEAN_RECORDS_PKL, "rb") as f:
        records = pickle.load(f)
    seq_by_uid = {r["entry"]: r["sequence"] for r in records if "entry" in r and "sequence" in r}
    del records
    gc.collect()

    sequences_dict = {}
    for uid in missing_ids:
        if uid in seq_by_uid:
            sequences_dict[uid] = seq_by_uid[uid]
        else:
            logger.warning("No sequence for %s, skipping", uid)
    del seq_by_uid
    gc.collect()

    logger.info("Have sequences for %d / %d missing proteins", len(sequences_dict), len(missing_ids))

    # Phase 1: Run ESMFold
    from enzymeforge.data.esmfold_predict import predict_structures_esmfold

    pdb_results = predict_structures_esmfold(
        sequences_dict,
        cache_dir=str(args.pdb_cache),
        device=args.device,
        max_seq_len=1020,
    )
    logger.info("ESMFold predicted %d structures", len(pdb_results))

    # Unload ESMFold to free GPU memory
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase 2: Parse PDBs into backbone coords
    logger.info("Parsing PDB files into backbone coordinates...")
    new_structures: dict[str, tuple] = {}
    for uid in sequences_dict:
        pdb_path = args.pdb_cache / f"{uid}.pdb"
        if not pdb_path.exists():
            logger.warning("PDB not generated for %s", uid)
            continue
        coords = parse_pdb_backbone(pdb_path)
        if coords.shape[0] == 0:
            logger.warning("Empty coords for %s", uid)
            continue
        new_structures[uid] = (torch.as_tensor(coords, dtype=torch.float32), sequences_dict[uid])

    logger.info("Parsed %d structures from PDB files", len(new_structures))

    # Phase 3: Update all_structures.pkl
    logger.info("Updating %s ...", STRUCTURES_PKL)
    with open(STRUCTURES_PKL, "rb") as f:
        all_structures = pickle.load(f)
    before = len(all_structures)
    all_structures.update(new_structures)
    after = len(all_structures)
    with open(STRUCTURES_PKL, "wb") as f:
        pickle.dump(all_structures, f)
    logger.info("all_structures.pkl: %d -> %d entries (+%d)", before, after, after - before)
    del all_structures
    gc.collect()

    # Phase 4: Update all_cofactors.pkl with zero features
    logger.info("Updating %s with zero cofactors...", COFACTORS_PKL)
    with open(COFACTORS_PKL, "rb") as f:
        all_cofactors = pickle.load(f)
    before = len(all_cofactors)
    for uid, (coords_tensor, _seq) in new_structures.items():
        L = coords_tensor.shape[0]
        all_cofactors[uid] = torch.zeros(L, COFACTOR_DIM, dtype=torch.float32)
    after = len(all_cofactors)
    with open(COFACTORS_PKL, "wb") as f:
        pickle.dump(all_cofactors, f)
    logger.info("all_cofactors.pkl: %d -> %d entries (+%d)", before, after, after - before)

    # Phase 5: Generate ProtTrans embeddings for proteins missing from embeddings_pt/
    need_emb = [uid for uid in new_structures if not (EMBEDDINGS_PT_DIR / f"{uid}.pt").exists()]
    if need_emb:
        logger.info("Generating ProtTrans embeddings for %d proteins...", len(need_emb))
        from enzymeforge.data.generate_embeddings import generate_embeddings

        emb_seqs = {uid: sequences_dict[uid] for uid in need_emb}
        embeddings = generate_embeddings(
            emb_seqs, backend="prottrans", device=args.device,
        )

        EMBEDDINGS_PT_DIR.mkdir(parents=True, exist_ok=True)
        for uid, emb_tensor in embeddings.items():
            torch.save(emb_tensor, EMBEDDINGS_PT_DIR / f"{uid}.pt")
        logger.info("Saved %d embedding files to %s", len(embeddings), EMBEDDINGS_PT_DIR)

        del embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        logger.info("All backfilled proteins already have embeddings.")

    logger.info("Done. Re-run the sweep to pick up the new proteins.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
