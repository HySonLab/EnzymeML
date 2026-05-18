#!/usr/bin/env python3
"""Generate ProtTrans embeddings, ESMFold structures, and DSSP features
for GraphEC evaluation on our test sets.

Outputs go to baselines/GraphEC/Data/{ProtTrans,Structures,DSSP}/ in the
format GraphEC expects (.tensor files).

Usage:
    # Generate all features for standard test set
    python baselines/generate_graphec_features.py --split standard --gpu 0

    # Generate all features for both splits
    python baselines/generate_graphec_features.py --split all --gpu 0
"""
from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHEC_DATA = PROJECT_ROOT / "baselines" / "GraphEC" / "Data"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def get_proteins(split: str, mode: str = "test") -> dict[str, str]:
    """Return {uniprot_id: sequence} for the requested split and mode.

    Args:
        split: "standard", "mechsplit", or "all"
        mode: "test" (test proteins only) or "train" (train + test for retraining)
    """
    with open(PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb") as f:
        records = pickle.load(f)

    if split == "standard":
        if mode == "train":
            selected = list(records)  # all CLEAN records
        else:
            selected = [r for r in records if r["split"] in ("new392", "price149")]
    elif split == "mechsplit":
        with open(PROJECT_ROOT / "data/enzymeforge/processed/mechsplit.pkl", "rb") as f:
            ms = pickle.load(f)
        ms_ids = set(ms["train_entries"]) | set(ms["test_entries"])
        if mode == "train":
            selected = [r for r in records if r["entry"] in ms_ids]
        else:
            selected = [r for r in records if r["entry"] in set(ms["test_entries"])]
    elif split == "all":
        selected = list(records)  # everything
    else:
        raise ValueError(f"Unknown split: {split}")

    # Deduplicate
    seen = set()
    deduped = {}
    for r in selected:
        if r["entry"] not in seen:
            seen.add(r["entry"])
            deduped[r["entry"]] = r["sequence"]
    return deduped


def generate_prottrans(proteins: dict[str, str], device: str = "cuda:0"):
    """Generate ProtTrans (ProtT5-XL-U50) embeddings."""
    out_dir = GRAPHEC_DATA / "ProtTrans"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip already computed
    todo = {uid: seq for uid, seq in proteins.items()
            if not (out_dir / f"{uid}.tensor").exists()}
    if not todo:
        logger.info("ProtTrans: all %d proteins already computed", len(proteins))
        return
    logger.info("ProtTrans: generating for %d/%d proteins", len(todo), len(proteins))

    from transformers import T5Tokenizer, T5EncoderModel

    tokenizer = T5Tokenizer.from_pretrained(
        "Rostlab/prot_t5_xl_uniref50", do_lower_case=False
    )
    model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_uniref50")
    model = model.to(device)
    model.eval()

    for uid, seq in tqdm(todo.items(), desc="ProtTrans"):
        # ProtTrans expects spaces between AAs
        seq_spaced = " ".join(list(seq))
        inputs = tokenizer(seq_spaced, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            # Last hidden state, remove [CLS] padding at end
            emb = outputs.last_hidden_state[0, : len(seq), :].cpu()  # [L, 1024]

        torch.save(emb, out_dir / f"{uid}.tensor")

    logger.info("ProtTrans: done, saved to %s", out_dir)

    # Also save min/max for normalization (GraphEC loads these)
    max_path = out_dir / "Max_ProtTrans.npy"
    min_path = out_dir / "Min_ProtTrans.npy"
    if not max_path.exists():
        all_embs = []
        for f in out_dir.glob("*.tensor"):
            all_embs.append(torch.load(f, map_location="cpu", weights_only=False))
        if all_embs:
            cat = torch.cat(all_embs, dim=0)
            np.save(max_path, cat.max(dim=0).values.numpy())
            np.save(min_path, cat.min(dim=0).values.numpy())


def _pdb_string_to_coords(pdb_string: str) -> np.ndarray:
    """Parse PDB string to [L, 5, 3] backbone coords (N, CA, C, O, R-group centroid).

    Uses GraphEC's original parsing logic from Features/features.py.
    """
    current_pos = -1000
    X = []
    current_aa = {}
    for line in pdb_string.splitlines():
        if (line[0:4].strip() == "ATOM" and int(line[22:26].strip()) != current_pos) or line[0:4].strip() == "TER":
            if current_aa:
                R_group = []
                for atom in current_aa:
                    if atom not in ["N", "CA", "C", "O"]:
                        R_group.append(current_aa[atom])
                if not R_group:
                    R_group = [current_aa.get("CA", np.zeros(3))]
                R_group = np.array(R_group).mean(0)
                X.append([
                    current_aa.get("N", np.zeros(3)),
                    current_aa.get("CA", np.zeros(3)),
                    current_aa.get("C", np.zeros(3)),
                    current_aa.get("O", np.zeros(3)),
                    R_group,
                ])
                current_aa = {}
            if line[0:4].strip() != "TER":
                current_pos = int(line[22:26].strip())

        if line[0:4].strip() == "ATOM":
            atom = line[13:16].strip()
            if atom != "H":
                xyz = np.array([
                    line[30:38].strip(), line[38:46].strip(), line[46:54].strip()
                ]).astype(np.float32)
                current_aa[atom] = xyz

    # Handle last residue
    if current_aa:
        R_group = []
        for atom in current_aa:
            if atom not in ["N", "CA", "C", "O"]:
                R_group.append(current_aa[atom])
        if not R_group:
            R_group = [current_aa.get("CA", np.zeros(3))]
        R_group = np.array(R_group).mean(0)
        X.append([
            current_aa.get("N", np.zeros(3)),
            current_aa.get("CA", np.zeros(3)),
            current_aa.get("C", np.zeros(3)),
            current_aa.get("O", np.zeros(3)),
            R_group,
        ])

    return np.array(X) if X else np.zeros((0, 5, 3))


def _pdb_file_to_coords(pdb_path: Path) -> np.ndarray:
    """Parse a PDB file to [L, 5, 3] backbone coords."""
    return _pdb_string_to_coords(pdb_path.read_text())


def generate_esmfold_structures(proteins: dict[str, str], device: str = "cuda:0"):
    """Generate ESMFold structures and save as GraphEC .tensor format.

    For each protein:
    1. Check if a .tensor already exists (skip)
    2. Check if a pre-existing ESMFold PDB exists in data/generated/esmfold_pdbs/
    3. Otherwise, run ESMFold inference to generate the structure
    """
    struct_dir = GRAPHEC_DATA / "Structures"
    struct_dir.mkdir(parents=True, exist_ok=True)

    todo = {uid: seq for uid, seq in proteins.items()
            if not (struct_dir / f"{uid}.tensor").exists()}
    if not todo:
        logger.info("Structures: all %d proteins already computed", len(proteins))
        return
    logger.info("Structures: generating for %d/%d proteins", len(todo), len(proteins))

    # Phase 1: Convert any existing PDB files
    esmfold_pdb_dir = PROJECT_ROOT / "data/generated/esmfold_pdbs"
    converted = 0
    need_inference = {}
    for uid, seq in tqdm(list(todo.items()), desc="Structures (from PDB)"):
        pdb_path = esmfold_pdb_dir / f"{uid}.pdb"
        if pdb_path.exists():
            coords = _pdb_file_to_coords(pdb_path)
            if len(coords) > 0:
                tensor = torch.tensor(coords, dtype=torch.float32)
                torch.save(tensor, struct_dir / f"{uid}.tensor")
                converted += 1
        else:
            need_inference[uid] = seq
    logger.info("Structures: converted %d from existing PDBs, %d need ESMFold inference",
                converted, len(need_inference))

    if not need_inference:
        logger.info("Structures: done, saved to %s", struct_dir)
        return

    # Phase 2: Run ESMFold inference for missing proteins
    import esm

    logger.info("Loading ESMFold model (this may take a few minutes)...")
    esmfold_model = esm.pretrained.esmfold_v1()
    esmfold_model = esmfold_model.eval()
    esmfold_model.set_chunk_size(128)
    esmfold_model = esmfold_model.to(device)

    # Sort by length for efficient batching (short sequences first)
    sorted_items = sorted(need_inference.items(), key=lambda x: len(x[1]))
    failed = []

    # atom14 indices: 0=N, 1=CA, 2=C, 3=CB, 4=O  (standard residue ordering)
    # GraphEC wants [L, 5, 3] as (N, CA, C, O, R-group centroid)
    # We use CB as the R-group representative (same as GraphEC's fallback for GLY)
    ATOM14_REORDER = [0, 1, 2, 4, 3]  # N, CA, C, O, CB

    for uid, seq in tqdm(sorted_items, desc="ESMFold inference"):
        # Double-check (crash-resilient)
        if (struct_dir / f"{uid}.tensor").exists():
            continue
        try:
            with torch.no_grad():
                output = esmfold_model.infer([seq])

            # Extract coords directly from atom14 positions (last recycle)
            # positions shape: [num_recycles, B, L, 14, 3]
            pos = output["positions"][-1, 0].cpu()  # [L, 14, 3]
            coords = pos[:, ATOM14_REORDER, :]  # [L, 5, 3] -> N, CA, C, O, CB

            if coords.shape[0] == 0:
                logger.warning("ESMFold produced empty structure for %s (len=%d)", uid, len(seq))
                failed.append(uid)
                continue

            torch.save(coords.to(torch.float32), struct_dir / f"{uid}.tensor")

        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                logger.warning("OOM for %s (len=%d), skipping", uid, len(seq))
                torch.cuda.empty_cache()
                failed.append(uid)
            else:
                raise
        except Exception as e:
            logger.warning("ESMFold failed for %s: %s", uid, e)
            failed.append(uid)

    # Free ESMFold model memory
    del esmfold_model
    torch.cuda.empty_cache()

    if failed:
        logger.warning("ESMFold failed for %d proteins: %s",
                        len(failed), failed[:10])
    logger.info("Structures: done, saved to %s", struct_dir)


def generate_dssp(proteins: dict[str, str]):
    """Generate DSSP features from structure tensors using pydssp.

    Uses pydssp (pure Python, no external binary) to assign secondary
    structure from backbone coordinates, then builds a 184-d feature
    vector per residue matching GraphEC's expected format.
    """
    dssp_dir = GRAPHEC_DATA / "DSSP"
    dssp_dir.mkdir(parents=True, exist_ok=True)
    struct_dir = GRAPHEC_DATA / "Structures"

    todo = {uid: seq for uid, seq in proteins.items()
            if not (dssp_dir / f"{uid}.tensor").exists()
            and (struct_dir / f"{uid}.tensor").exists()}
    if not todo:
        logger.info("DSSP: all proteins already computed or no structures available")
        return
    logger.info("DSSP: generating for %d proteins", len(todo))

    import pydssp

    ss_map = {"H": 0, "B": 1, "E": 2, "G": 3, "I": 4, "T": 5, "S": 6, "-": 7}

    for uid in tqdm(todo, desc="DSSP"):
        try:
            struct = torch.load(
                struct_dir / f"{uid}.tensor", map_location="cpu", weights_only=False
            )
            # struct is [L, 5, 3] (N, CA, C, O, CB)
            # pydssp needs [L, 4, 3] (N, CA, C, O)
            coords = struct[:, :4, :].float()

            # pydssp.assign expects [batch, L, 4, 3] or [L, 4, 3]
            ss_str = pydssp.assign(coords.unsqueeze(0))[0]  # string like "HHHEEEE--"

            seq_len = len(ss_str)
            # GraphEC's actual DSSP features are 9-d: 8 SS one-hot + 1 RSA placeholder
            # (paper says 184d but shipped features are 9d)
            features = np.zeros((seq_len, 9), dtype=np.float32)
            for i, ss in enumerate(ss_str):
                features[i, ss_map.get(ss, 7)] = 1.0
                # features[i, 8] = RSA — not available from pydssp, leave as 0

            torch.save(
                torch.tensor(features, dtype=torch.float32),
                dssp_dir / f"{uid}.tensor",
            )
        except Exception as e:
            logger.warning("DSSP failed for %s: %s", uid, e)

    logger.info("DSSP: done, saved to %s", dssp_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="standard", choices=["standard", "mechsplit", "all"])
    parser.add_argument("--mode", default="test", choices=["test", "train"],
                        help="'test' for test proteins only, 'train' for train+test (retraining)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip-prottrans", action="store_true",
                        help="Skip ProtTrans generation (if already done)")
    parser.add_argument("--skip-structures", action="store_true")
    parser.add_argument("--skip-dssp", action="store_true")
    args = parser.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    proteins = get_proteins(args.split, args.mode)
    logger.info("Total proteins for %s split (mode=%s): %d", args.split, args.mode, len(proteins))

    if not args.skip_structures:
        generate_esmfold_structures(proteins, device)

    if not args.skip_prottrans:
        generate_prottrans(proteins, device)

    if not args.skip_dssp:
        generate_dssp(proteins)

    # Report coverage
    total = len(proteins)
    has_all = 0
    for uid in proteins:
        pt = (GRAPHEC_DATA / "ProtTrans" / f"{uid}.tensor").exists()
        st = (GRAPHEC_DATA / "Structures" / f"{uid}.tensor").exists()
        ds = (GRAPHEC_DATA / "DSSP" / f"{uid}.tensor").exists()
        if pt and st and ds:
            has_all += 1
    logger.info("Feature coverage: %d/%d (%.1f%%)", has_all, total, 100 * has_all / max(total, 1))


if __name__ == "__main__":
    main()
