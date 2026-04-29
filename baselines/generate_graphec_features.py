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
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHEC_DATA = PROJECT_ROOT / "baselines" / "GraphEC" / "Data"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def get_test_proteins(split: str) -> dict[str, str]:
    """Return {uniprot_id: sequence} for the requested split."""
    with open(PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb") as f:
        records = pickle.load(f)

    if split == "standard":
        test = [r for r in records if r["split"] in ("new392", "price149")]
    elif split == "mechsplit":
        ids_file = PROJECT_ROOT / "enzymeforge_v2/ablation/ids/mechsplit.txt"
        ids = set(line.strip() for line in open(ids_file) if line.strip())
        test = [r for r in records if r["entry"] in ids]
    elif split == "all":
        test_std = [r for r in records if r["split"] in ("new392", "price149")]
        ids_file = PROJECT_ROOT / "enzymeforge_v2/ablation/ids/mechsplit.txt"
        ids = set(line.strip() for line in open(ids_file) if line.strip())
        test_mech = [r for r in records if r["entry"] in ids]
        test = test_std + test_mech
        # Deduplicate
        seen = set()
        deduped = []
        for r in test:
            if r["entry"] not in seen:
                seen.add(r["entry"])
                deduped.append(r)
        test = deduped
    else:
        raise ValueError(f"Unknown split: {split}")

    return {r["entry"]: r["sequence"] for r in test}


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


def generate_esmfold_structures(proteins: dict[str, str], device: str = "cuda:0"):
    """Generate ESMFold structures and save as GraphEC .tensor format."""
    struct_dir = GRAPHEC_DATA / "Structures"
    struct_dir.mkdir(parents=True, exist_ok=True)

    todo = {uid: seq for uid, seq in proteins.items()
            if not (struct_dir / f"{uid}.tensor").exists()}
    if not todo:
        logger.info("Structures: all %d proteins already computed", len(proteins))
        return
    logger.info("Structures: generating for %d/%d proteins", len(todo), len(proteins))

    # Check if we have existing ESMFold PDBs
    esmfold_pdb_dir = PROJECT_ROOT / "data/generated/esmfold_pdbs"
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)

    for uid, seq in tqdm(todo.items(), desc="Structures"):
        pdb_path = esmfold_pdb_dir / f"{uid}.pdb"

        if pdb_path.exists():
            # Parse PDB to get backbone coordinates
            structure = parser.get_structure(uid, str(pdb_path))
            coords = []
            for model in structure:
                for chain in model:
                    for residue in chain:
                        if residue.id[0] != " ":
                            continue  # skip hetero
                        atom_coords = []
                        for atom_name in ["N", "CA", "C", "O", "CB"]:
                            if atom_name in residue:
                                atom_coords.append(residue[atom_name].get_vector().get_array())
                            else:
                                atom_coords.append([0.0, 0.0, 0.0])
                        coords.append(atom_coords)
                break  # first model only

            if coords:
                tensor = torch.tensor(np.array(coords), dtype=torch.float32)
                torch.save(tensor, struct_dir / f"{uid}.tensor")
                # Also save PDB
                if not (struct_dir / f"{uid}.pdb").exists():
                    os.symlink(str(pdb_path), str(struct_dir / f"{uid}.pdb"))
        else:
            logger.warning("No PDB for %s — need to run ESMFold", uid)

    logger.info("Structures: done, saved to %s", struct_dir)


def generate_dssp(proteins: dict[str, str]):
    """Generate DSSP features from PDB structures."""
    dssp_dir = GRAPHEC_DATA / "DSSP"
    dssp_dir.mkdir(parents=True, exist_ok=True)
    struct_dir = GRAPHEC_DATA / "Structures"

    todo = {uid: seq for uid, seq in proteins.items()
            if not (dssp_dir / f"{uid}.tensor").exists()
            and (struct_dir / f"{uid}.pdb").exists()}
    if not todo:
        logger.info("DSSP: all proteins already computed or no PDBs available")
        return
    logger.info("DSSP: generating for %d proteins", len(todo))

    try:
        from Bio.PDB import PDBParser
        from Bio.PDB.DSSP import DSSP
    except ImportError:
        logger.error("BioPython DSSP not available")
        return

    parser = PDBParser(QUIET=True)

    # DSSP feature encoding (8 SS types + RSA + other features → 184d total)
    # GraphEC uses a rich DSSP encoding; we approximate with 8-class SS one-hot
    # padded to 184d (matching their feature dim)
    ss_map = {"H": 0, "B": 1, "E": 2, "G": 3, "I": 4, "T": 5, "S": 6, "-": 7}

    for uid in tqdm(todo, desc="DSSP"):
        pdb_path = struct_dir / f"{uid}.pdb"
        try:
            structure = parser.get_structure(uid, str(pdb_path))
            model = structure[0]
            dssp = DSSP(model, str(pdb_path), dssp="mkdssp")

            features = []
            for key in dssp.keys():
                ss = dssp[key][2]  # secondary structure
                rsa = dssp[key][3]  # relative solvent accessibility
                phi = dssp[key][4] / 180.0  # normalized
                psi = dssp[key][5] / 180.0

                # Build feature vector (184d to match GraphEC)
                feat = np.zeros(184)
                feat[ss_map.get(ss, 7)] = 1.0  # SS one-hot (8d)
                feat[8] = rsa  # RSA
                feat[9] = phi  # phi
                feat[10] = psi  # psi
                features.append(feat)

            if features:
                tensor = torch.tensor(np.array(features), dtype=torch.float32)
                torch.save(tensor, dssp_dir / f"{uid}.tensor")
        except Exception as e:
            logger.warning("DSSP failed for %s: %s", uid, e)

    logger.info("DSSP: done, saved to %s", dssp_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="standard", choices=["standard", "mechsplit", "all"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip-prottrans", action="store_true",
                        help="Skip ProtTrans generation (if already done)")
    parser.add_argument("--skip-structures", action="store_true")
    parser.add_argument("--skip-dssp", action="store_true")
    args = parser.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    proteins = get_test_proteins(args.split)
    logger.info("Total proteins for %s split: %d", args.split, len(proteins))

    if not args.skip_structures:
        generate_esmfold_structures(proteins, device)

    if not args.skip_prottrans:
        generate_prottrans(proteins, device)

    if not args.skip_dssp:
        generate_dssp(proteins)

    # Report coverage
    from baselines.run_graphec_eval import check_features
    check_features(list(proteins.keys()))


if __name__ == "__main__":
    main()
