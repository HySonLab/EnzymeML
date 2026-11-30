"""Download AlphaFold structures with ESMFold fallback, extract backbone coordinates.

Downloads PDB files from the AlphaFold Database for a list of UniProt IDs.
For proteins not in AlphaFold DB (404), predicts structures using ESMFold.
Parses backbone atom coordinates (N, CA, C, O, R-group center) per residue,
and produces a structure dict compatible with the EnzymeML pipeline.

Output format::

    struct_dict = {
        protein_id: (numpy.ndarray[L, 5, 3], pdb_sequence_string)
    }

Usage::

    python data/download_structures.py \\
        --ids protein_ids.txt \\
        --output structures.pkl \\
        --cache-dir data/pdb_cache

The ``--ids`` file should contain one UniProt ID per line (e.g., ``P12345``).
"""

import argparse
import logging
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

logger = logging.getLogger(__name__)

ALPHAFOLD_MODEL_VERSION = 6  # AlphaFold DB version (v4 retired, v6 current as of 2026)
ALPHAFOLD_URL_TEMPLATE = (
    "https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v"
    + str(ALPHAFOLD_MODEL_VERSION)
    + ".pdb"
)
FETCH_TIMEOUT = 15
REQUEST_DELAY = 0.02  # seconds between requests per thread
CHECKPOINT_INTERVAL = 500  # save intermediate results every N proteins

# Backbone atom order must match features_extractors.py:
# N=0, CA=1, C=2, O=3, R-group=4
BACKBONE_ATOMS = ("N", "CA", "C", "O")

THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

STANDARD_RESIDUES = set(THREE_TO_ONE.keys())

# Validate UniProt IDs before URL interpolation
_UNIPROT_RE = re.compile(r"^[A-Za-z0-9_-]{2,20}$")


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _download_single(uniprot_id, cache_dir):
    """Download a single PDB file from AlphaFold DB.

    Args:
        uniprot_id: UniProt accession (e.g., "P12345").
        cache_dir: Path to local cache directory.

    Returns:
        (uniprot_id, pdb_path) on success, (uniprot_id, None) on failure.
    """
    cache_path = Path(cache_dir) / f"{uniprot_id}.pdb"

    if cache_path.exists() and cache_path.stat().st_size > 0:
        return (uniprot_id, str(cache_path))

    # Check 404 cache — skip IDs we already know don't exist
    not_found_path = Path(cache_dir) / ".not_found" / f"{uniprot_id}"
    if not_found_path.exists():
        return (uniprot_id, None)

    if not _UNIPROT_RE.match(uniprot_id):
        logger.warning("Invalid UniProt ID format: %s — skipping", uniprot_id)
        return (uniprot_id, None)

    url = ALPHAFOLD_URL_TEMPLATE.format(uniprot_id=uniprot_id)

    try:
        time.sleep(REQUEST_DELAY)
        req = Request(url, headers={"User-Agent": "EnzymeML/1.0"})
        with urlopen(req, timeout=FETCH_TIMEOUT) as response:
            pdb_data = response.read()
    except HTTPError as exc:
        if exc.code == 404:
            logger.info("No AlphaFold model for %s (404)", uniprot_id)
            _mark_not_found(not_found_path)
        else:
            logger.warning("HTTP %d downloading %s", exc.code, uniprot_id)
        return (uniprot_id, None)
    except (URLError, OSError, TimeoutError) as exc:
        logger.warning("Download failed for %s: %s", uniprot_id, exc)
        return (uniprot_id, None)

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            fh.write(pdb_data)
    except OSError as exc:
        logger.warning("Failed to cache PDB for %s: %s", uniprot_id, exc)
        return (uniprot_id, None)

    return (uniprot_id, str(cache_path))


def _mark_not_found(path):
    """Cache a 404 result so we skip this ID on future runs."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    except OSError:
        pass


def download_pdb_files(protein_ids, cache_dir, max_workers=16):
    """Download PDB files from AlphaFold DB in parallel.

    Args:
        protein_ids: List of UniProt accession strings.
        cache_dir: Directory to cache downloaded PDB files.
        max_workers: Number of parallel download threads.

    Returns:
        Dict mapping protein_id to local PDB file path.
        Proteins that failed to download are omitted.
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    results = {}
    total = len(protein_ids)

    try:
        from tqdm import tqdm
        progress = tqdm(total=total, desc="Downloading PDBs", unit="file")
    except ImportError:
        progress = None
        logger.info("tqdm not available — progress will be logged")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_download_single, pid, cache_dir): pid
            for pid in protein_ids
        }

        for future in as_completed(futures):
            pid = futures[future]
            try:
                _, pdb_path = future.result()
                if pdb_path is not None:
                    results[pid] = pdb_path
            except Exception as exc:
                logger.warning("Unexpected error downloading %s: %s", pid, exc)

            if progress is not None:
                progress.update(1)

    if progress is not None:
        progress.close()

    logger.info(
        "Download complete: %d/%d successful", len(results), total
    )
    return results


# ---------------------------------------------------------------------------
# PDB parsing
# ---------------------------------------------------------------------------

def _compute_sidechain_center(residue):
    """Compute the center of mass of sidechain heavy atoms.

    For glycine (no sidechain) or residues with no sidechain atoms
    resolved, returns the CA position as fallback.

    Args:
        residue: BioPython Residue object.

    Returns:
        numpy.ndarray of shape (3,), or NaN array if CA is also missing.
    """
    backbone_names = {"N", "CA", "C", "O"}
    sidechain_coords = [
        atom.get_vector().get_array()
        for atom in residue.get_atoms()
        if atom.get_name() not in backbone_names
        and atom.element != "H"
    ]

    if sidechain_coords:
        return np.mean(sidechain_coords, axis=0).astype(np.float32)

    # Fallback to CA for GLY or missing sidechain
    if "CA" in residue:
        return residue["CA"].get_vector().get_array().astype(np.float32)

    return np.full(3, np.nan, dtype=np.float32)


def parse_pdb_structure(pdb_path):
    """Parse a PDB file and extract per-residue backbone coordinates.

    Extracts 5 atom positions per residue in the order expected by the
    pipeline: N (index 0), CA (index 1), C (index 2), O (index 3),
    R-group center (index 4).

    Args:
        pdb_path: Path to a PDB file.

    Returns:
        Tuple of (coords_ndarray, pdb_seq_str) where coords is
        shape [L, 5, 3] and pdb_seq is a single-letter amino acid string.
        Returns None if parsing fails or no valid residues found.
    """
    try:
        from Bio.PDB import PDBParser as BioPDBParser
    except ImportError:
        logger.error("BioPython is required: pip install biopython")
        return None

    parser = BioPDBParser(QUIET=True)

    try:
        structure = parser.get_structure("protein", pdb_path)
    except Exception as exc:
        logger.warning("Failed to parse PDB %s: %s", pdb_path, exc)
        return None

    coords_list = []
    sequence_chars = []

    for model in structure:
        for chain in model:
            for residue in chain:
                # Skip HETATM records and water
                if residue.get_id()[0] != " ":
                    continue

                resname = residue.get_resname().strip()
                if resname not in STANDARD_RESIDUES:
                    continue

                one_letter = THREE_TO_ONE[resname]
                sequence_chars.append(one_letter)

                # Extract backbone atoms (N, CA, C, O)
                atom_coords = np.full((5, 3), np.nan, dtype=np.float32)

                for idx, atom_name in enumerate(BACKBONE_ATOMS):
                    if atom_name in residue:
                        atom_coords[idx] = (
                            residue[atom_name]
                            .get_vector()
                            .get_array()
                            .astype(np.float32)
                        )

                # R-group center (index 4)
                atom_coords[4] = _compute_sidechain_center(residue)

                coords_list.append(atom_coords)

        # Only process first model (AlphaFold files have one model)
        break

    if not coords_list:
        logger.warning("No valid residues in %s", pdb_path)
        return None

    coords_array = np.stack(coords_list, axis=0)  # [L, 5, 3]
    pdb_seq = "".join(sequence_chars)

    logger.debug(
        "Parsed %s: %d residues, seq=%s...",
        pdb_path,
        len(pdb_seq),
        pdb_seq[:20],
    )

    return (coords_array, pdb_seq)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def download_and_process_structures(
    protein_ids,
    cache_dir="data/pdb_cache",
    max_workers=16,
    output_path=None,
    sequences_dict=None,
    esmfold_device="auto",
    esmfold_chunk_size=None,
):
    """Download AlphaFold structures with ESMFold fallback, extract backbone coords.

    Args:
        protein_ids: List of UniProt accession strings.
        cache_dir: Directory for caching PDB files.
        max_workers: Parallel download threads.
        output_path: Optional path to save final pickle. Intermediate
            checkpoints are saved every CHECKPOINT_INTERVAL proteins
            at ``{output_path}.partial.pkl``.
        sequences_dict: Optional dict mapping protein_id to amino acid sequence.
            Required for ESMFold fallback. If None, proteins missing from
            AlphaFold DB are skipped.
        esmfold_device: PyTorch device ("auto", "cuda", "mps", "cpu").
        esmfold_chunk_size: ESMFold chunk size. None = auto per device.

    Returns:
        Dict mapping protein_id to (ndarray[L, 5, 3], pdb_seq_str).
    """
    # Phase 1: Download from AlphaFold DB
    logger.info("Phase 1: Downloading %d structures from AlphaFold DB", len(protein_ids))
    pdb_paths = download_pdb_files(protein_ids, cache_dir, max_workers)

    # Phase 2: ESMFold fallback for missing structures
    missing_ids = [pid for pid in protein_ids if pid not in pdb_paths]
    if missing_ids and sequences_dict is not None:
        logger.info(
            "Phase 2: %d/%d missing from AlphaFold DB → running ESMFold fallback",
            len(missing_ids), len(protein_ids),
        )
        missing_sequences = {
            pid: sequences_dict[pid]
            for pid in missing_ids
            if pid in sequences_dict
        }

        if missing_sequences:
            from enzymeforge.data.esmfold_predict import predict_structures_esmfold

            esmfold_paths = predict_structures_esmfold(
                sequences_dict=missing_sequences,
                cache_dir=cache_dir,
                device=esmfold_device,
                chunk_size=esmfold_chunk_size,
            )
            pdb_paths.update(esmfold_paths)
            logger.info(
                "ESMFold recovered %d/%d missing structures",
                len(esmfold_paths), len(missing_ids),
            )
        else:
            logger.warning(
                "No sequences available for %d missing proteins — skipping ESMFold",
                len(missing_ids),
            )
    elif missing_ids:
        logger.warning(
            "%d/%d proteins missing from AlphaFold DB. "
            "Pass sequences_dict to enable ESMFold fallback.",
            len(missing_ids), len(protein_ids),
        )

    # Phase 3: Parse PDB files
    logger.info("Phase 3: Parsing %d PDB files", len(pdb_paths))
    struct_dict = {}
    failed = []
    ids_to_parse = sorted(pdb_paths.keys())

    try:
        from tqdm import tqdm
        iterator = tqdm(ids_to_parse, desc="Parsing PDBs", unit="file")
    except ImportError:
        iterator = ids_to_parse

    checkpoint_path = None
    if output_path is not None:
        checkpoint_path = str(output_path) + ".partial.pkl"

    for count, pid in enumerate(iterator, start=1):
        pdb_path = pdb_paths[pid]
        result = parse_pdb_structure(pdb_path)

        if result is not None:
            struct_dict[pid] = result
        else:
            failed.append(pid)

        # Checkpoint every CHECKPOINT_INTERVAL proteins
        if checkpoint_path is not None and count % CHECKPOINT_INTERVAL == 0:
            _save_checkpoint(struct_dict, checkpoint_path, count)

    # Summary
    download_failed = len(protein_ids) - len(pdb_paths)
    parse_failed = len(failed)
    success = len(struct_dict)

    logger.info(
        "Pipeline complete: %d/%d successful "
        "(%d download failures, %d parse failures)",
        success,
        len(protein_ids),
        download_failed,
        parse_failed,
    )

    if failed:
        logger.info("Parse failures: %s", ", ".join(failed[:20]))
        if len(failed) > 20:
            logger.info("  ... and %d more", len(failed) - 20)

    # Save final output
    if output_path is not None:
        _save_pickle(struct_dict, output_path)
        # Clean up checkpoint
        if checkpoint_path is not None:
            _remove_file(checkpoint_path)

    return struct_dict


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _save_checkpoint(data, path, count):
    """Save intermediate checkpoint atomically."""
    try:
        tmp_path = Path(path).with_suffix(".pkl.tmp")
        with open(tmp_path, "wb") as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(path)
        logger.info("Checkpoint saved: %d proteins → %s", count, path)
    except OSError as exc:
        logger.warning("Failed to save checkpoint: %s", exc)
        tmp_path = Path(path).with_suffix(".pkl.tmp")
        if tmp_path.exists():
            tmp_path.unlink()


def _save_pickle(data, path):
    """Save final structure dict to pickle atomically."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output.with_suffix(".pkl.tmp")
    with open(tmp_path, "wb") as fh:
        pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(output)
    logger.info("Saved structure dict (%d proteins) → %s", len(data), output)


def _remove_file(path):
    """Remove a file if it exists, logging any errors."""
    try:
        filepath = Path(path)
        if filepath.exists():
            filepath.unlink()
    except OSError as exc:
        logger.debug("Could not remove %s: %s", path, exc)


def _load_protein_ids(path):
    """Load protein IDs from a text file (one per line).

    Strips whitespace and skips empty lines and comments (lines
    starting with ``#``).

    Args:
        path: Path to the IDs file.

    Returns:
        List of protein ID strings.
    """
    ids = []
    with open(path, "r") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                ids.append(stripped)
    return ids


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_fasta_sequences(path):
    """Load protein sequences from a FASTA file.

    Returns:
        Dict mapping protein_id to sequence string.
    """
    sequences = {}
    current_id = None
    current_seq = []

    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(current_seq)
                # Extract ID: ">sp|P12345|NAME" → "P12345", or ">P12345" → "P12345"
                header = line[1:].split()[0]
                parts = header.split("|")
                current_id = parts[1] if len(parts) >= 3 else parts[0]
                current_seq = []
            elif current_id is not None:
                current_seq.append(line)

    if current_id is not None:
        sequences[current_id] = "".join(current_seq)

    return sequences


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Download AlphaFold structures (with ESMFold fallback) "
                    "and extract backbone coordinates.",
    )
    parser.add_argument(
        "--ids",
        required=True,
        help="Path to text file with one UniProt ID per line.",
    )
    parser.add_argument(
        "--output",
        default="structures.pkl",
        help="Output pickle path (default: structures.pkl).",
    )
    parser.add_argument(
        "--cache-dir",
        default="data/pdb_cache",
        help="Directory to cache downloaded PDB files (default: data/pdb_cache).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Number of parallel download threads (default: 16).",
    )
    parser.add_argument(
        "--sequences",
        default=None,
        help="FASTA file with protein sequences (enables ESMFold fallback).",
    )
    parser.add_argument(
        "--esmfold-device",
        default="auto",
        help="Device for ESMFold: auto, cuda, mps, cpu (default: auto).",
    )
    parser.add_argument(
        "--esmfold-chunk-size",
        type=int,
        default=None,
        help="ESMFold chunk size (default: auto — 64 for CUDA, 32 for MPS/CPU).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    protein_ids = _load_protein_ids(args.ids)
    if not protein_ids:
        logger.error("No protein IDs found in %s", args.ids)
        return

    logger.info("Loaded %d protein IDs from %s", len(protein_ids), args.ids)

    sequences_dict = None
    if args.sequences is not None:
        sequences_dict = _load_fasta_sequences(args.sequences)
        logger.info("Loaded %d sequences from %s", len(sequences_dict), args.sequences)

    struct_dict = download_and_process_structures(
        protein_ids=protein_ids,
        cache_dir=args.cache_dir,
        max_workers=args.max_workers,
        output_path=args.output,
        sequences_dict=sequences_dict,
        esmfold_device=args.esmfold_device,
        esmfold_chunk_size=args.esmfold_chunk_size,
    )

    logger.info("Done. %d structures saved to %s", len(struct_dict), args.output)


if __name__ == "__main__":
    main()
