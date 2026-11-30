"""Master data preparation pipeline for EnzymeForge EC number prediction.

Reads CLEAN benchmark CSVs and produces all pickle files needed by
``enzymeforge/train/data_loader_ec.py``.  Each step saves intermediate
results so the pipeline is resumable via ``--steps`` and ``--skip-existing``.

Usage (from EnzymeML root)::

    python -m enzymeforge.data.prepare_ec_data --config enzymeforge/configs/enzymeforge_config.yaml
    python -m enzymeforge.data.prepare_ec_data --steps csv,embeddings --backend prot_trans
    python -m enzymeforge.data.prepare_ec_data --skip-existing --device cuda:1
"""

import argparse
import json
import logging
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

# Ensure EnzymeML root is on path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import yaml

logger = logging.getLogger(__name__)

# ── Column name variants found across CLEAN CSV releases ──────────────────
_ID_COLUMNS = ("Entry", "entry", "id", "ID", "UniProt_ID", "uniprot_id")
_EC_COLUMNS = ("EC number", "ec_number", "EC", "ec", "EC_number")
_SEQ_COLUMNS = ("Sequence", "sequence", "seq", "Seq")

# All pipeline steps in execution order
ALL_STEPS = ("csv", "embeddings", "structures", "cofactors", "save")


# ══════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════

def _load_yaml(path):
    """Load a YAML config file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, "r") as fh:
        return yaml.safe_load(fh)


def _save_pickle(obj, path):
    """Persist an object to a pickle file (creates parent dirs)."""
    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved %s", filepath)


def _load_pickle(path):
    """Load a pickle file."""
    filepath = Path(path)
    if not filepath.exists():
        raise FileNotFoundError(f"Pickle not found: {filepath}")
    with open(filepath, "rb") as fh:
        return pickle.load(fh)


def _resolve_column(df_columns, candidates, label):
    """Find the first matching column name from a list of candidates.

    Args:
        df_columns: Iterable of column names (e.g. ``df.columns``).
        candidates: Tuple of possible column name variants.
        label: Human-readable field name for error messages.

    Returns:
        The matched column name string.

    Raises:
        KeyError: If none of the candidates match.
    """
    col_set = set(df_columns)
    for candidate in candidates:
        if candidate in col_set:
            return candidate
    raise KeyError(
        f"Cannot find {label} column. "
        f"Tried {candidates}, available: {sorted(col_set)}"
    )


def _print_ec_distribution(label_map, labels_dict):
    """Log EC class distribution (top 20 + tail summary)."""
    counts = Counter(labels_dict.values())
    total = sum(counts.values())
    logger.info("EC class distribution (%d proteins, %d classes):", total, len(counts))

    # Map int label → EC string for display
    int_to_ec = {v: k for k, v in label_map.items()}

    sorted_counts = sorted(counts.items(), key=lambda x: -x[1])
    for ec_int, count in sorted_counts[:20]:
        ec_str = int_to_ec.get(ec_int, f"class_{ec_int}")
        logger.info("  %-15s %5d  (%.1f%%)", ec_str, count, 100.0 * count / total)

    if len(sorted_counts) > 20:
        remaining = sum(c for _, c in sorted_counts[20:])
        logger.info(
            "  ... +%d more classes with %d proteins total",
            len(sorted_counts) - 20,
            remaining,
        )


# ══════════════════════════════════════════════════════════════════════════
# Step 1 — Read CLEAN CSVs
# ══════════════════════════════════════════════════════════════════════════

def step1_read_clean_csvs(config, clean_dir_override=None, test_sets=None,
                          project_root=None):
    """Read CLEAN CSVs, build EC label map, return structured dicts.

    Args:
        config: Loaded configs.yaml dict (contains data.ec_number paths).
        clean_dir_override: If provided, read CSVs from this directory
            instead of the paths in config.
        test_sets: List of test set names to include (default: all).
            Valid values: ``"new_392"``, ``"price_149"``.
        project_root: Project root for resolving relative paths in config.

    Returns:
        Tuple of (train_sequences, train_labels, test_sequences,
        test_labels, ec_label_map).
    """
    import pandas as pd

    ec_config = config.get("data", {}).get("ec_number", {})
    root = Path(project_root) if project_root else Path(".")

    # Resolve train CSV path
    if clean_dir_override is not None:
        train_csv = Path(clean_dir_override) / "Training_set.csv"
    else:
        raw_path = ec_config.get("train_val_path", "")
        train_csv = Path(raw_path) if Path(raw_path).is_absolute() else root / raw_path

    if not train_csv.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_csv}")

    logger.info("Reading training CSV: %s", train_csv)
    train_df = pd.read_csv(train_csv, sep=None, engine="python")  # auto-detect delimiter
    logger.info("  Loaded %d rows, columns: %s", len(train_df), list(train_df.columns))

    # Resolve column names
    id_col = _resolve_column(train_df.columns, _ID_COLUMNS, "protein ID")
    ec_col = _resolve_column(train_df.columns, _EC_COLUMNS, "EC number")
    seq_col = _resolve_column(train_df.columns, _SEQ_COLUMNS, "sequence")
    logger.info("  Mapped columns: id=%s, ec=%s, seq=%s", id_col, ec_col, seq_col)

    # Resolve test CSV paths
    test_path_config = ec_config.get("test_path", {})
    available_test_sets = {}
    if isinstance(test_path_config, dict):
        available_test_sets = dict(test_path_config)
    elif isinstance(test_path_config, str) and test_path_config:
        available_test_sets = {"default": test_path_config}

    if test_sets is None:
        test_sets = list(available_test_sets.keys())

    test_frames = []
    for name in test_sets:
        if clean_dir_override is not None:
            # Infer filename from set name
            name_to_file = {
                "new_392": "NEW-392.csv",
                "price_149": "Price-149.csv",
            }
            csv_path = Path(clean_dir_override) / name_to_file.get(name, f"{name}.csv")
        else:
            raw_test = available_test_sets.get(name, "")
            csv_path = Path(raw_test) if Path(raw_test).is_absolute() else root / raw_test

        if not csv_path.exists():
            logger.warning("Test set '%s' not found at %s — skipping", name, csv_path)
            continue

        logger.info("Reading test CSV '%s': %s", name, csv_path)
        df = pd.read_csv(csv_path, sep=None, engine="python")
        logger.info("  Loaded %d rows", len(df))
        test_frames.append(df)

    if not test_frames:
        raise FileNotFoundError(
            "No test CSVs found. Check config paths or --clean-dir."
        )

    test_df = pd.concat(test_frames, ignore_index=True)
    logger.info("Combined test set: %d rows", len(test_df))

    # Drop rows with missing values in critical columns
    train_df = train_df.dropna(subset=[id_col, ec_col, seq_col])
    test_df = test_df.dropna(subset=[id_col, ec_col, seq_col])

    # Build unified EC label map (sorted for reproducibility)
    all_ecs = sorted(
        set(train_df[ec_col].astype(str).unique())
        | set(test_df[ec_col].astype(str).unique())
    )
    ec_label_map = {ec: idx for idx, ec in enumerate(all_ecs)}
    logger.info("EC label map: %d unique classes", len(ec_label_map))

    # Build output dicts (vectorized for performance on large DataFrames)
    _train_ids = train_df[id_col].astype(str).str.strip()
    _train_seqs = train_df[seq_col].astype(str).str.strip()
    _train_ecs = train_df[ec_col].astype(str).str.strip().map(ec_label_map)
    train_sequences = dict(zip(_train_ids, _train_seqs))
    train_labels = dict(zip(_train_ids, _train_ecs))

    _test_ids = test_df[id_col].astype(str).str.strip()
    _test_seqs = test_df[seq_col].astype(str).str.strip()
    _test_ecs = test_df[ec_col].astype(str).str.strip().map(ec_label_map)
    test_sequences = dict(zip(_test_ids, _test_seqs))
    test_labels = dict(zip(_test_ids, _test_ecs))

    logger.info("Train: %d proteins, Test: %d proteins", len(train_sequences), len(test_sequences))

    _print_ec_distribution(ec_label_map, {**train_labels, **test_labels})

    return train_sequences, train_labels, test_sequences, test_labels, ec_label_map


# ══════════════════════════════════════════════════════════════════════════
# Step 2 — Generate embeddings
# ══════════════════════════════════════════════════════════════════════════

def step2_generate_embeddings(sequences, config, backend="esm-c", device="cuda:0"):
    """Generate sequence embeddings for a dict of protein sequences.

    Delegates to ``data.generate_embeddings`` for the actual computation.

    Args:
        sequences: ``{protein_id: sequence_str}``.
        config: Loaded configs.yaml dict.
        backend: ``"esm-c"`` or ``"prot_trans"``.
        device: Torch device string.

    Returns:
        ``{protein_id: torch.Tensor [L, D]}``.
    """
    try:
        from enzymeforge.data.generate_embeddings import generate_embeddings
    except ImportError as exc:
        raise ImportError(
            "Cannot import data.generate_embeddings. "
            "Ensure generate_embeddings.py exists in data/ and exposes "
            "generate_embeddings(sequences, backend, config, device, ...)."
        ) from exc

    logger.info(
        "Generating embeddings for %d proteins (backend=%s, device=%s)",
        len(sequences), backend, device,
    )

    # Map backend name to what generate_embeddings expects
    backend_name = "prottrans" if backend == "prot_trans" else backend

    embed_dict = generate_embeddings(
        sequences=sequences,
        backend=backend_name,
        config=config,
        device=device,
    )

    logger.info("Embeddings generated: %d proteins", len(embed_dict))
    if embed_dict:
        sample_key = next(iter(embed_dict))
        sample_tensor = embed_dict[sample_key]
        logger.info(
            "  Sample: %s → shape %s, dtype %s",
            sample_key, list(sample_tensor.shape), sample_tensor.dtype,
        )

    return embed_dict


# ══════════════════════════════════════════════════════════════════════════
# Step 3 — Download structures
# ══════════════════════════════════════════════════════════════════════════

def step3_download_structures(protein_ids, config):
    """Download AlphaFold/PDB structures for a list of protein IDs.

    Delegates to ``data.download_structures`` for the actual I/O.

    Args:
        protein_ids: List of protein identifier strings.
        config: Loaded configs.yaml dict.

    Returns:
        ``{protein_id: (numpy.ndarray [L, 5, 3], pdb_seq_str)}``.
    """
    try:
        from enzymeforge.data.download_structures import download_and_process_structures
    except ImportError as exc:
        raise ImportError(
            "Cannot import data.download_structures. "
            "Ensure download_structures.py exists in data/ and exposes "
            "download_and_process_structures(protein_ids, cache_dir, ...)."
        ) from exc

    logger.info("Downloading structures for %d proteins", len(protein_ids))

    cache_dir = config.get("data", {}).get("structure_cache", "data/pdb_cache")

    struct_dict = download_and_process_structures(
        protein_ids=protein_ids,
        cache_dir=cache_dir,
    )

    logger.info("Structures obtained: %d proteins", len(struct_dict))
    if struct_dict:
        sample_key = next(iter(struct_dict))
        sample_array, sample_seq = struct_dict[sample_key]
        logger.info(
            "  Sample: %s → coords shape %s, pdb_seq length %d",
            sample_key, sample_array.shape, len(sample_seq),
        )

    return struct_dict


# ══════════════════════════════════════════════════════════════════════════
# Step 4 — Extract cofactor features
# ══════════════════════════════════════════════════════════════════════════

def step4_extract_cofactors(struct_dict, protein_ids, config):
    """Extract per-residue cofactor proximity features.

    Delegates to ``data.cofactor_extractor.extract_cofactor_features_batch``.

    Args:
        struct_dict: ``{protein_id: (ndarray [L,5,3], pdb_seq)}``.
        protein_ids: List of protein IDs to process.
        config: Loaded enzymeforge config dict.

    Returns:
        ``{protein_id: torch.Tensor [L, 21]}``.
    """
    from enzymeforge.data.cofactor_extractor import extract_cofactor_features_batch

    cofactor_config = config.get("data", {}).get("cofactor", {})
    cache_dir = cofactor_config.get("cache_dir")

    logger.info(
        "Extracting cofactor features for %d proteins (cache_dir=%s)",
        len(protein_ids), cache_dir,
    )

    cofactor_dict = extract_cofactor_features_batch(
        pdb_ids=protein_ids,
        structure_dict=struct_dict,
        cache_dir=cache_dir,
    )

    logger.info("Cofactor features extracted: %d proteins", len(cofactor_dict))
    return cofactor_dict


# ══════════════════════════════════════════════════════════════════════════
# Step 5 — Save pickles
# ══════════════════════════════════════════════════════════════════════════

def step5_save_pickles(
    train_sequences,
    train_labels,
    test_sequences,
    test_labels,
    ec_label_map,
    train_embeddings,
    test_embeddings,
    train_structures,
    test_structures,
    cofactor_dict,
    ef_config,
    project_root,
):
    """Save all data in the pickle formats expected by data_loader_ec.py.

    Pickle formats::

        data_dict = {protein_id: [sequence_str, ec_label_int]}
        embed_dict = {protein_id: Tensor [L, D]}
        struct_dict = {protein_id: (ndarray [L,5,3], pdb_seq_str)}
        cofactor_dict = {protein_id: Tensor [L, 21]}

    Args:
        train_sequences: ``{pid: seq_str}``
        train_labels: ``{pid: ec_int}``
        test_sequences: ``{pid: seq_str}``
        test_labels: ``{pid: ec_int}``
        ec_label_map: ``{ec_str: int}``
        train_embeddings: ``{pid: Tensor}`` or None
        test_embeddings: ``{pid: Tensor}`` or None
        train_structures: ``{pid: (ndarray, seq)}`` or None
        test_structures: ``{pid: (ndarray, seq)}`` or None
        cofactor_dict: ``{pid: Tensor}`` or None
        ef_config: Loaded enzymeforge config dict.
        project_root: Path to project root.
    """
    ec_paths = ef_config.get("data", {}).get("ec", {})
    root = Path(project_root)

    # ── data dicts (sequence + label) ──
    train_data = {
        pid: [train_sequences[pid], train_labels[pid]]
        for pid in train_sequences
    }
    test_data = {
        pid: [test_sequences[pid], test_labels[pid]]
        for pid in test_sequences
    }

    train_path = root / ec_paths.get("train_val_path", "data/ec/train.pkl")
    test_path = root / ec_paths.get("test_path", "data/ec/test.pkl")

    _save_pickle(train_data, train_path)
    logger.info("  train.pkl: %d proteins", len(train_data))

    _save_pickle(test_data, test_path)
    logger.info("  test.pkl: %d proteins", len(test_data))

    # ── embeddings ──
    if train_embeddings is not None:
        embed_train_path = root / ec_paths.get(
            "train_val_embed_path", "data/ec/train_embeddings.pkl"
        )
        _save_pickle(train_embeddings, embed_train_path)
        logger.info("  train_embeddings.pkl: %d proteins", len(train_embeddings))

    if test_embeddings is not None:
        embed_test_path = root / ec_paths.get(
            "test_embed_path", "data/ec/test_embeddings.pkl"
        )
        _save_pickle(test_embeddings, embed_test_path)
        logger.info("  test_embeddings.pkl: %d proteins", len(test_embeddings))

    # ── structures ──
    if train_structures is not None:
        struct_train_path = root / ec_paths.get(
            "train_val_struct_path", "data/ec/train_structures.pkl"
        )
        _save_pickle(train_structures, struct_train_path)
        logger.info("  train_structures.pkl: %d proteins", len(train_structures))

    if test_structures is not None:
        struct_test_path = root / ec_paths.get(
            "test_struct_path", "data/ec/test_structures.pkl"
        )
        _save_pickle(test_structures, struct_test_path)
        logger.info("  test_structures.pkl: %d proteins", len(test_structures))

    # ── cofactor features (shared train + test) ──
    if cofactor_dict is not None:
        cofactor_path = root / ef_config.get("data", {}).get("cofactor", {}).get(
            "features_path", "data/ec/cofactor_features.pkl"
        )
        _save_pickle(cofactor_dict, cofactor_path)
        logger.info("  cofactor_features.pkl: %d proteins", len(cofactor_dict))

    # ── EC label map (JSON for human readability) ──
    label_map_path = root / "data" / "ec" / "ec_label_map.json"
    label_map_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_map_path, "w") as fh:
        json.dump(ec_label_map, fh, indent=2, sort_keys=True)
    logger.info("  ec_label_map.json: %d classes", len(ec_label_map))

    logger.info("All pickle files saved under %s", root / "data" / "ec")


# ══════════════════════════════════════════════════════════════════════════
# Step 6 — Update config
# ══════════════════════════════════════════════════════════════════════════

def step6_update_config(config_path, num_ec_classes, input_dim):
    """Update enzymeforge_config.yaml with actual dataset dimensions.

    Modifies ``model.num_ec_classes`` and ``sequence_encoder.input_dim``
    in place, preserving other fields.

    Args:
        config_path: Path to enzymeforge_config.yaml.
        num_ec_classes: Number of unique EC classes in the dataset.
        input_dim: Embedding dimension (1152 for ESM-C, 1024 for ProtTrans).
    """
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        logger.warning("Config file not found at %s — skipping update", cfg_path)
        return

    with open(cfg_path, "r") as fh:
        config = yaml.safe_load(fh)

    original_classes = config.get("model", {}).get("num_ec_classes")
    original_dim = config.get("sequence_encoder", {}).get("input_dim")

    if "model" not in config:
        config["model"] = {}
    config["model"]["num_ec_classes"] = num_ec_classes

    if "sequence_encoder" not in config:
        config["sequence_encoder"] = {}
    config["sequence_encoder"]["input_dim"] = input_dim

    with open(cfg_path, "w") as fh:
        yaml.dump(config, fh, default_flow_style=False, sort_keys=False)

    logger.info(
        "Updated %s: num_ec_classes %s → %d, input_dim %s → %d",
        cfg_path, original_classes, num_ec_classes, original_dim, input_dim,
    )


# ══════════════════════════════════════════════════════════════════════════
# Orchestrator
# ══════════════════════════════════════════════════════════════════════════

def _output_exists(ef_config, project_root, step_name):
    """Check whether the output files for a given step already exist."""
    root = Path(project_root)
    ec_paths = ef_config.get("data", {}).get("ec", {})

    checks = {
        "csv": [root / "data" / "ec" / "ec_label_map.json"],
        "embeddings": [
            root / ec_paths.get("train_val_embed_path", "data/ec/train_embeddings.pkl"),
            root / ec_paths.get("test_embed_path", "data/ec/test_embeddings.pkl"),
        ],
        "structures": [
            root / ec_paths.get("train_val_struct_path", "data/ec/train_structures.pkl"),
            root / ec_paths.get("test_struct_path", "data/ec/test_structures.pkl"),
        ],
        "cofactors": [
            root / ef_config.get("data", {}).get("cofactor", {}).get(
                "features_path", "data/ec/cofactor_features.pkl"
            ),
        ],
        "save": [
            root / ec_paths.get("train_val_path", "data/ec/train.pkl"),
            root / ec_paths.get("test_path", "data/ec/test.pkl"),
        ],
    }

    paths = checks.get(step_name, [])
    return all(p.exists() for p in paths)


def run_pipeline(args):
    """Execute the full (or partial) data preparation pipeline.

    Args:
        args: Parsed CLI arguments namespace.
    """
    # ── Load configs ──
    ef_config_path = Path(args.config)
    ef_config = _load_yaml(ef_config_path)

    # For CLEAN CSV paths we need configs.yaml (the original project config)
    project_root = ef_config_path.parent.parent
    base_config_path = project_root / "configs" / "configs.yaml"
    if base_config_path.exists():
        base_config = _load_yaml(base_config_path)
    else:
        logger.warning(
            "Base config not found at %s — will rely on --clean-dir",
            base_config_path,
        )
        base_config = {}

    # Determine which steps to run
    if args.steps == "all":
        steps = list(ALL_STEPS)
    else:
        steps = [s.strip() for s in args.steps.split(",")]
        for s in steps:
            if s not in ALL_STEPS:
                raise ValueError(
                    f"Unknown step '{s}'. Valid steps: {ALL_STEPS}"
                )

    backend = args.backend
    _BACKEND_DIMS = {"esm-c": 1152, "prot_trans": 1024}
    input_dim = _BACKEND_DIMS[backend]

    logger.info("=" * 60)
    logger.info("EnzymeForge Data Preparation Pipeline")
    logger.info("=" * 60)
    logger.info("Config:       %s", ef_config_path)
    logger.info("Backend:      %s (dim=%d)", backend, input_dim)
    logger.info("Device:       %s", args.device)
    logger.info("Steps:        %s", steps)
    logger.info("Skip existing: %s", args.skip_existing)
    logger.info("=" * 60)

    # State variables shared across steps
    train_sequences = None
    train_labels = None
    test_sequences = None
    test_labels = None
    ec_label_map = None
    train_embeddings = None
    test_embeddings = None
    train_structures = None
    test_structures = None
    cofactor_dict = None

    # Intermediate pickle paths for resumability
    intermediate_dir = project_root / "data" / "ec" / ".intermediate"
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: CSV ──
    if "csv" in steps:
        if args.skip_existing and _output_exists(ef_config, project_root, "csv"):
            logger.info("[Step 1/6] CSV — skipped (output exists)")
        else:
            logger.info("[Step 1/6] Reading CLEAN CSVs...")
            (
                train_sequences,
                train_labels,
                test_sequences,
                test_labels,
                ec_label_map,
            ) = step1_read_clean_csvs(
                config=base_config,
                clean_dir_override=args.clean_dir,
                project_root=project_root,
            )

            # Save intermediate state for resumability
            _save_pickle(
                {
                    "train_sequences": train_sequences,
                    "train_labels": train_labels,
                    "test_sequences": test_sequences,
                    "test_labels": test_labels,
                    "ec_label_map": ec_label_map,
                },
                intermediate_dir / "step1_csv.pkl",
            )

    # Load intermediate state if needed by later steps
    if train_sequences is None:
        step1_pkl = intermediate_dir / "step1_csv.pkl"
        if step1_pkl.exists():
            logger.info("Loading intermediate CSV data from %s", step1_pkl)
            step1_data = _load_pickle(step1_pkl)
            train_sequences = step1_data["train_sequences"]
            train_labels = step1_data["train_labels"]
            test_sequences = step1_data["test_sequences"]
            test_labels = step1_data["test_labels"]
            ec_label_map = step1_data["ec_label_map"]
        else:
            logger.error(
                "Step 1 output not found. Run with --steps csv first."
            )
            sys.exit(1)

    all_protein_ids = sorted(set(train_sequences) | set(test_sequences))
    logger.info("Total unique proteins: %d", len(all_protein_ids))

    # ── Step 2: Embeddings ──
    if "embeddings" in steps:
        if args.skip_existing and _output_exists(ef_config, project_root, "embeddings"):
            logger.info("[Step 2/6] Embeddings — skipped (output exists)")
        else:
            logger.info("[Step 2/6] Generating embeddings...")

            all_sequences = {**train_sequences, **test_sequences}
            all_embeddings = step2_generate_embeddings(
                sequences=all_sequences,
                config=base_config,
                backend=backend,
                device=args.device,
            )

            # Split into train/test
            train_embeddings = {
                pid: all_embeddings[pid]
                for pid in train_sequences
                if pid in all_embeddings
            }
            test_embeddings = {
                pid: all_embeddings[pid]
                for pid in test_sequences
                if pid in all_embeddings
            }

            missing = len(all_sequences) - len(all_embeddings)
            if missing > 0:
                logger.warning(
                    "Embeddings missing for %d/%d proteins",
                    missing, len(all_sequences),
                )

            # Validate dimension consistency
            if train_embeddings and test_embeddings:
                train_dim = next(iter(train_embeddings.values())).shape[-1]
                test_dim = next(iter(test_embeddings.values())).shape[-1]
                if train_dim != test_dim:
                    raise ValueError(
                        f"Embedding dimension mismatch: train={train_dim}, test={test_dim}. "
                        "Ensure the same backend is used for both."
                    )

            # Save intermediate
            _save_pickle(train_embeddings, intermediate_dir / "train_embeddings.pkl")
            _save_pickle(test_embeddings, intermediate_dir / "test_embeddings.pkl")

    # Load intermediate embeddings if needed
    if train_embeddings is None:
        train_embed_pkl = intermediate_dir / "train_embeddings.pkl"
        test_embed_pkl = intermediate_dir / "test_embeddings.pkl"
        if train_embed_pkl.exists() and test_embed_pkl.exists():
            logger.info("Loading intermediate embeddings...")
            train_embeddings = _load_pickle(train_embed_pkl)
            test_embeddings = _load_pickle(test_embed_pkl)

    # ── Step 3: Structures ──
    if "structures" in steps:
        if args.skip_existing and _output_exists(ef_config, project_root, "structures"):
            logger.info("[Step 3/6] Structures — skipped (output exists)")
        else:
            logger.info("[Step 3/6] Downloading structures...")

            all_structures = step3_download_structures(
                protein_ids=all_protein_ids,
                config=base_config,
            )

            train_structures = {
                pid: all_structures[pid]
                for pid in train_sequences
                if pid in all_structures
            }
            test_structures = {
                pid: all_structures[pid]
                for pid in test_sequences
                if pid in all_structures
            }

            missing = len(all_protein_ids) - len(all_structures)
            if missing > 0:
                logger.warning(
                    "Structures missing for %d/%d proteins",
                    missing, len(all_protein_ids),
                )

            # Save intermediate
            _save_pickle(train_structures, intermediate_dir / "train_structures.pkl")
            _save_pickle(test_structures, intermediate_dir / "test_structures.pkl")

    # Load intermediate structures if needed
    if train_structures is None:
        train_struct_pkl = intermediate_dir / "train_structures.pkl"
        test_struct_pkl = intermediate_dir / "test_structures.pkl"
        if train_struct_pkl.exists() and test_struct_pkl.exists():
            logger.info("Loading intermediate structures...")
            train_structures = _load_pickle(train_struct_pkl)
            test_structures = _load_pickle(test_struct_pkl)

    # ── Step 4: Cofactors ──
    if "cofactors" in steps:
        if args.skip_existing and _output_exists(ef_config, project_root, "cofactors"):
            logger.info("[Step 4/6] Cofactors — skipped (output exists)")
        else:
            logger.info("[Step 4/6] Extracting cofactor features...")

            if train_structures is None or test_structures is None:
                logger.error(
                    "Structures not available. Run with --steps structures first."
                )
                sys.exit(1)

            all_structures = {**train_structures, **test_structures}
            cofactor_dict = step4_extract_cofactors(
                struct_dict=all_structures,
                protein_ids=all_protein_ids,
                config=ef_config,
            )

            _save_pickle(cofactor_dict, intermediate_dir / "cofactor_features.pkl")

    # Load intermediate cofactors if needed
    if cofactor_dict is None:
        cofactor_pkl = intermediate_dir / "cofactor_features.pkl"
        if cofactor_pkl.exists():
            logger.info("Loading intermediate cofactor features...")
            cofactor_dict = _load_pickle(cofactor_pkl)

    # ── Step 5: Save final pickles ──
    if "save" in steps:
        logger.info("[Step 5/6] Saving final pickle files...")

        step5_save_pickles(
            train_sequences=train_sequences,
            train_labels=train_labels,
            test_sequences=test_sequences,
            test_labels=test_labels,
            ec_label_map=ec_label_map,
            train_embeddings=train_embeddings,
            test_embeddings=test_embeddings,
            train_structures=train_structures,
            test_structures=test_structures,
            cofactor_dict=cofactor_dict,
            ef_config=ef_config,
            project_root=project_root,
        )

    # ── Step 6: Update config (runs with "save" step or "all") ──
    if "save" in steps:
        logger.info("[Step 6/6] Updating config with dataset dimensions...")
        step6_update_config(
            config_path=str(ef_config_path),
            num_ec_classes=len(ec_label_map),
            input_dim=input_dim,
        )
    else:
        logger.info("[Step 6/6] Config update — skipped (not in selected steps)")

    # ── Summary ──
    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("  EC classes:      %d", len(ec_label_map))
    logger.info("  Train proteins:  %d", len(train_sequences))
    logger.info("  Test proteins:   %d", len(test_sequences))
    if train_embeddings is not None:
        logger.info("  Train embeddings: %d", len(train_embeddings))
    if test_embeddings is not None:
        logger.info("  Test embeddings:  %d", len(test_embeddings))
    if train_structures is not None:
        logger.info("  Train structures: %d", len(train_structures))
    if test_structures is not None:
        logger.info("  Test structures:  %d", len(test_structures))
    if cofactor_dict is not None:
        logger.info("  Cofactor features: %d", len(cofactor_dict))
    logger.info("=" * 60)


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════

def parse_args(argv=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="EnzymeForge EC data preparation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m data.prepare_ec_data\n"
            "  python -m data.prepare_ec_data --steps csv,save\n"
            "  python -m data.prepare_ec_data --backend prot_trans --skip-existing\n"
        ),
    )
    parser.add_argument(
        "--config",
        default="configs/enzymeforge_config.yaml",
        help="Path to enzymeforge_config.yaml (default: %(default)s)",
    )
    parser.add_argument(
        "--clean-dir",
        default=None,
        help="Override directory containing CLEAN CSV files",
    )
    parser.add_argument(
        "--steps",
        default="all",
        help=(
            "Comma-separated steps to run: csv,embeddings,structures,"
            "cofactors,save  (default: all)"
        ),
    )
    parser.add_argument(
        "--backend",
        default="esm-c",
        choices=["esm-c", "prot_trans"],
        help="Sequence embedding backend (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device for embedding generation (default: %(default)s)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip steps whose output files already exist",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args = parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()
