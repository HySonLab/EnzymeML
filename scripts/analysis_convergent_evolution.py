"""Convergent evolution case study analysis for the v2 paper (§6.2).

Identifies enzymes with the same EC number but different sequences/folds
— convergent evolution cases. These are the strongest evidence that
ForgeAS learns catalytic mechanism rather than global fold.

The script:
1. Finds EC classes with high within-class sequence diversity
2. Computes pairwise sequence identity and ForgeAS embedding similarity
3. Selects representative convergent pairs (low seq id, high ForgeAS sim)
4. Produces figures and a JSON summary for the paper

Usage:
    python scripts/analysis_convergent_evolution.py \
        --output-dir reports/convergent_evolution/

    # Analyze a specific EC class:
    python scripts/analysis_convergent_evolution.py \
        --ec-filter 2.7.11.1 --max-proteins 100
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

REPORT_DIR = PROJECT_ROOT / "reports" / "convergent_evolution"


# ---------------------------------------------------------------------------
# Sequence identity
# ---------------------------------------------------------------------------

def pairwise_sequence_identity(seq_a: str, seq_b: str) -> float:
    """Compute fractional identity between two sequences (global alignment-free).

    Uses the shorter sequence length as denominator. For a quick screen
    this is sufficient; full Needleman-Wunsch alignment is not needed
    because we're looking for LOW identity pairs.
    """
    min_len = min(len(seq_a), len(seq_b))
    if min_len == 0:
        return 0.0
    matches = sum(a == b for a, b in zip(seq_a[:min_len], seq_b[:min_len]))
    return matches / min_len


def compute_pairwise_identity_matrix(
    sequences: list[str], *, max_pairs: int = 50000
) -> np.ndarray:
    """Compute pairwise sequence identity for a list of sequences.

    Returns an NxN matrix. For large N, subsamples to keep runtime bounded.
    """
    n = len(sequences)
    mat = np.eye(n, dtype=np.float32)

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))

    if len(pairs) > max_pairs:
        rng = np.random.RandomState(42)
        indices = rng.choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[idx] for idx in indices]

    for i, j in pairs:
        sid = pairwise_sequence_identity(sequences[i], sequences[j])
        mat[i, j] = sid
        mat[j, i] = sid

    return mat


# ---------------------------------------------------------------------------
# ForgeAS embedding similarity
# ---------------------------------------------------------------------------

def load_forgeas_embedding(
    uniprot_id: str, cache_dir: Path
) -> np.ndarray | None:
    """Load the 128-d ForgeAS embedding (cols 2:130) and mean-pool to a protein-level vector."""
    path = cache_dir / f"{uniprot_id}.pt"
    if not path.exists():
        return None
    feat = torch.load(path, map_location="cpu", weights_only=True)
    # Columns 2:130 are the unit-norm active-site embeddings
    embed = feat[:, 2:].numpy()  # [L, 128]
    # Mean-pool to protein-level
    pooled = embed.mean(axis=0)
    norm = np.linalg.norm(pooled)
    if norm > 1e-8:
        pooled = pooled / norm
    return pooled


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Structural diversity (CA-based)
# ---------------------------------------------------------------------------

def compute_radius_of_gyration(coords: torch.Tensor) -> float:
    """Radius of gyration from CA coordinates [L, 5, 3]."""
    ca = coords[:, 1, :]  # CA atom is index 1
    center = ca.mean(dim=0)
    diffs = ca - center
    rg = float(torch.sqrt((diffs ** 2).sum(dim=-1).mean()).item())
    return rg


def compute_contact_map(coords: torch.Tensor, threshold: float = 8.0) -> np.ndarray:
    """Binary contact map from CA coordinates at a given distance threshold."""
    ca = coords[:, 1, :].numpy()  # [L, 3]
    dists = np.sqrt(((ca[:, None, :] - ca[None, :, :]) ** 2).sum(axis=-1))
    return (dists < threshold).astype(np.float32)


def contact_map_similarity(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Jaccard similarity between two contact maps (resized to min length)."""
    min_len = min(map_a.shape[0], map_b.shape[0])
    a = map_a[:min_len, :min_len].flatten()
    b = map_b[:min_len, :min_len].flatten()
    intersection = float((a * b).sum())
    union = float(((a + b) > 0).sum())
    if union < 1:
        return 0.0
    return intersection / union


# ---------------------------------------------------------------------------
# EC class screening
# ---------------------------------------------------------------------------

def screen_ec_classes(
    records: list[dict],
    structures: dict,
    *,
    min_members: int = 10,
    max_members: int = 200,
    forgeas_cache_dir: Path | None = None,
) -> list[dict]:
    """Screen EC classes for structural diversity — convergent evolution candidates.

    Returns a sorted list of EC classes with diversity metrics.
    """
    # Group records by EC
    ec_groups: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        ec = rec.get("ec", "")
        uid = rec.get("entry", "")
        if uid in structures and ec:
            ec_groups[ec].append(rec)

    results = []
    for ec, members in sorted(ec_groups.items()):
        if len(members) < min_members:
            continue

        # Subsample if too large
        if len(members) > max_members:
            rng = np.random.RandomState(hash(ec) % (2**31))
            indices = rng.choice(len(members), max_members, replace=False)
            members = [members[i] for i in indices]

        # Compute sequence diversity
        sequences = [m["sequence"] for m in members if "sequence" in m]
        if len(sequences) < min_members:
            continue

        # Sample pairwise identities
        n_pairs = min(len(sequences) * (len(sequences) - 1) // 2, 500)
        rng = np.random.RandomState(hash(ec) % (2**31))
        pair_ids = []
        for _ in range(n_pairs):
            i, j = rng.randint(0, len(sequences), 2)
            if i != j:
                pair_ids.append(pairwise_sequence_identity(sequences[i], sequences[j]))

        if not pair_ids:
            continue

        mean_id = float(np.mean(pair_ids))
        min_id = float(np.min(pair_ids))
        std_id = float(np.std(pair_ids))

        # Compute structural diversity via radius of gyration spread
        rg_values = []
        for m in members:
            uid = m["entry"]
            if uid in structures:
                struct_entry = structures[uid]
                coords = struct_entry[0] if isinstance(struct_entry, tuple) else struct_entry
                if not torch.is_tensor(coords):
                    coords = torch.as_tensor(coords, dtype=torch.float32)
                rg_values.append(compute_radius_of_gyration(coords))

        rg_std = float(np.std(rg_values)) if len(rg_values) > 1 else 0.0

        # ForgeAS coverage
        forgeas_count = 0
        if forgeas_cache_dir:
            forgeas_count = sum(
                1 for m in members
                if (forgeas_cache_dir / f"{m['entry']}.pt").exists()
            )

        # Length diversity
        lengths = [len(m.get("sequence", "")) for m in members]
        length_cv = float(np.std(lengths) / max(np.mean(lengths), 1))

        # Convergent evolution score: high diversity = low mean identity + high Rg spread
        convergence_score = (1.0 - mean_id) * (1.0 + rg_std) * (1.0 + length_cv)

        results.append({
            "ec": ec,
            "ec_l1": ec.split(".")[0],
            "num_members": len(members),
            "mean_seq_identity": round(mean_id, 4),
            "min_seq_identity": round(min_id, 4),
            "std_seq_identity": round(std_id, 4),
            "mean_rg": round(float(np.mean(rg_values)), 2) if rg_values else 0,
            "std_rg": round(rg_std, 2),
            "length_cv": round(length_cv, 3),
            "forgeas_count": forgeas_count,
            "convergence_score": round(convergence_score, 4),
        })

    results.sort(key=lambda x: x["convergence_score"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Detailed pair analysis
# ---------------------------------------------------------------------------

def find_convergent_pairs(
    ec: str,
    records: list[dict],
    structures: dict,
    forgeas_cache_dir: Path,
    *,
    max_proteins: int = 50,
    seq_id_threshold: float = 0.3,
    top_k_pairs: int = 10,
) -> list[dict]:
    """Find the top convergent pairs within an EC class.

    A convergent pair has low sequence identity but high ForgeAS similarity.
    """
    # Filter to proteins in this EC with ForgeAS features
    members = [
        r for r in records
        if r.get("ec") == ec
        and r["entry"] in structures
        and (forgeas_cache_dir / f"{r['entry']}.pt").exists()
    ]

    if len(members) > max_proteins:
        rng = np.random.RandomState(hash(ec) % (2**31))
        indices = rng.choice(len(members), max_proteins, replace=False)
        members = [members[i] for i in indices]

    if len(members) < 2:
        return []

    # Load ForgeAS embeddings
    embeddings = {}
    for m in members:
        emb = load_forgeas_embedding(m["entry"], forgeas_cache_dir)
        if emb is not None:
            embeddings[m["entry"]] = emb

    # Find all low-identity pairs and rank by ForgeAS similarity
    pairs = []
    for i in range(len(members)):
        uid_a = members[i]["entry"]
        seq_a = members[i].get("sequence", "")
        if uid_a not in embeddings:
            continue

        for j in range(i + 1, len(members)):
            uid_b = members[j]["entry"]
            seq_b = members[j].get("sequence", "")
            if uid_b not in embeddings:
                continue

            seq_id = pairwise_sequence_identity(seq_a, seq_b)
            if seq_id > seq_id_threshold:
                continue

            forgeas_sim = cosine_similarity(embeddings[uid_a], embeddings[uid_b])

            # Structural comparison
            struct_a = structures[uid_a]
            struct_b = structures[uid_b]
            coords_a = struct_a[0] if isinstance(struct_a, tuple) else struct_a
            coords_b = struct_b[0] if isinstance(struct_b, tuple) else struct_b
            if not torch.is_tensor(coords_a):
                coords_a = torch.as_tensor(coords_a, dtype=torch.float32)
            if not torch.is_tensor(coords_b):
                coords_b = torch.as_tensor(coords_b, dtype=torch.float32)

            rg_a = compute_radius_of_gyration(coords_a)
            rg_b = compute_radius_of_gyration(coords_b)

            pairs.append({
                "protein_a": uid_a,
                "protein_b": uid_b,
                "ec": ec,
                "seq_identity": round(seq_id, 4),
                "forgeas_similarity": round(forgeas_sim, 4),
                "length_a": len(seq_a),
                "length_b": len(seq_b),
                "rg_a": round(rg_a, 2),
                "rg_b": round(rg_b, 2),
                "rg_diff": round(abs(rg_a - rg_b), 2),
            })

    # Sort by ForgeAS similarity (highest = best convergent evolution evidence)
    pairs.sort(key=lambda x: x["forgeas_similarity"], reverse=True)
    return pairs[:top_k_pairs]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_convergence_scatter(
    pairs: list[dict],
    output_path: Path,
    *,
    ec: str = "",
) -> None:
    """Scatter plot of sequence identity vs ForgeAS similarity."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping scatter plot")
        return

    if not pairs:
        return

    seq_ids = [p["seq_identity"] for p in pairs]
    forgeas_sims = [p["forgeas_similarity"] for p in pairs]

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(seq_ids, forgeas_sims, alpha=0.6, c=forgeas_sims,
                    cmap="RdYlGn", edgecolors="gray", linewidth=0.5)
    ax.set_xlabel("Pairwise Sequence Identity")
    ax.set_ylabel("ForgeAS Embedding Cosine Similarity")
    ax.set_title(f"Convergent Evolution — EC {ec}\n"
                 f"({len(pairs)} pairs with seq identity < 0.3)")
    fig.colorbar(sc, ax=ax, label="ForgeAS Similarity")

    # Annotate top 3
    for pair in pairs[:3]:
        ax.annotate(
            f"{pair['protein_a']}\nvs {pair['protein_b']}",
            (pair["seq_identity"], pair["forgeas_similarity"]),
            fontsize=7, alpha=0.8,
            xytext=(5, 5), textcoords="offset points",
        )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote convergence scatter: %s", output_path)


def plot_ec_screening(
    ec_stats: list[dict],
    output_path: Path,
    *,
    top_n: int = 20,
) -> None:
    """Bar chart of top EC classes by convergence score."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping bar chart")
        return

    stats = ec_stats[:top_n]
    if not stats:
        return

    labels = [s["ec"] for s in stats]
    scores = [s["convergence_score"] for s in stats]
    mean_ids = [s["mean_seq_identity"] for s in stats]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Convergence score
    ax1.barh(range(len(labels)), scores, color="#3498db")
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_xlabel("Convergence Score")
    ax1.set_title("Top EC Classes by Structural Diversity")
    ax1.invert_yaxis()

    # Mean sequence identity
    ax2.barh(range(len(labels)), mean_ids, color="#e67e22")
    ax2.set_yticks(range(len(labels)))
    ax2.set_yticklabels(labels, fontsize=8)
    ax2.set_xlabel("Mean Pairwise Sequence Identity")
    ax2.set_title("Intra-EC Sequence Diversity")
    ax2.invert_yaxis()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Wrote EC screening plot: %s", output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convergent evolution case study for the v2 paper.",
    )
    parser.add_argument("--clean-records-pkl", type=Path,
                        default=PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl")
    parser.add_argument("--structures-pkl", type=Path,
                        default=PROJECT_ROOT / "data/enzymeforge/processed/all_structures.pkl")
    parser.add_argument("--forgeas-cache-dir", type=Path,
                        default=PROJECT_ROOT / "data/generated/forgeas_features")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--ec-filter", type=str, default=None,
                        help="Analyze only this EC class (e.g. 2.7.11.1).")
    parser.add_argument("--min-members", type=int, default=10,
                        help="Minimum members for EC class screening.")
    parser.add_argument("--max-proteins", type=int, default=100,
                        help="Max proteins per EC for detailed pair analysis.")
    parser.add_argument("--top-ec-classes", type=int, default=5,
                        help="Number of top EC classes to analyze in detail.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    output_dir = args.output_dir or REPORT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading clean records: %s", args.clean_records_pkl)
    with open(args.clean_records_pkl, "rb") as fh:
        records = pickle.load(fh)
    logger.info("Loaded %d records", len(records))

    logger.info("Loading structures: %s", args.structures_pkl)
    with open(args.structures_pkl, "rb") as fh:
        structures = pickle.load(fh)
    logger.info("Loaded %d structures", len(structures))

    if args.ec_filter:
        # Analyze only the specified EC class
        ec_classes_to_analyze = [args.ec_filter]
        logger.info("Filtering to EC class: %s", args.ec_filter)
    else:
        # Screen all EC classes for convergent evolution candidates
        logger.info("Screening EC classes for structural diversity...")
        ec_stats = screen_ec_classes(
            records, structures,
            min_members=args.min_members,
            forgeas_cache_dir=args.forgeas_cache_dir,
        )

        # Write screening results
        screening_path = output_dir / "ec_screening.json"
        with open(screening_path, "w") as fh:
            json.dump(ec_stats[:50], fh, indent=2)
        logger.info("Wrote EC screening results: %s", screening_path)

        # Plot screening
        plot_ec_screening(ec_stats, output_dir / "ec_screening.png")

        # Log top candidates
        logger.info("Top %d convergent evolution candidates:", args.top_ec_classes)
        for s in ec_stats[:args.top_ec_classes]:
            logger.info(
                "  EC %s: %d members, mean_id=%.3f, Rg_std=%.1f, score=%.3f",
                s["ec"], s["num_members"], s["mean_seq_identity"],
                s["std_rg"], s["convergence_score"],
            )

        ec_classes_to_analyze = [s["ec"] for s in ec_stats[:args.top_ec_classes]]

    # Detailed pair analysis for selected EC classes
    all_case_studies = []
    for ec in ec_classes_to_analyze:
        logger.info("=== Analyzing EC %s ===", ec)

        pairs = find_convergent_pairs(
            ec, records, structures, args.forgeas_cache_dir,
            max_proteins=args.max_proteins,
        )

        if not pairs:
            logger.warning("No convergent pairs found for EC %s", ec)
            continue

        logger.info("Found %d convergent pairs for EC %s", len(pairs), ec)
        for p in pairs[:3]:
            logger.info(
                "  %s vs %s: seq_id=%.3f, forgeas_sim=%.3f, "
                "lengths=%d/%d, Rg=%.1f/%.1f",
                p["protein_a"], p["protein_b"],
                p["seq_identity"], p["forgeas_similarity"],
                p["length_a"], p["length_b"],
                p["rg_a"], p["rg_b"],
            )

        # Plot scatter
        ec_safe = ec.replace(".", "_")
        plot_convergence_scatter(pairs, output_dir / f"scatter_{ec_safe}.png", ec=ec)

        # Save pairs
        pairs_path = output_dir / f"pairs_{ec_safe}.json"
        with open(pairs_path, "w") as fh:
            json.dump(pairs, fh, indent=2)

        # Select best case study pair
        if pairs:
            best = pairs[0]
            all_case_studies.append({
                "ec": ec,
                "best_pair": best,
                "num_pairs_found": len(pairs),
            })

    # Write overall summary
    summary = {
        "num_ec_classes_screened": len(ec_classes_to_analyze),
        "case_studies": all_case_studies,
    }
    summary_path = output_dir / "convergent_evolution_summary.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Wrote summary: %s", summary_path)

    # Print paper-ready summary
    if all_case_studies:
        logger.info("\n=== Paper Case Studies ===")
        for cs in all_case_studies:
            p = cs["best_pair"]
            logger.info(
                "EC %s: %s vs %s — seq identity %.1f%%, "
                "ForgeAS similarity %.3f",
                cs["ec"], p["protein_a"], p["protein_b"],
                p["seq_identity"] * 100, p["forgeas_similarity"],
            )

    logger.info("Done. Results in %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
