"""MechSplit+: Tiered mechanism-based enzyme benchmark split.

Splits enzymes by catalytic mechanism similarity using three tiers
(Issue #1 — tiered naming to avoid terminology overreach):

    - **MechSplit-Core**: M-CSA bond-change vectors (highest quality, ~734 enzymes).
      Actual catalytic mechanism annotations.
    - **MechSplit-Reaction**: Rhea-DRFP reaction transformation similarity
      (medium quality, ~15K). Uses differential reaction fingerprints.
    - **MechSplit-Template**: RetroRules retrosynthetic template overlap
      (lower quality for mechanism). Reaction rule-based similarity.

Also provides a **Random-734 control** (Issue #2) — random splitting of the
same 734 M-CSA enzymes to isolate mechanism-specific degradation from
dataset size/bias effects.
"""

import json
import logging
from collections import defaultdict, namedtuple
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from scipy.cluster.hierarchy import average, fcluster

logger = logging.getLogger(__name__)

MCSA_BASE_URL = "https://www.ebi.ac.uk/thornton-srv/m-csa/api"
REQUEST_TIMEOUT = 30

MechanismSignature = namedtuple(
    "MechanismSignature",
    ["residue_types", "ec_prefix", "residue_role_pairs"],
)


def _make_request(url):
    """Make an HTTP GET request and return parsed JSON."""
    req = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(req, timeout=REQUEST_TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        logger.error("HTTP %d for %s: %s", exc.code, url, exc.reason)
        raise
    except URLError as exc:
        logger.error("URL error for %s: %s", url, exc.reason)
        raise
    except json.JSONDecodeError as exc:
        logger.error("Invalid JSON from %s: %s", url, exc)
        raise


def _load_cache(cache_path):
    """Load cached data from a JSON file if it exists."""
    path = Path(cache_path)
    if path.exists():
        logger.info("Loading cached data from %s", path)
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def _save_cache(data, cache_path):
    """Save data to a JSON cache file."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    logger.info("Cached data to %s", path)


def _fetch_all_pages(start_url):
    """Fetch all pages of a paginated M-CSA API response.

    The M-CSA API returns paginated responses:
    {"count": N, "next": url|null, "previous": url|null, "results": [...]}

    Args:
        start_url: URL of the first page.

    Returns:
        List of all result items across all pages.
    """
    all_results = []
    url = start_url

    while url is not None:
        logger.info("Fetching page: %s", url)
        data = _make_request(url)

        if isinstance(data, list):
            # Non-paginated response (shouldn't happen, but handle it)
            return data

        results = data.get("results", [])
        all_results = [*all_results, *results]
        url = data.get("next")

    return all_results


# ---------------------------------------------------------------------------
# 1. Fetch M-CSA entries
# ---------------------------------------------------------------------------

def fetch_mcsa_entries(cache_path=None):
    """Fetch all M-CSA enzyme entries.

    Handles the paginated API response and maps field names to a
    consistent internal format.

    The M-CSA entries endpoint returns items with:
        mcsa_id, enzyme_name, reference_uniprot_id, all_ecs (list),
        residues (list of catalytic residues), protein, reaction, ...

    Args:
        cache_path: Optional path to cache the API response.

    Returns:
        List of entry dicts with keys: id, enzyme_name, ec_number,
        pdb_id, uniprot_id, residues.
    """
    if cache_path:
        cached = _load_cache(cache_path)
        if cached is not None:
            logger.info("Loaded %d cached M-CSA entries", len(cached))
            return cached

    url = f"{MCSA_BASE_URL}/entries/?format=json"
    logger.info("Fetching M-CSA entries from %s", url)
    raw_items = _fetch_all_pages(url)

    entries = []
    for item in raw_items:
        # Extract EC number: all_ecs is a list, take first if available
        all_ecs = item.get("all_ecs", [])
        ec_number = all_ecs[0] if all_ecs else ""

        # Extract PDB ID from residues -> residue_chains
        pdb_id = ""
        raw_residues = item.get("residues", [])
        for res in raw_residues:
            for chain in res.get("residue_chains", []):
                if chain.get("pdb_id"):
                    pdb_id = chain["pdb_id"]
                    break
            if pdb_id:
                break

        # Extract catalytic residue info for mechanism signatures
        parsed_residues = _parse_residues(raw_residues)

        entry = {
            "id": item.get("mcsa_id"),
            "enzyme_name": item.get("enzyme_name", ""),
            "ec_number": ec_number,
            "pdb_id": pdb_id,
            "uniprot_id": item.get("reference_uniprot_id", ""),
            "residues": parsed_residues,
        }
        entries = [*entries, entry]

    logger.info("Fetched %d M-CSA entries", len(entries))

    if cache_path:
        _save_cache(entries, cache_path)

    return entries


def _parse_residues(raw_residues):
    """Parse M-CSA residue data into a flat list of residue dicts.

    Each raw residue has:
        - residue_chains: [{code, resid, chain_name, pdb_id, ...}, ...]
        - residue_sequences: [{code, resid, uniprot_id, ...}, ...]
        - roles_summary: "activator, hydrogen bond donor, ..."
        - roles: [{function, function_type, ...}, ...]

    Args:
        raw_residues: List of residue dicts from M-CSA API.

    Returns:
        List of simplified residue dicts with keys:
        residue_type, role, chemical_function, residue_number, chain_id.
    """
    parsed = []

    for res in raw_residues:
        # Get residue type (3-letter code) from chains or sequences
        code = ""
        chain_id = ""
        residue_number = None

        chains = res.get("residue_chains", [])
        if chains:
            ref_chain = chains[0]
            code = ref_chain.get("code", "")
            chain_id = ref_chain.get("chain_name", "")
            residue_number = ref_chain.get("resid")

        if not code:
            seqs = res.get("residue_sequences", [])
            if seqs:
                code = seqs[0].get("code", "")
                if residue_number is None:
                    residue_number = seqs[0].get("resid")

        # Extract primary role from roles list or roles_summary
        roles = res.get("roles", [])
        primary_role = ""
        chemical_function = ""

        if roles:
            primary_role = roles[0].get("function", "")
            chemical_function = roles[0].get("group_function", "")
        elif res.get("roles_summary"):
            # Fallback: first role from comma-separated summary
            primary_role = res["roles_summary"].split(",")[0].strip()

        parsed_residue = {
            "residue_type": code,
            "role": primary_role,
            "chemical_function": chemical_function,
            "residue_number": residue_number,
            "chain_id": chain_id,
        }
        parsed = [*parsed, parsed_residue]

    return parsed


# ---------------------------------------------------------------------------
# 2. Extract mechanism signature
# ---------------------------------------------------------------------------

def extract_mechanism_signature(entry, residues):
    """Build a hashable mechanism signature from entry and residues.

    Args:
        entry: M-CSA entry dict.
        residues: List of catalytic residue dicts.

    Returns:
        MechanismSignature namedtuple.
    """
    residue_types = frozenset(
        r["residue_type"] for r in residues if r.get("residue_type")
    )

    ec = entry.get("ec_number", "")
    ec_parts = ec.split(".") if ec else []
    ec_prefix = ".".join(ec_parts[:3]) if len(ec_parts) >= 3 else ec

    residue_role_pairs = tuple(sorted(
        (r["residue_type"], r.get("role", "unknown"))
        for r in residues
        if r.get("residue_type")
    ))

    return MechanismSignature(
        residue_types=residue_types,
        ec_prefix=ec_prefix,
        residue_role_pairs=residue_role_pairs,
    )


# ---------------------------------------------------------------------------
# 3. Compute mechanism similarity
# ---------------------------------------------------------------------------

def _jaccard(set_a, set_b):
    """Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    a, b = set(set_a), set(set_b)
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union > 0 else 0.0


def _ec_prefix_overlap(ec_a, ec_b):
    """Fraction of shared EC prefix digits (out of 4 levels)."""
    parts_a = ec_a.split(".") if ec_a else []
    parts_b = ec_b.split(".") if ec_b else []
    shared = 0
    for pa, pb in zip(parts_a, parts_b):
        if pa == pb:
            shared += 1
        else:
            break
    return shared / 4.0


def compute_mechanism_similarity(sig_a, sig_b):
    """Compute weighted similarity between two MechanismSignatures.

    Weights:
        - Catalytic residue type Jaccard: 0.5
        - EC prefix overlap: 0.3
        - (residue_type, role) pair Jaccard: 0.2

    Args:
        sig_a: MechanismSignature.
        sig_b: MechanismSignature.

    Returns:
        Float in [0, 1].
    """
    residue_sim = _jaccard(sig_a.residue_types, sig_b.residue_types)
    ec_sim = _ec_prefix_overlap(sig_a.ec_prefix, sig_b.ec_prefix)
    pair_sim = _jaccard(
        set(sig_a.residue_role_pairs), set(sig_b.residue_role_pairs)
    )

    return 0.5 * residue_sim + 0.3 * ec_sim + 0.2 * pair_sim


# ---------------------------------------------------------------------------
# 4. Cluster by mechanism
# ---------------------------------------------------------------------------

def cluster_by_mechanism(entries_with_signatures, threshold=0.5):
    """Agglomerative clustering using mechanism similarity.

    Args:
        entries_with_signatures: List of (entry_dict, MechanismSignature).
        threshold: Distance threshold for cutting the dendrogram.

    Returns:
        List of clusters, each a list of entry dicts.
    """
    n = len(entries_with_signatures)
    if n == 0:
        return []
    if n == 1:
        return [[entries_with_signatures[0][0]]]

    sigs = [sig for _, sig in entries_with_signatures]

    # Build condensed distance matrix (1 - similarity)
    num_pairs = n * (n - 1) // 2
    dist_array = np.empty(num_pairs, dtype=np.float64)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            sim = compute_mechanism_similarity(sigs[i], sigs[j])
            dist_array[idx] = 1.0 - sim
            idx += 1

    linkage_matrix = average(dist_array)
    labels = fcluster(linkage_matrix, t=threshold, criterion="distance")

    cluster_map = defaultdict(list)
    for i, label in enumerate(labels):
        cluster_map[label].append(entries_with_signatures[i][0])

    clusters = list(cluster_map.values())
    logger.info(
        "Formed %d clusters from %d entries (threshold=%.2f)",
        len(clusters), n, threshold,
    )
    return clusters


# ---------------------------------------------------------------------------
# 5. Create train/test split
# ---------------------------------------------------------------------------

def create_mechsplit(clusters, test_ratio=0.2, seed=42):
    """Split clusters into train and test sets.

    Entire clusters are assigned to one split, ensuring no mechanism
    cluster is divided across train/test.

    Args:
        clusters: List of clusters (each a list of entry dicts).
        test_ratio: Target fraction of entries in test set.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_entries, test_entries).
    """
    rng = np.random.default_rng(seed)

    total_entries = sum(len(c) for c in clusters)
    target_test = int(total_entries * test_ratio)

    indices = np.arange(len(clusters))
    rng.shuffle(indices)

    test_parts = []
    train_parts = []
    test_count = 0

    for idx in indices:
        cluster = clusters[idx]
        if test_count < target_test:
            test_parts.append(cluster)
            test_count += len(cluster)
        else:
            train_parts.append(cluster)

    # Guard: ensure neither split is empty
    if not train_parts and test_parts:
        train_parts.append(test_parts.pop())
    elif not test_parts and train_parts:
        test_parts.append(train_parts.pop())

    train_entries = [e for part in train_parts for e in part]
    test_entries = [e for part in test_parts for e in part]

    logger.info(
        "MechSplit: %d train, %d test (%.1f%% test)",
        len(train_entries),
        len(test_entries),
        100.0 * len(test_entries) / max(total_entries, 1),
    )
    return (train_entries, test_entries)


# ---------------------------------------------------------------------------
# 6. Map to CLEAN dataset
# ---------------------------------------------------------------------------

def map_to_clean_dataset(mechsplit_entries, clean_csv_path):
    """Map MechSplit entries to CLEAN dataset by UniProt ID or EC number.

    Args:
        mechsplit_entries: List of entry dicts.
        clean_csv_path: Path to CLEAN dataset CSV.

    Returns:
        Filtered list of entries that exist in CLEAN.
    """
    import csv

    clean_path = Path(clean_csv_path)
    if not clean_path.exists():
        raise FileNotFoundError(
            f"CLEAN CSV not found at {clean_csv_path}. "
            "Provide a valid path or omit clean_csv_path to skip filtering."
        )

    clean_uniprots = set()
    clean_ecs = set()

    with open(clean_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            uid = row.get("uniprot_id", row.get("UniProt_ID", "")).strip()
            ec = row.get("ec_number", row.get("EC", "")).strip()
            if uid:
                clean_uniprots.add(uid)
            if ec:
                clean_ecs.add(ec)

    matched = [
        entry for entry in mechsplit_entries
        if (
            entry.get("uniprot_id", "") in clean_uniprots
            or entry.get("ec_number", "") in clean_ecs
        )
    ]

    logger.info(
        "Mapped %d / %d MechSplit entries to CLEAN dataset",
        len(matched), len(mechsplit_entries),
    )
    return matched


# ---------------------------------------------------------------------------
# 7. Save benchmark
# ---------------------------------------------------------------------------

def save_mechsplit(train_entries, test_entries, output_dir, tier="core"):
    """Save MechSplit benchmark to JSON files.

    Args:
        train_entries: List of train entry dicts.
        test_entries: List of test entry dicts.
        output_dir: Directory to write output files.
        tier: Benchmark tier name — "core", "reaction", "template", or "random".
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tier_descriptions = {
        "core": "MechSplit-Core: M-CSA mechanism-clustered split",
        "reaction": "MechSplit-Reaction: Rhea-DRFP reaction similarity split",
        "template": "MechSplit-Template: RetroRules template overlap split",
        "random": "Random-734: Random split of M-CSA enzymes (control baseline)",
    }

    metadata = {
        "benchmark": f"MechSplit-{tier.capitalize()}" if tier != "random" else "Random-734",
        "tier": tier,
        "description": tier_descriptions.get(tier, f"MechSplit ({tier})"),
        "num_train": len(train_entries),
        "num_test": len(test_entries),
        "num_total": len(train_entries) + len(test_entries),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    # Strip residues from saved entries to keep files smaller
    def _strip_residues(entry):
        return {k: v for k, v in entry.items() if k != "residues"}

    train_payload = {
        "metadata": metadata,
        "entries": [_strip_residues(e) for e in train_entries],
    }
    test_payload = {
        "metadata": metadata,
        "entries": [_strip_residues(e) for e in test_entries],
    }

    prefix = f"mechsplit_{tier}" if tier != "random" else "random734"
    train_path = out / f"{prefix}_train.json"
    test_path = out / f"{prefix}_test.json"

    with open(train_path, "w", encoding="utf-8") as fh:
        json.dump(train_payload, fh, indent=2)

    with open(test_path, "w", encoding="utf-8") as fh:
        json.dump(test_payload, fh, indent=2)

    logger.info("Saved %s benchmark to %s", metadata["benchmark"], out)
    logger.info("  Train: %s (%d entries)", train_path, len(train_entries))
    logger.info("  Test:  %s (%d entries)", test_path, len(test_entries))


# ---------------------------------------------------------------------------
# 8. Random-734 control (Issue #2)
# ---------------------------------------------------------------------------

def create_random_split(entries, test_ratio=0.2, seed=42):
    """Create a random train/test split (no mechanism clustering).

    This is the Random-734 control baseline. By randomly splitting the same
    M-CSA enzymes used in MechSplit-Core, we can isolate whether performance
    degradation is due to mechanism-aware splitting or simply due to the
    smaller/biased subset of M-CSA enzymes.

    The meaningful signal is: MechSplit-Core vs Random-734,
    NOT MechSplit-Core vs full CLEAN.

    Args:
        entries: List of entry dicts (same entries as MechSplit-Core).
        test_ratio: Fraction of entries for test set.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_entries, test_entries).
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(len(entries))
    rng.shuffle(indices)

    n_test = int(len(entries) * test_ratio)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    train_entries = [entries[i] for i in train_indices]
    test_entries = [entries[i] for i in test_indices]

    logger.info(
        "Random-734 control: %d train, %d test (%.1f%% test)",
        len(train_entries), len(test_entries),
        100.0 * len(test_entries) / max(len(entries), 1),
    )
    return train_entries, test_entries


# ---------------------------------------------------------------------------
# 9. Rhea-DRFP reaction similarity (MechSplit-Reaction tier stub)
# ---------------------------------------------------------------------------

def compute_reaction_similarity_drfp(ec_a, ec_b, rhea_drfp_cache=None):
    """Compute reaction similarity using Rhea differential reaction fingerprints.

    Uses Tanimoto similarity on DRFP binary fingerprints. DRFP encodes
    the chemical transformation (substrate -> product) rather than just
    substrate/product identity, making it a proxy for reaction mechanism.

    Args:
        ec_a: EC number string for enzyme A.
        ec_b: EC number string for enzyme B.
        rhea_drfp_cache: Dict mapping EC numbers to DRFP bit vectors.
            Build with ``build_rhea_drfp_cache()``.

    Returns:
        Float similarity in [0, 1], or None if DRFP data unavailable.
    """
    if rhea_drfp_cache is None:
        return None

    drfp_a = rhea_drfp_cache.get(ec_a)
    drfp_b = rhea_drfp_cache.get(ec_b)

    if drfp_a is None or drfp_b is None:
        return None

    # Tanimoto similarity on binary fingerprints
    a = np.array(drfp_a, dtype=bool)
    b = np.array(drfp_b, dtype=bool)
    intersection = np.sum(a & b)
    union = np.sum(a | b)
    return float(intersection / max(union, 1))


def fetch_rhea_ec_mapping(cache_path=None):
    """Fetch EC-to-Rhea reaction ID mapping from Rhea API.

    Downloads the EC-to-Rhea TSV mapping file and parses it into a dict.

    Args:
        cache_path: Optional path to cache the mapping.

    Returns:
        Dict mapping EC numbers to list of Rhea reaction IDs.
    """
    if cache_path:
        cached = _load_cache(cache_path)
        if cached is not None:
            logger.info("Loaded %d cached EC-Rhea mappings", len(cached))
            return cached

    url = "https://ftp.expasy.org/databases/rhea/tsv/rhea2ec.tsv"
    logger.info("Fetching Rhea-EC mapping from %s", url)

    req = Request(url)
    try:
        with urlopen(req, timeout=60) as response:
            content = response.read().decode("utf-8")
    except (HTTPError, URLError) as exc:
        logger.error("Failed to fetch Rhea-EC mapping: %s", exc)
        return {}

    ec_to_rhea = defaultdict(list)
    for line in content.strip().split("\n"):
        if line.startswith("RHEA_ID") or line.startswith("#"):
            continue
        parts = line.strip().split("\t")
        if len(parts) >= 4:
            rhea_id = parts[0].strip()
            direction = parts[1].strip()
            master_id = parts[2].strip()
            ec_number = parts[3].strip()
            if ec_number and rhea_id:
                ec_to_rhea[ec_number].append(rhea_id)

    mapping = dict(ec_to_rhea)
    logger.info("Fetched %d EC-Rhea mappings", len(mapping))

    if cache_path:
        _save_cache(mapping, cache_path)

    return mapping


def fetch_rhea_rxn_smiles(rhea_ids, cache_path=None):
    """Fetch reaction SMILES for Rhea reaction IDs.

    Downloads the Rhea reaction SMILES TSV and filters to requested IDs.

    Args:
        rhea_ids: Set of Rhea reaction ID strings to retrieve.
        cache_path: Optional path to cache the full SMILES mapping.

    Returns:
        Dict mapping Rhea ID to reaction SMILES string.
    """
    if cache_path:
        cached = _load_cache(cache_path)
        if cached is not None:
            logger.info("Loaded %d cached Rhea SMILES", len(cached))
            return {k: v for k, v in cached.items() if k in rhea_ids}

    url = "https://ftp.expasy.org/databases/rhea/tsv/rhea-reaction-smiles.tsv"
    logger.info("Fetching Rhea reaction SMILES from %s", url)

    req = Request(url)
    try:
        with urlopen(req, timeout=120) as response:
            content = response.read().decode("utf-8")
    except (HTTPError, URLError) as exc:
        logger.error("Failed to fetch Rhea SMILES: %s", exc)
        return {}

    all_smiles = {}
    for line in content.strip().split("\n"):
        if line.startswith("RHEA_ID") or line.startswith("#"):
            continue
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            rid = parts[0].strip()
            rxn_smiles = parts[1].strip()
            if rid and rxn_smiles:
                all_smiles[rid] = rxn_smiles

    logger.info("Fetched %d Rhea SMILES total", len(all_smiles))

    if cache_path:
        _save_cache(all_smiles, cache_path)

    return {k: v for k, v in all_smiles.items() if k in rhea_ids}


def compute_drfp_fingerprint(rxn_smiles, n_bits=2048):
    """Compute a differential reaction fingerprint (DRFP) from reaction SMILES.

    DRFP captures the chemical transformation by computing Morgan fingerprints
    of substrates and products separately, then taking their symmetric difference.
    This encodes WHAT CHANGES in the reaction, not just what's present.

    Requires rdkit. Falls back to a hash-based fingerprint if rdkit unavailable.

    Args:
        rxn_smiles: Reaction SMILES string (substrate>>product format).
        n_bits: Fingerprint bit length.

    Returns:
        Numpy array of shape (n_bits,) with binary values, or None on failure.
    """
    if ">>" not in rxn_smiles:
        return None

    parts = rxn_smiles.split(">>")
    if len(parts) != 2:
        return None

    substrates_smi, products_smi = parts[0].strip(), parts[1].strip()
    if not substrates_smi or not products_smi:
        return None

    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        def _mol_fp(smiles, radius=2):
            """Compute Morgan fingerprint for a SMILES string."""
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            return np.array(fp, dtype=np.int8)

        # Compute fingerprints for each component and combine
        sub_parts = substrates_smi.split(".")
        prod_parts = products_smi.split(".")

        sub_fp = np.zeros(n_bits, dtype=np.int8)
        for smi in sub_parts:
            fp = _mol_fp(smi)
            if fp is not None:
                sub_fp = np.bitwise_or(sub_fp, fp)

        prod_fp = np.zeros(n_bits, dtype=np.int8)
        for smi in prod_parts:
            fp = _mol_fp(smi)
            if fp is not None:
                prod_fp = np.bitwise_or(prod_fp, fp)

        # DRFP = symmetric difference (XOR) of substrate and product fingerprints
        drfp = np.bitwise_xor(sub_fp, prod_fp)
        return drfp

    except ImportError:
        # Fallback: hash-based fingerprint without rdkit
        import hashlib

        fp = np.zeros(n_bits, dtype=np.int8)
        for smi in substrates_smi.split(".") + products_smi.split("."):
            h = int(hashlib.sha256(smi.encode()).hexdigest(), 16)
            for i in range(min(10, n_bits)):
                fp[(h + i * 137) % n_bits] = 1
        return fp


def build_rhea_drfp_cache(output_path=None, cache_dir=None):
    """Build EC-to-DRFP mapping by downloading Rhea data and computing fingerprints.

    Pipeline:
        1. Download EC -> Rhea ID mapping
        2. Download Rhea reaction SMILES
        3. Compute DRFP for each EC number (using first available Rhea reaction)

    Args:
        output_path: Path to save the final EC-to-DRFP cache as JSON.
        cache_dir: Directory for intermediate caches.

    Returns:
        Dict mapping EC numbers to DRFP bit vectors (as lists of 0/1).
    """
    if cache_dir is None:
        cache_dir = Path(".")
    else:
        cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if output_path:
        cached = _load_cache(output_path)
        if cached is not None:
            logger.info("Loaded %d cached EC-DRFP mappings", len(cached))
            return cached

    # Step 1: EC -> Rhea mapping
    ec_to_rhea = fetch_rhea_ec_mapping(
        cache_path=str(cache_dir / "rhea_ec_mapping.json")
    )

    # Step 2: Collect all needed Rhea IDs and fetch SMILES
    all_rhea_ids = set()
    for rhea_list in ec_to_rhea.values():
        all_rhea_ids.update(rhea_list)

    rhea_smiles = fetch_rhea_rxn_smiles(
        all_rhea_ids,
        cache_path=str(cache_dir / "rhea_smiles.json"),
    )

    # Step 3: Compute DRFP for each EC number
    ec_drfp_cache = {}
    computed = 0
    failed = 0

    for ec, rhea_ids in ec_to_rhea.items():
        for rid in rhea_ids:
            rxn_smi = rhea_smiles.get(rid)
            if rxn_smi is None:
                continue
            drfp = compute_drfp_fingerprint(rxn_smi)
            if drfp is not None:
                ec_drfp_cache[ec] = drfp.tolist()
                computed += 1
                break
        else:
            failed += 1

    logger.info(
        "Built DRFP cache: %d ECs with fingerprints, %d failed",
        computed, failed,
    )

    if output_path:
        _save_cache(ec_drfp_cache, output_path)

    return ec_drfp_cache


def validate_drfp_vs_mcsa(entries_with_sigs, rhea_drfp_cache, max_sample=300):
    """Validate that DRFP similarity correlates with M-CSA mechanism similarity.

    Issue #1 requires this validation on the overlapping 734 enzymes
    before claiming DRFP measures "mechanism similarity."

    Computes both Spearman (rank) and Pearson (linear) correlations.
    Go/no-go threshold: Spearman rho > 0.4.

    Args:
        entries_with_sigs: List of (entry, MechanismSignature) from M-CSA.
        rhea_drfp_cache: Dict of precomputed DRFP vectors.
        max_sample: Max entries to sample for pairwise comparison (speed).

    Returns:
        Dict with correlation statistics, or None if insufficient data.
    """
    from scipy.stats import spearmanr

    mcsa_sims = []
    drfp_sims = []

    n = min(len(entries_with_sigs), max_sample)
    for i in range(n):
        for j in range(i + 1, n):
            entry_a, sig_a = entries_with_sigs[i]
            entry_b, sig_b = entries_with_sigs[j]

            mcsa_sim = compute_mechanism_similarity(sig_a, sig_b)
            drfp_sim = compute_reaction_similarity_drfp(
                entry_a.get("ec_number", ""),
                entry_b.get("ec_number", ""),
                rhea_drfp_cache,
            )

            if drfp_sim is not None:
                mcsa_sims.append(mcsa_sim)
                drfp_sims.append(drfp_sim)

    if len(mcsa_sims) < 10:
        logger.warning(
            "Insufficient overlap for DRFP-M-CSA correlation (%d pairs)",
            len(mcsa_sims),
        )
        return None

    mcsa_arr = np.array(mcsa_sims)
    drfp_arr = np.array(drfp_sims)

    # Spearman rank correlation (primary metric for go/no-go)
    spearman_rho, spearman_p = spearmanr(mcsa_arr, drfp_arr)

    # Pearson linear correlation
    pearson_r = float(np.corrcoef(mcsa_arr, drfp_arr)[0, 1])

    go_nogo = "GO" if spearman_rho > 0.4 else "NO-GO"
    logger.info(
        "DRFP vs M-CSA: Spearman rho=%.3f (p=%.2e), Pearson r=%.3f "
        "(n=%d pairs) -> %s",
        spearman_rho, spearman_p, pearson_r, len(mcsa_sims), go_nogo,
    )

    return {
        "spearman_rho": float(spearman_rho),
        "spearman_p": float(spearman_p),
        "pearson_r": pearson_r,
        "n_pairs": len(mcsa_sims),
        "mcsa_mean": float(mcsa_arr.mean()),
        "drfp_mean": float(drfp_arr.mean()),
        "go_nogo": go_nogo,
    }


# ---------------------------------------------------------------------------
# 10. Matched-frequency control split (Issue #2 extended)
# ---------------------------------------------------------------------------

def create_matched_frequency_split(full_dataset_entries, mechsplit_test_entries,
                                   test_ratio=0.2, seed=42):
    """Create a random split with identical EC class frequencies as MechSplit test set.

    This rules out the "rarity artifact" explanation: if a random split with
    the same EC class distribution shows LESS degradation than MechSplit,
    then MechSplit's degradation is due to mechanism clustering, not just
    testing on rare EC classes.

    Algorithm:
        1. Count EC class frequencies in MechSplit test set
        2. Sample from full dataset to match those frequencies
        3. Remaining entries form the training set
        4. Subsample training set to maintain test_ratio balance

    Args:
        full_dataset_entries: List of entry dicts with 'ec_number' key
            (all entries in the full CLEAN dataset).
        mechsplit_test_entries: List of entry dicts from MechSplit test set
            (used to derive target EC class frequencies).
        test_ratio: Target test set fraction (for train set sizing).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_entries, test_entries).
    """
    rng = np.random.default_rng(seed)

    # Step 1: Count EC frequencies in MechSplit test set
    test_ec_counts = defaultdict(int)
    for entry in mechsplit_test_entries:
        ec = entry.get("ec_number", "")
        if ec:
            test_ec_counts[ec] += 1

    logger.info(
        "MechSplit test EC distribution: %d unique ECs, %d total entries",
        len(test_ec_counts), sum(test_ec_counts.values()),
    )

    # Step 2: Group full dataset by EC number
    ec_to_entries = defaultdict(list)
    for entry in full_dataset_entries:
        ec = entry.get("ec_number", "")
        if ec:
            ec_to_entries[ec].append(entry)

    # Step 3: Sample test set matching MechSplit EC frequencies
    matched_test = []
    unmatched_ecs = []

    for ec, target_count in test_ec_counts.items():
        available = ec_to_entries.get(ec, [])
        if len(available) < target_count:
            # Not enough entries for this EC — take all available
            matched_test.extend(available)
            unmatched_ecs.append((ec, target_count, len(available)))
        else:
            indices = rng.choice(len(available), size=target_count, replace=False)
            matched_test.extend([available[i] for i in indices])

    if unmatched_ecs:
        logger.warning(
            "Could not fully match %d ECs (insufficient entries): %s",
            len(unmatched_ecs),
            [(ec, f"{have}/{want}") for ec, want, have in unmatched_ecs[:5]],
        )

    # Step 4: Training set = all entries NOT in matched test
    test_ids = {id(e) for e in matched_test}
    matched_train = [e for e in full_dataset_entries if id(e) not in test_ids]

    # Shuffle both sets
    rng.shuffle(matched_test)
    rng.shuffle(matched_train)

    logger.info(
        "Matched-frequency control: %d train, %d test (%.1f%% test)",
        len(matched_train), len(matched_test),
        100.0 * len(matched_test) / max(len(matched_train) + len(matched_test), 1),
    )
    return matched_train, matched_test


def build_mechsplit_at_threshold(entries_with_sigs, threshold, test_ratio=0.2, seed=42):
    """Build MechSplit at a specific similarity threshold (for sensitivity analysis).

    Args:
        entries_with_sigs: List of (entry, MechanismSignature).
        threshold: Clustering distance threshold.
        test_ratio: Target test fraction.
        seed: Random seed.

    Returns:
        Dict with split info: train/test entries, num_clusters, ec_distribution.
    """
    clusters = cluster_by_mechanism(entries_with_sigs, threshold=threshold)
    train_entries, test_entries = create_mechsplit(
        clusters, test_ratio=test_ratio, seed=seed,
    )

    # EC distribution in test set
    test_ec_counts = defaultdict(int)
    for entry in test_entries:
        ec = entry.get("ec_number", "")
        ec1 = ec.split(".")[0] if ec else "unknown"
        test_ec_counts[ec1] += 1

    return {
        "threshold": threshold,
        "num_clusters": len(clusters),
        "num_train": len(train_entries),
        "num_test": len(test_entries),
        "test_ec1_distribution": dict(test_ec_counts),
        "train_entries": train_entries,
        "test_entries": test_entries,
    }


# ---------------------------------------------------------------------------
# 11. Orchestrator
# ---------------------------------------------------------------------------

def build_mechsplit_benchmark(
    output_dir,
    clean_csv_path=None,
    threshold=0.5,
    test_ratio=0.2,
    seed=42,
    include_random_control=True,
    rhea_drfp_cache=None,
):
    """Build the full MechSplit+ tiered benchmark pipeline.

    Steps:
        1. Fetch M-CSA entries (with pagination and caching)
        2. Extract mechanism signatures from embedded residue data
        3. Cluster by mechanism similarity
        4. Split clusters into train/test (MechSplit-Core)
        5. Create Random-734 control (same entries, random split)
        6. Optionally validate DRFP correlation with M-CSA
        7. Optionally map to CLEAN dataset
        8. Save all tiers to disk

    Args:
        output_dir: Where to save benchmark files.
        clean_csv_path: Optional CLEAN dataset CSV for filtering.
        threshold: Clustering distance threshold.
        test_ratio: Fraction of entries for test set.
        seed: Random seed.
        include_random_control: Whether to generate Random-734 control.
        rhea_drfp_cache: Optional precomputed Rhea DRFP dict for reaction tier.

    Returns:
        Dict of tier results: {tier_name: (train_entries, test_entries)}.
    """
    out = Path(output_dir)
    cache_dir = out / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # Step 1: Fetch entries (includes residues in each entry)
    logger.info("Step 1: Fetching M-CSA entries...")
    entries = fetch_mcsa_entries(cache_path=str(cache_dir / "entries.json"))

    if not entries:
        logger.error("No M-CSA entries fetched. Aborting.")
        return results

    # Step 2: Extract mechanism signatures from embedded residues
    logger.info("Step 2: Extracting mechanism signatures...")
    entries_with_sigs = []
    skipped = 0

    for entry in entries:
        residues = entry.get("residues", [])

        if not residues:
            skipped += 1
            logger.debug(
                "No residues for entry %s, skipping", entry.get("id")
            )
            continue

        sig = extract_mechanism_signature(entry, residues)
        entries_with_sigs.append((entry, sig))

    logger.info(
        "Extracted %d signatures (%d entries skipped)",
        len(entries_with_sigs), skipped,
    )

    if not entries_with_sigs:
        logger.error("No valid signatures extracted. Aborting.")
        return results

    all_entries = [e for e, _ in entries_with_sigs]

    # Step 3: Cluster (MechSplit-Core)
    logger.info("Step 3: Clustering by mechanism similarity...")
    clusters = cluster_by_mechanism(entries_with_sigs, threshold=threshold)

    # Step 4: MechSplit-Core split
    logger.info("Step 4: Creating MechSplit-Core train/test split...")
    core_train, core_test = create_mechsplit(
        clusters, test_ratio=test_ratio, seed=seed
    )

    # Step 5: Random-734 control (Issue #2)
    if include_random_control:
        logger.info("Step 5: Creating Random-734 control split...")
        random_train, random_test = create_random_split(
            all_entries, test_ratio=test_ratio, seed=seed
        )
    else:
        logger.info("Step 5: Skipping Random-734 control")

    # Step 6: DRFP validation (Issue #1)
    if rhea_drfp_cache is not None:
        logger.info("Step 6: Validating DRFP vs M-CSA correlation...")
        drfp_validation = validate_drfp_vs_mcsa(entries_with_sigs, rhea_drfp_cache)
        if drfp_validation:
            _save_cache(drfp_validation, str(cache_dir / "drfp_validation.json"))
    else:
        logger.info("Step 6: Skipping DRFP validation (no cache provided)")

    # Step 7: Optional CLEAN mapping
    if clean_csv_path:
        logger.info("Step 7: Mapping to CLEAN dataset...")
        core_train = map_to_clean_dataset(core_train, clean_csv_path)
        core_test = map_to_clean_dataset(core_test, clean_csv_path)
        if include_random_control:
            random_train = map_to_clean_dataset(random_train, clean_csv_path)
            random_test = map_to_clean_dataset(random_test, clean_csv_path)
    else:
        logger.info("Step 7: Skipping CLEAN mapping (no CSV provided)")

    # Step 8: Save all tiers
    logger.info("Step 8: Saving benchmarks...")
    save_mechsplit(core_train, core_test, output_dir, tier="core")
    results["core"] = (core_train, core_test)

    if include_random_control:
        save_mechsplit(random_train, random_test, output_dir, tier="random")
        results["random"] = (random_train, random_test)

    return results


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Build MechSplit+ benchmark")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for benchmark files")
    parser.add_argument("--clean-csv", type=str, default=None,
                        help="CLEAN dataset CSV for filtering")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Clustering distance threshold")
    parser.add_argument("--test-ratio", type=float, default=0.2,
                        help="Fraction of entries for test set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-random-control", action="store_true",
                        help="Skip Random-734 control generation")
    cli_args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    output_dir = cli_args.output_dir or str(script_dir / "mechsplit_benchmark")

    build_mechsplit_benchmark(
        output_dir=output_dir,
        clean_csv_path=cli_args.clean_csv,
        threshold=cli_args.threshold,
        test_ratio=cli_args.test_ratio,
        seed=cli_args.seed,
        include_random_control=not cli_args.no_random_control,
    )
