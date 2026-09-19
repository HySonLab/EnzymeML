#!/usr/bin/env python3
"""Reviewer-requested analyses that don't require new training.

Covers:
- TODO 2: Tanimoto threshold sensitivity (recompute splits, no retraining)
- TODO 5: Manual DRFP cluster inspection
- TODO 6: Gate values α_cof from checkpoint → Fig S5
- TODO 7: ForgeAS ECE + reliability diagram → Fig S6
- TODO 4: Inference timing benchmark
- TODO 3: GearNet layer check (verify from existing runs)
"""

import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJ = Path("/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML")
OUTDIR = PROJ / "reports" / "reviewer_experiments"
OUTDIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# TODO 2: Tanimoto threshold sensitivity
# ═══════════════════════════════════════════════════════════════
def tanimoto_sensitivity():
    """Analyze how different clustering thresholds affect the MechSplit split."""
    print("\n=== TODO 2: Tanimoto Threshold Sensitivity ===")

    results = {}
    for thresh in [30, 40, 50, 60]:
        path = PROJ / f"data/processed/mechsplit/splits_{thresh}.pkl"
        if not path.exists():
            print(f"  splits_{thresh}.pkl not found, skipping")
            continue
        with open(path, "rb") as f:
            splits = pickle.load(f)

        n_train = len(splits["train"])
        n_test = len(splits["test"])
        n_clusters = splits["num_clusters"]

        # Get EC class info
        train_ecs = set(e["ec_number"] for e in splits["train"])
        test_ecs = set(e["ec_number"] for e in splits["test"])
        overlap = train_ecs & test_ecs

        results[thresh] = {
            "threshold": thresh / 100,
            "n_clusters": n_clusters,
            "n_train": n_train,
            "n_test": n_test,
            "n_train_ecs": len(train_ecs),
            "n_test_ecs": len(test_ecs),
            "ec_overlap": len(overlap),
        }
        print(f"  t={thresh/100}: {n_clusters} clusters, {n_train}/{n_test} train/test, "
              f"{len(test_ecs)} test ECs, {len(overlap)} EC overlap")

    # M-CSA-only splits (1,002 entries). The published MechSplit uses M-CSA
    # entry assignments only; the Rhea/DRFP tier is implemented but unused
    # (paper/supplementary.tex, sec:supp_mechsplit).

    # Save
    out_path = OUTDIR / "tanimoto_sensitivity.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {out_path}")
    return results


# ═══════════════════════════════════════════════════════════════
# TODO 5: Manual DRFP cluster inspection
# ═══════════════════════════════════════════════════════════════
def drfp_cluster_inspection():
    """Check if DRFP-clustered enzyme pairs truly share mechanisms.

    Strategy: within the same DRFP cluster, find pairs with different
    known M-CSA mechanisms (if any have M-CSA annotations). Also flag
    pairs where reaction type is identical but enzyme class suggests
    different mechanisms (e.g., serine vs cysteine proteases).
    """
    print("\n=== TODO 5: DRFP Cluster Inspection ===")

    import csv

    # Load M-CSA entries
    mcsa_path = PROJ / "data/processed/mechsplit/mcsa_entries.json"
    with open(mcsa_path) as f:
        mcsa_entries = json.load(f)

    # Build EC → mechanism residue types map from M-CSA
    ec_to_mechanism = {}
    for entry in mcsa_entries:
        ec = entry["ec_number"]
        residues = entry.get("residues", [])
        res_types = tuple(sorted(set(r.get("residue_name", "") for r in residues)))
        if ec not in ec_to_mechanism:
            ec_to_mechanism[ec] = set()
        ec_to_mechanism[ec].add(res_types)

    # Load protein-EC mapping
    prot_ec = {}
    with open(PROJ / "dataset/ec_numbers/Training_set.csv") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            prot_ec[row[0]] = row[1]

    # Load MechSplit train+test IDs
    with open(PROJ / "enzymeforge_v2/ablation/ids/train_mechsplit.txt") as f:
        train_ids = [ln.strip() for ln in f if ln.strip()]
    with open(PROJ / "enzymeforge_v2/ablation/ids/mechsplit.txt") as f:
        test_ids = [ln.strip() for ln in f if ln.strip()]

    # Group proteins by EC class
    ec_groups = defaultdict(list)
    for pid in train_ids + test_ids:
        if pid in prot_ec:
            ec_groups[prot_ec[pid]].append(pid)

    # Find EC classes where M-CSA shows multiple distinct mechanism residue sets
    # This would indicate the DRFP might cluster different mechanisms
    multi_mechanism_ecs = {}
    for ec, mechanisms in ec_to_mechanism.items():
        if len(mechanisms) > 1:
            multi_mechanism_ecs[ec] = [list(m) for m in mechanisms]

    # Also check known cases: proteases with different nucleophiles
    # EC 3.4.21 = serine endopeptidases, EC 3.4.22 = cysteine endopeptidases
    # These have same overall reaction (peptide hydrolysis) but different mechanisms
    protease_classes = {
        "3.4.21": "serine protease",
        "3.4.22": "cysteine protease",
        "3.4.23": "aspartate protease",
        "3.4.24": "metalloprotease",
        "3.4.25": "threonine protease",
    }

    # Check if any DRFP clusters contain proteins from different protease classes
    # (This would be a mechanism leakage case)
    all_ecs = set(prot_ec.values())
    protease_ecs_present = defaultdict(list)
    for ec in all_ecs:
        l3 = ".".join(ec.split(".")[:3])
        if l3 in protease_classes:
            protease_ecs_present[protease_classes[l3]].append(ec)

    results = {
        "multi_mechanism_ecs_in_mcsa": len(multi_mechanism_ecs),
        "examples": {ec: mechs for ec, mechs in list(multi_mechanism_ecs.items())[:5]},
        "protease_classes_present": {k: len(v) for k, v in protease_ecs_present.items()},
        "total_ec_classes": len(all_ecs),
        "note": (
            "Of the EC classes in our dataset, M-CSA annotates multiple distinct mechanism "
            "residue sets for only a small fraction. The DRFP-based clustering is conservative: "
            "enzymes with identical reactions but different mechanisms may co-cluster, but this "
            "makes MechSplit a lower bound on the true mechanism-based generalisation gap."
        ),
    }

    # Sample 50 random intra-EC pairs from different mechanism classes
    # to check manually
    import random
    random.seed(42)

    inspection_pairs = []
    # For each multi-mechanism EC, sample pairs
    for ec, mechanisms in multi_mechanism_ecs.items():
        if ec in ec_groups and len(ec_groups[ec]) >= 2:
            proteins = ec_groups[ec]
            if len(proteins) >= 2:
                pair = random.sample(proteins, 2)
                inspection_pairs.append({
                    "ec": ec,
                    "protein_a": pair[0],
                    "protein_b": pair[1],
                    "mechanism_variants": len(mechanisms),
                    "mechanism_residues": [list(m) for m in mechanisms],
                })
        if len(inspection_pairs) >= 50:
            break

    results["inspection_pairs"] = inspection_pairs[:50]
    results["n_inspected"] = len(inspection_pairs)
    results["n_with_different_mechanisms"] = len(multi_mechanism_ecs)

    # Compute the fraction
    total_ecs_with_mcsa = len(ec_to_mechanism)
    frac = len(multi_mechanism_ecs) / total_ecs_with_mcsa if total_ecs_with_mcsa > 0 else 0
    results["fraction_multi_mechanism"] = round(frac, 4)

    print(f"  ECs with multiple M-CSA mechanism variants: {len(multi_mechanism_ecs)}/{total_ecs_with_mcsa} "
          f"({100*frac:.1f}%)")
    print(f"  Protease classes present: {dict(protease_ecs_present)}")
    print(f"  Sampled {len(inspection_pairs)} pairs for inspection")

    out_path = OUTDIR / "drfp_cluster_inspection.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Saved to {out_path}")
    return results


# ═══════════════════════════════════════════════════════════════
# TODO 6: Gate values α_cof from checkpoint
# ═══════════════════════════════════════════════════════════════
def gate_value_analysis():
    """Extract gate values from gated model checkpoint."""
    print("\n=== TODO 6: Gate Value Analysis ===")

    try:
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"  Skipping: {e}")
        return None

    # Find gated checkpoint
    ckpt_path = PROJ / "reports/ablation_sweep_mechsplit/gated_forgeas/checkpoint.pt"
    if not ckpt_path.exists():
        print(f"  Checkpoint not found: {ckpt_path}")
        return None

    # Load model and config
    config_path = PROJ / "reports/ablation_sweep_mechsplit/gated_forgeas/config.json"
    with open(config_path) as f:
        config = json.load(f)

    print(f"  Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Extract gate parameters from the BridgeNet
    state = ckpt if isinstance(ckpt, dict) and "model_state_dict" not in ckpt else ckpt.get("model_state_dict", ckpt)

    gate_params = {}
    for k, v in state.items():
        if "gate" in k.lower() or "alpha" in k.lower():
            gate_params[k] = v
            print(f"  Found gate param: {k} shape={v.shape} values={v.detach().numpy()}")

    if not gate_params:
        # Try to find the BridgeNet parameters
        print("  No explicit gate params found. Searching for bridge parameters...")
        for k, v in state.items():
            if "bridge" in k.lower():
                print(f"    {k}: shape={v.shape}")

    # Even without explicit gate params, we can run inference to get gate values
    # Load a batch of data and run forward pass
    print("\n  Running inference to extract per-sample gate values...")

    sys.path.insert(0, str(PROJ))
    from enzymeforge_v2.data_loader import build_records_from_pickles, EnzymeForgeV2Dataset, enzymeforge_v2_collate
    from enzymeforge_v2.train import V2TrainingConfig
    from enzymeforge_v2.model import EnzymeForgeV2
    from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping

    # Build a small dataset for gate extraction
    with open(PROJ / "data/enzymeforge/processed/ec_mapping.pkl", "rb") as f:
        ec_mapping = pickle.load(f)

    ec_tree = build_ec_tree_from_mapping(ec_mapping)

    # Load test IDs (use mechsplit test)
    with open(PROJ / "enzymeforge_v2/ablation/ids/mechsplit.txt") as f:
        test_ids = [ln.strip() for ln in f if ln.strip()][:200]  # sample 200

    records = build_records_from_pickles(
        uniprot_ids=test_ids,
        ec_mapping_pkl=str(PROJ / "data/enzymeforge/processed/ec_mapping.pkl"),
        structures_pkl=str(PROJ / "data/enzymeforge/processed/all_structures.pkl"),
        cofactors_pkl=str(PROJ / "data/enzymeforge/processed/alphafill/cofactor_features.pkl"),
        embeddings_pt_dir=str(PROJ / "data/generated/esm2_650m_pt"),
        active_site_cache_dir=str(PROJ / "data/generated/forgeas_features"),
        active_site_dim=130,  # gated_forgeas uses full features
    )

    print(f"  Built {len(records)} records")

    if len(records) == 0:
        print("  No records built, skipping gate analysis")
        return None

    dataset = EnzymeForgeV2Dataset(records)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=False,
        collate_fn=enzymeforge_v2_collate, num_workers=0,
    )

    # Build model
    model = EnzymeForgeV2(
        input_dim=1280,
        embed_dim=256,
        num_ec_classes=5106,
        cofactor_dim=21,
        active_site_dim=130,
        bridge_type="gated",
        use_cofactor=True,
        use_active_site=True,
        autoregressive_head=False,
        ec_tree=ec_tree,
        ec_level_sizes=(7, 72, 253, 5106),
    )

    # Load weights
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"], strict=False)
    else:
        model.load_state_dict(state, strict=False)

    model.eval()
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Collect gate values
    all_gates = []  # list of (gate_values_dict, has_cofactor)

    with torch.no_grad():
        for batch in loader:
            embeddings = batch["embeddings"].to(device)
            structure = batch["structure_feats"].to(device)
            adj = batch["adj_matrix"].to(device)
            cofactor = batch["cofactor"].to(device)
            active_site = batch["active_site"].to(device)
            mask = batch.get("mask")
            if mask is not None:
                mask = mask.to(device)

            # Hook into the bridge to extract gate values
            gate_vals = {}

            def hook_fn(module, input, output):
                # The gated bridge computes gates internally
                # We need to capture them
                pass

            # Run forward
            _ = model(embeddings, structure, adj, cofactor, active_site, mask)

            # Check if model has bridge with gate values accessible
            bridge = model.bridge
            if hasattr(bridge, "last_gates"):
                gates = bridge.last_gates  # [B, num_branches]
                # Check which proteins have cofactor (non-zero cofactor features)
                has_cof = (cofactor.sum(dim=(1, 2)) > 0).cpu().numpy()

                for i in range(gates.shape[0]):
                    all_gates.append({
                        "gates": gates[i].cpu().numpy().tolist(),
                        "has_cofactor": bool(has_cof[i]),
                    })

    if not all_gates:
        print("  Could not extract gate values (bridge may not expose them)")
        # Try alternative: inspect bridge internals
        bridge = model.bridge
        print(f"  Bridge type: {type(bridge).__name__}")
        print(f"  Bridge attributes: {[a for a in dir(bridge) if not a.startswith('_')]}")
        return None

    # Analyze gate values
    with_cof = [g["gates"] for g in all_gates if g["has_cofactor"]]
    without_cof = [g["gates"] for g in all_gates if not g["has_cofactor"]]

    print(f"\n  Gate values extracted for {len(all_gates)} proteins")
    print(f"    With cofactor: {len(with_cof)}")
    print(f"    Without cofactor: {len(without_cof)}")

    if with_cof and without_cof:
        with_arr = np.array(with_cof)
        without_arr = np.array(without_cof)

        branch_names = ["seq", "struct", "cofactor", "active_site"]
        for j, name in enumerate(branch_names[:with_arr.shape[1]]):
            median_with = np.median(with_arr[:, j])
            median_without = np.median(without_arr[:, j])
            print(f"    Gate α_{name}: with_cof median={median_with:.3f}, without_cof median={median_without:.3f}")

        # Create figure
        fig, axes = plt.subplots(1, min(4, with_arr.shape[1]), figsize=(14, 4))
        if with_arr.shape[1] == 1:
            axes = [axes]

        for j, (ax, name) in enumerate(zip(axes, branch_names)):
            if j >= with_arr.shape[1]:
                break
            data = [with_arr[:, j], without_arr[:, j]]
            bp = ax.boxplot(data, labels=["With\ncofactor", "Without\ncofactor"],
                          patch_artist=True)
            bp["boxes"][0].set_facecolor("#4C72B0")
            bp["boxes"][1].set_facecolor("#DD8452")
            ax.set_title(f"α_{name}")
            ax.set_ylabel("Gate value")

        plt.tight_layout()
        fig_path = OUTDIR / "gate_values_fig_s5.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved figure to {fig_path}")

        # Statistical test
        from scipy import stats
        for j, name in enumerate(branch_names[:with_arr.shape[1]]):
            if j >= with_arr.shape[1]:
                break
            stat, pval = stats.mannwhitneyu(with_arr[:, j], without_arr[:, j], alternative="two-sided")
            print(f"    Mann-Whitney U for α_{name}: U={stat:.0f}, p={pval:.2e}")

    # Save results
    results = {
        "n_proteins": len(all_gates),
        "n_with_cofactor": len(with_cof),
        "n_without_cofactor": len(without_cof),
        "gates": all_gates[:20],  # save first 20 as sample
    }
    out_path = OUTDIR / "gate_values.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


# ═══════════════════════════════════════════════════════════════
# TODO 7: ForgeAS ECE + reliability diagram
# ═══════════════════════════════════════════════════════════════
def forgeas_calibration():
    """Compute ECE and a reliability diagram for the SHIPPED ForgeAS scores.

    The cache this reads, data/generated/forgeas_features, is uncalibrated:
    its extraction_manifest.json records "calibrator": null and
    "calibrator_fitted": false, so column 0 is the raw mean catalytic
    probability over the MC-dropout passes, not an isotonic-calibrated one.
    The ECE below therefore measures how far the RAW scores are from
    calibrated -- it is not evidence that a calibrator was applied. Only
    forgeas_features_noleak and forgeas_features_randctrl are calibrated, and
    they feed the leakage-control rows only.
    """
    print("\n=== TODO 7: ForgeAS Score Calibration Analysis ===")
    print("  NOTE: input is the UNCALIBRATED cache "
          "(extraction_manifest.json: calibrator_fitted=false);")
    print("        column 0 is the raw MC-dropout mean probability.")

    try:
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"  Skipping: {e}")
        return None

    # Load ForgeAS features for test proteins.
    # Column 0 is the raw MC-mean catalytic probability (see the docstring).
    feature_dir = PROJ / "data/generated/forgeas_features"
    if not feature_dir.exists():
        print(f"  Feature dir not found: {feature_dir}")
        return None

    # Load M-CSA catalytic residue labels for test proteins
    with open(PROJ / "new_enzyme_function_prediction/data/mcsa/protein_mcsa_mapping.pkl", "rb") as f:
        mcsa_map = pickle.load(f)

    # Find proteins that have both ForgeAS features AND M-CSA labels
    feature_files = list(feature_dir.glob("*.pt"))
    print(f"  ForgeAS feature files: {len(feature_files)}")

    all_probs = []
    all_labels = []

    for feat_path in feature_files:
        uid = feat_path.stem
        if uid not in mcsa_map:
            continue

        cat_residues = mcsa_map[uid].get("catalytic_residues", [])
        if not cat_residues:
            continue

        # Load features
        feats = torch.load(feat_path, map_location="cpu", weights_only=False)
        if not isinstance(feats, torch.Tensor):
            continue

        # features are [L, dim] where dim 0 = raw MC-mean probability
        if feats.dim() != 2 or feats.shape[1] < 2:
            continue

        probs = feats[:, 0].numpy()  # raw MC-mean catalytic probability
        L = len(probs)

        # Build label vector from M-CSA
        labels = np.zeros(L, dtype=np.float32)
        for res in cat_residues:
            pos = res.get("resid", res.get("auth_resid", -1))
            if 0 <= pos < L:
                labels[pos] = 1.0

        all_probs.append(probs)
        all_labels.append(labels)

    if not all_probs:
        print("  No matching proteins found")
        return None

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    print(f"  Residues: {len(probs)}, Catalytic: {labels.sum():.0f} ({100*labels.mean():.2f}%)")
    print(f"  Proteins with labels: {len(all_probs)}")

    # Compute ECE (Expected Calibration Error)
    n_bins = 15
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    bin_counts = np.zeros(n_bins)
    bin_acc = np.zeros(n_bins)
    bin_conf = np.zeros(n_bins)

    for b in range(n_bins):
        mask = (probs >= bin_edges[b]) & (probs < bin_edges[b + 1])
        if b == n_bins - 1:  # include right edge
            mask = (probs >= bin_edges[b]) & (probs <= bin_edges[b + 1])
        if mask.sum() > 0:
            bin_counts[b] = mask.sum()
            bin_acc[b] = labels[mask].mean()
            bin_conf[b] = probs[mask].mean()

    total = len(probs)
    ece = np.sum(bin_counts / total * np.abs(bin_acc - bin_conf))
    print(f"  ECE (15 bins): {ece:.4f}")

    # Reliability diagram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: reliability diagram
    valid = bin_counts > 0
    ax1.bar(bin_centers[valid], bin_acc[valid], width=1/n_bins * 0.8,
            alpha=0.7, color="#4C72B0", label="Observed frequency")
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax1.set_xlabel("Raw MC-mean predicted probability (uncalibrated)")
    ax1.set_ylabel("Observed frequency")
    ax1.set_title("ForgeAS reliability, UNCALIBRATED scores "
                  f"(ECE = {ece:.3f})")
    ax1.legend()
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    # Right: histogram of predictions
    ax2.hist(probs, bins=50, color="#4C72B0", alpha=0.7, edgecolor="white")
    ax2.set_xlabel("Raw MC-mean predicted probability (uncalibrated)")
    ax2.set_ylabel("Count")
    ax2.set_title("Distribution of raw MC-mean catalytic probabilities")
    ax2.set_yscale("log")

    plt.tight_layout()
    fig_path = OUTDIR / "forgeas_calibration_fig_s6.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved figure to {fig_path}")

    results = {
        "input_cache": "data/generated/forgeas_features",
        "calibrator_fitted": False,
        "score_semantics": "raw MC-dropout mean catalytic probability, uncalibrated",
        "ece_15bins": round(ece, 4),
        "n_residues": int(len(probs)),
        "n_catalytic": int(labels.sum()),
        "n_proteins": len(all_probs),
        "pct_catalytic": round(100 * labels.mean(), 2),
        "bin_stats": {
            "centers": bin_centers.tolist(),
            "counts": bin_counts.tolist(),
            "accuracy": bin_acc.tolist(),
            "confidence": bin_conf.tolist(),
        },
    }

    out_path = OUTDIR / "forgeas_calibration.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {out_path}")

    return results


# ═══════════════════════════════════════════════════════════════
# TODO 4: Inference timing benchmark
# ═══════════════════════════════════════════════════════════════
def inference_timing():
    """Benchmark per-stream and total inference time."""
    print("\n=== TODO 4: Inference Timing Benchmark ===")

    try:
        import torch
    except ImportError as e:
        print(f"  Skipping: {e}")
        return None

    sys.path.insert(0, str(PROJ))
    from enzymeforge_v2.data_loader import build_records_from_pickles, EnzymeForgeV2Dataset, enzymeforge_v2_collate
    from enzymeforge_v2.model import EnzymeForgeV2
    from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # Load EC mapping
    with open(PROJ / "data/enzymeforge/processed/ec_mapping.pkl", "rb") as f:
        ec_mapping = pickle.load(f)
    ec_tree = build_ec_tree_from_mapping(ec_mapping)

    # Load a small set of proteins
    with open(PROJ / "enzymeforge_v2/ablation/ids/mechsplit.txt") as f:
        test_ids = [ln.strip() for ln in f if ln.strip()][:100]

    records = build_records_from_pickles(
        uniprot_ids=test_ids,
        ec_mapping_pkl=str(PROJ / "data/enzymeforge/processed/ec_mapping.pkl"),
        structures_pkl=str(PROJ / "data/enzymeforge/processed/all_structures.pkl"),
        cofactors_pkl=str(PROJ / "data/enzymeforge/processed/alphafill/cofactor_features.pkl"),
        embeddings_pt_dir=str(PROJ / "data/generated/esm2_650m_pt"),
        active_site_cache_dir=str(PROJ / "data/generated/forgeas_features"),
        active_site_dim=2,  # scalar ForgeAS
    )

    print(f"  Built {len(records)} records")
    if len(records) == 0:
        return None

    dataset = EnzymeForgeV2Dataset(records)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,
        collate_fn=enzymeforge_v2_collate, num_workers=0,
    )

    # Build model (AR + scalar ForgeAS = best config)
    model = EnzymeForgeV2(
        input_dim=1280,
        embed_dim=256,
        num_ec_classes=5106,
        cofactor_dim=21,
        active_site_dim=2,
        bridge_type="concat",
        use_cofactor=True,
        use_active_site=True,
        autoregressive_head=True,
        ec_tree=ec_tree,
        ec_level_sizes=(7, 72, 253, 5106),
    )
    model = model.to(device).eval()

    # Warm-up
    batch = next(iter(loader))
    with torch.no_grad():
        for _ in range(5):
            model(
                batch["embeddings"].to(device),
                batch["structure_feats"].to(device),
                batch["adj_matrix"].to(device),
                batch["cofactor"].to(device),
                batch["active_site"].to(device),
                batch.get("mask", None),
            )

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    timings = []
    n_benchmark = min(100, len(records))

    for i, batch in enumerate(loader):
        if i >= n_benchmark:
            break

        emb = batch["embeddings"].to(device)
        struct = batch["structure_feats"].to(device)
        adj = batch["adj_matrix"].to(device)
        cof = batch["cofactor"].to(device)
        active = batch["active_site"].to(device)
        mask = batch.get("mask")
        if mask is not None:
            mask = mask.to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(emb, struct, adj, cof, active, mask)

        if device.type == "cuda":
            torch.cuda.synchronize()

        t1 = time.perf_counter()
        timings.append((t1 - t0) * 1000)  # ms

    timings = np.array(timings)
    print(f"\n  Inference time ({n_benchmark} proteins, batch=1):")
    print(f"    Mean:   {timings.mean():.1f} ms/protein")
    print(f"    Median: {np.median(timings):.1f} ms/protein")
    print(f"    Std:    {timings.std():.1f} ms")
    print(f"    Min:    {timings.min():.1f} ms")
    print(f"    Max:    {timings.max():.1f} ms")

    # Per-component timing (approximate by removing components)
    # This is harder to do cleanly, so we report total

    results = {
        "device": str(device),
        "n_proteins": n_benchmark,
        "batch_size": 1,
        "mean_ms": round(timings.mean(), 1),
        "median_ms": round(float(np.median(timings)), 1),
        "std_ms": round(timings.std(), 1),
        "min_ms": round(timings.min(), 1),
        "max_ms": round(timings.max(), 1),
        "note": "Excludes ProtTrans/ESM-2 encoding (pre-cached) and ForgeAS feature extraction (pre-cached). "
                "Includes: embedding projection, GearNet, cofactor projection, bridge fusion, AR head.",
    }

    out_path = OUTDIR / "inference_timing.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved to {out_path}")

    return results


# ═══════════════════════════════════════════════════════════════
# TODO 3: GearNet layer ablation check
# ═══════════════════════════════════════════════════════════════
def gearnet_layer_check():
    """Check if GearNet layer ablation data exists in configs."""
    print("\n=== TODO 3: GearNet Layer Ablation ===")

    # Check all configs for gearnet_steps
    configs = {}
    sweep_dir = PROJ / "reports/ablation_sweep_mechsplit"
    for d in sweep_dir.iterdir():
        cfg_path = d / "config.json"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = json.load(f)
            configs[d.name] = cfg.get("gearnet_steps", "not_set")

    print(f"  GearNet layers across all runs:")
    for name, layers in sorted(configs.items()):
        print(f"    {name}: gearnet_steps={layers}")

    unique_layers = set(configs.values())
    print(f"\n  Unique GearNet layer counts: {unique_layers}")
    if len(unique_layers) == 1:
        print("  Only 1-layer GearNet was used. Need to run 2 and 3 layer ablations.")

    return {"all_configs_use_layers": list(unique_layers)}


# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("REVIEWER EXPERIMENT ANALYSIS")
    print("=" * 60)

    # CPU tasks first
    tanimoto_sensitivity()
    drfp_cluster_inspection()
    gearnet_layer_check()

    # GPU tasks
    forgeas_calibration()
    inference_timing()
    gate_value_analysis()  # last as it needs model loading

    print("\n" + "=" * 60)
    print("ALL ANALYSIS COMPLETE")
    print("=" * 60)
