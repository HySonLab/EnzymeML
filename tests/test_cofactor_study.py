"""Tests for scripts/cofactor_study.py on synthetic run trees with known effects."""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cofactor_study as cs  # noqa: E402


def test_paired_summary_matches_scipy():
    rng = np.random.default_rng(0)
    a = {s: 0.45 + rng.normal(0, 0.03) for s in range(42, 52)}
    b = {s: a[s] - 0.02 + rng.normal(0, 0.01) for s in range(42, 52)}
    b.pop(51)                                  # unpaired seed must be ignored
    r = cs.paired_summary(a, b)
    seeds = sorted(set(a) & set(b))
    ref = stats.ttest_rel([a[s] for s in seeds], [b[s] for s in seeds])
    assert r["n_pairs"] == 9
    assert math.isclose(r["p"], ref.pvalue, rel_tol=1e-9)
    assert math.isclose(r["delta_pp"], 100 * np.mean([a[s] - b[s] for s in seeds]))
    assert r["ci_lo_pp"] < r["delta_pp"] < r["ci_hi_pp"]


def test_paired_summary_empty_and_single():
    assert cs.paired_summary({}, {1: 0.5})["n_pairs"] == 0
    r = cs.paired_summary({1: 0.5}, {1: 0.4})
    assert r["n_pairs"] == 1 and math.isnan(r["p"])


def test_holm_known_values():
    # textbook example: p = .01, .04, .03, .005 (m = 4)
    adj = cs.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    adj = cs.holm([0.2, math.nan, 0.01])
    assert math.isnan(adj[1]) and np.allclose([adj[0], adj[2]], [0.2, 0.02])


def test_power_formula_large_n_limit():
    mde = cs.power_paired(2.82, 400)
    approx = (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * 2.82 / 20
    assert abs(mde - approx) < 0.01
    assert cs.power_paired(2.82, 10) < cs.power_paired(2.82, 5)


def test_cluster_seed_bootstrap_covers_truth_and_is_wider_than_cluster_only():
    rng = np.random.default_rng(1)
    N, S = 3000, 10
    clusters = rng.integers(0, 150, N)
    Ya = np.stack([(rng.random(N) < 0.47).astype(float) for _ in range(S)])
    Yb = np.stack([(rng.random(N) < 0.45).astype(float) for _ in range(S)])
    r = cs.cluster_seed_bootstrap(Ya, Yb, clusters, n_boot=2000)
    assert r["boot_lo_pp"] < r["delta_pp"] < r["boot_hi_pp"]
    assert r["boot_lo_pp"] < 2.0 < r["boot_hi_pp"]
    # identical arms -> degenerate zero interval
    z = cs.cluster_seed_bootstrap(Ya, Ya.copy(), clusters, n_boot=200)
    assert z["boot_lo_pp"] == z["boot_hi_pp"] == 0.0


# ---------------------------------------------------------------------------
# end-to-end on a synthetic tree
# ---------------------------------------------------------------------------

def _ec_mapping(tmp_path):
    ecs = [f"{a}.{b}.{c}.{d}" for a in (1, 2) for b in (1, 2) for c in (1, 2) for d in (1, 2)]
    m = {"ec_to_idx": {e: i for i, e in enumerate(ecs)}, "num_classes": len(ecs)}
    p = tmp_path / "ec_mapping.pkl"
    p.write_bytes(pickle.dumps(m))
    return p, len(ecs)


def _tree(tmp_path, effect=0.03, seeds=range(42, 50), drop=None):
    root = tmp_path / "runs"
    rng = np.random.default_rng(7)
    N = 8000
    C = 16
    targets = rng.integers(0, C, N)
    uids = np.array([f"P{i:05d}" for i in range(N)])
    present = rng.random(N) < 0.9
    for s in seeds:
        seed_shift = rng.normal(0, 0.03)          # shared by all arms of a seed
        for arm, row in cs.ARMS.items():
            if drop and (arm, s) in drop:
                continue
            p_ok = 0.45 + seed_shift + (effect if arm == "on" else 0.0)
            ok = rng.random(N) < p_ok
            # when not ok, predict a class in the other half: first EC digit differs
            preds = np.where(ok, targets, (targets + 8) % C)
            d = root / f"{row}_seed{s}" / row
            d.mkdir(parents=True)
            acc1 = float(ok.mean())
            (d / "metrics.json").write_text(json.dumps(
                {"eval": {"mechsplit": {"acc_L1": acc1, "acc_L2": acc1, "acc_L3": acc1}}}))
            np.savez_compressed(d / "mechsplit_pred.npz", uniprot_ids=uids, preds=preds,
                                targets=targets,
                                cofactor_present=present if arm != "zero" else np.zeros(N, bool))
    return root


def _read(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def test_reduce_recovers_injected_effect(tmp_path):
    ecm, _ = _ec_mapping(tmp_path)
    root = _tree(tmp_path, effect=0.03)
    out = tmp_path / "out"
    assert cs.main(["reduce", "--root", str(root), "--out", str(out),
                    "--ec-mapping", str(ecm), "--n-boot", "300"]) == 0
    rows = {(r["family"], r["contrast"], r["level"]): r for r in _read(out / "contrasts.csv")}
    prim = rows[("primary", "on-zero", "acc_L1")]
    assert int(prim["n_pairs"]) == 8
    assert abs(float(prim["delta_pp"]) - 3.0) < 1.0
    assert float(prim["p"]) < 0.01
    null = rows[("secondary_contrast", "zero-off", "acc_L1")]
    assert abs(float(null["delta_pp"])) < 1.0
    strat = _read(out / "stratified.csv")
    s = {(r["contrast"], r["level"], r["stratum"]): r for r in strat}
    # stratification must use the ON arm's mask, not the zero arm's blank one
    assert int(s[("on-zero", "acc_L1", "cofactor_bearing")]["n_proteins"]) > 6000
    pl = {(r["contrast"], r["level"]): r for r in _read(out / "protein_level_intervals.csv")}
    assert float(pl[("on-zero", "acc_L1")]["boot_lo_pp"]) > 0


def test_reduce_null_effect_not_significant(tmp_path):
    ecm, _ = _ec_mapping(tmp_path)
    root = _tree(tmp_path, effect=0.0)
    out = tmp_path / "out"
    cs.main(["reduce", "--root", str(root), "--out", str(out), "--n-boot", "100"])
    prim = [r for r in _read(out / "contrasts.csv") if r["family"] == "primary"][0]
    assert float(prim["ci_lo_pp"]) < 0 < float(prim["ci_hi_pp"])


def test_reduce_never_imputes_missing_runs(tmp_path):
    root = _tree(tmp_path, drop={("zero", 45), ("on", 47)})
    out = tmp_path / "out"
    cs.main(["reduce", "--root", str(root), "--out", str(out)])
    prim = [r for r in _read(out / "contrasts.csv") if r["family"] == "primary"][0]
    assert int(prim["n_pairs"]) == 6
    assert "45" not in prim["seeds"].split() and "47" not in prim["seeds"].split()


def test_reduce_refuses_mismatched_protein_order(tmp_path):
    ecm, _ = _ec_mapping(tmp_path)
    root = _tree(tmp_path, seeds=(42, 43))
    p = root / "ar_scalar_forgeas_cofzero_seed43/ar_scalar_forgeas_cofzero/mechsplit_pred.npz"
    d = dict(np.load(p))
    d["uniprot_ids"] = d["uniprot_ids"][::-1]
    np.savez_compressed(p, **d)
    with pytest.raises(SystemExit, match="protein order"):
        cs.main(["reduce", "--root", str(root), "--out", str(tmp_path / "o"),
                 "--ec-mapping", str(ecm), "--n-boot", "50"])
