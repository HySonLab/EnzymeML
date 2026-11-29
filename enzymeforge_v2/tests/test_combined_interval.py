"""Tests for scripts/combined_interval.py (synthetic data; the real predictions are on Cheaha)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[2] / "scripts" / "combined_interval.py"
_s = importlib.util.spec_from_file_location("combined_interval", _p)
ci = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ci)


def _make(n_clusters=60, per=8, seeds=3, p=0.6, run_sd=0.0, seed=0):
    rng = np.random.default_rng(seed)
    cl = np.repeat(np.arange(n_clusters), per)
    base = rng.random(n_clusters)[cl]
    Y = []
    for _ in range(seeds):
        shift = rng.normal(0, run_sd)
        Y.append((rng.random(len(cl)) < np.clip(p * 2 * base + shift, 0, 1)).astype(float))
    return np.stack(Y), cl


def test_no_seed_variance_matches_cluster_interval():
    Y, cl = _make(seeds=1, seed=1)
    Z = Y.copy()
    r = ci.combined_ci(Y, Z, cl, n_boot=2000)
    assert r["seed_variance"] == "none"
    assert r["se_seed_pp"] == 0.0
    assert abs(r["delta_pp"]) < 1e-9
    assert abs(r["ci_normal_lo_pp"] - r["ci_cluster_lo_pp"]) < 1.0


def test_seed_variance_widens_the_interval():
    Ya, cl = _make(seeds=4, run_sd=0.08, seed=2)
    Yb, _ = _make(seeds=4, run_sd=0.08, seed=3)
    r = ci.combined_ci(Ya, Yb, cl, n_boot=3000)
    w_cl = r["ci_cluster_hi_pp"] - r["ci_cluster_lo_pp"]
    w_nm = r["ci_normal_hi_pp"] - r["ci_normal_lo_pp"]
    assert r["seed_variance"] == "both arms"
    assert r["se_seed_pp"] > 0 and w_nm > w_cl


def test_single_run_arm_is_flagged():
    Ya, cl = _make(seeds=3, run_sd=0.05, seed=4)
    Yb, _ = _make(seeds=1, seed=5)
    r = ci.combined_ci(Ya, Yb, cl, n_boot=1000)
    assert r["seed_variance"] == "arm a only"


def test_delta_is_difference_of_mean_accuracies():
    Ya, cl = _make(seeds=3, seed=6)
    Yb, _ = _make(seeds=2, seed=7)
    r = ci.combined_ci(Ya, Yb, cl, n_boot=500)
    assert abs(r["delta_pp"] - 100 * (Ya.mean() - Yb.mean())) < 1e-9
    assert r["n_seeds_a"] == 3 and r["n_seeds_b"] == 2


def _csv(tmp_path, name, text):
    f = tmp_path / name
    f.write_text(text)
    return str(f)


def test_read_pairs_full_file(tmp_path):
    f = _csv(tmp_path, "a.csv", "split,level,a,b,delta_pp\nmechsplit,acc_L1,x,clean,1.0\n")
    assert ci.read_pairs(f) == [("mechsplit", "acc_L1", "x", "clean")]


def test_read_pairs_fills_missing_columns_from_suffix(tmp_path):
    # the layout of reports/jbhi_revision/seq_only_cluster_ci_4seeds.csv
    f = _csv(tmp_path, "s.csv", "level,b,n_clusters\nacc_L1,clean,222\nacc_L2,ar_baseline,222\n")
    got = ci.read_pairs(f + ":split=mechsplit,a=seq_only_ar")
    assert got == [("mechsplit", "acc_L1", "seq_only_ar", "clean"),
                   ("mechsplit", "acc_L2", "seq_only_ar", "ar_baseline")]


def test_read_pairs_names_the_missing_column(tmp_path):
    import pytest
    f = _csv(tmp_path, "s.csv", "level,b\nacc_L1,clean\n")
    with pytest.raises(SystemExit) as e:
        ci.read_pairs(f)
    assert "split" in str(e.value) and "['split', 'a']" in str(e.value)


def test_repo_pairs_files_are_readable():
    root = Path(__file__).resolve().parents[2] / "reports" / "jbhi_revision"
    full = ci.read_pairs(str(root / "cluster_bootstrap_results.csv"))
    seq = ci.read_pairs(str(root / "seq_only_cluster_ci_4seeds.csv") + ":split=mechsplit,a=seq_only_ar")
    assert len(full) == 51 and len(seq) == 15
    assert len(set(full) | set(seq)) == 66
