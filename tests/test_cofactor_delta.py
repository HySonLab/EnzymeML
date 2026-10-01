"""Tests for the cofactor-ablation reducers.

These exist so the claim "the reducer was verified" is executable rather than
a sentence in a chat log. Every fixture here is SYNTHETIC and deliberately so:
the point is to inject an effect of known size and location and check that the
reducer recovers it. No number produced by these tests is a measurement of
EnzymeForge and none may be quoted anywhere outside this file.

The real deltas come from reports/cofactor_delta_20260927/ once the runs land.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import cofactor_delta as cd  # noqa: E402
import cofactor_stratified as cs  # noqa: E402

SEEDS = (42, 43, 44)


# --------------------------------------------------------------------------
# cofactor_delta.py — seed-level reduction
# --------------------------------------------------------------------------
def _write_metrics(root: Path, split: str, seed: int, row: str, vals: dict) -> None:
    d = root / f"{split}_seed{seed}" / row
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps({"row_name": row, "eval": {split: vals}}))


def test_paired_sd_recovers_a_known_non_constant_offset(tmp_path):
    """OFF arm is ON shifted by a known per-seed amount; both scales must follow.

    A constant offset would make the paired SD zero and prove nothing, so the
    offsets differ per seed: -3, -1, -2 pp. Mean delta is then +2.00 pp and the
    SD of the three differences is exactly 1.00 pp.
    """
    on_row, off_row = cd.PAIRS["mechsplit"]
    base = {"acc_L1": 0.4806, "acc_L2": 0.2738, "acc_L3": 0.1350}
    offsets = {42: -0.030, 43: -0.010, 44: -0.020}
    for seed in SEEDS:
        _write_metrics(tmp_path, "mechsplit", seed, on_row, base)
        _write_metrics(tmp_path, "mechsplit", seed, off_row,
                       {k: v + offsets[seed] for k, v in base.items()})

    rows, missing = cd.collect(tmp_path)
    got = {r["metric"]: r for r in rows if r["split"] == "mechsplit"}
    for metric in ("acc_L1", "acc_L2", "acc_L3"):
        r = got[metric]
        assert r["n_paired_seeds"] == 3
        assert r["delta_pp"] == pytest.approx(2.00, abs=1e-9)
        assert r["paired_sd_pp"] == pytest.approx(1.00, abs=1e-9)
        assert r["delta_over_paired_sd"] == pytest.approx(2.00, abs=1e-9)
        # per-seed deltas are the negated offsets, in pp
        for seed in SEEDS:
            assert r[f"delta_seed{seed}_pp"] == pytest.approx(-offsets[seed] * 100, abs=1e-9)
    # the standard pair was never written, so it must be reported missing
    assert len(missing) == 6
    assert all("standard_seed" in m for m in missing)


def test_paired_mean_equals_the_pooled_point_estimate(tmp_path):
    """The two scales must never disagree about the point estimate itself."""
    on_row, off_row = cd.PAIRS["mechsplit"]
    rng = np.random.default_rng(7)
    for seed in SEEDS:
        on = {k: float(v) for k, v in zip(("acc_L1", "acc_L2", "acc_L3"),
                                          rng.uniform(0.2, 0.6, 3))}
        off = {k: float(v) for k, v in zip(("acc_L1", "acc_L2", "acc_L3"),
                                           rng.uniform(0.2, 0.6, 3))}
        _write_metrics(tmp_path, "mechsplit", seed, on_row, on)
        _write_metrics(tmp_path, "mechsplit", seed, off_row, off)

    for r in cd.collect(tmp_path)[0]:
        if r["n_paired_seeds"] != 3:
            continue
        per_seed = [r[f"delta_seed{s}_pp"] for s in SEEDS]
        assert r["delta_pp"] == pytest.approx(float(np.mean(per_seed)), abs=1e-9)


def test_an_incomplete_pair_yields_no_delta(tmp_path):
    """Two of three seeds must report MISSING, never a two-seed delta."""
    on_row, off_row = cd.PAIRS["mechsplit"]
    base = {"acc_L1": 0.48, "acc_L2": 0.27, "acc_L3": 0.13}
    for seed in (42, 43):
        _write_metrics(tmp_path, "mechsplit", seed, on_row, base)
        _write_metrics(tmp_path, "mechsplit", seed, off_row, base)

    rows, missing = cd.collect(tmp_path)
    mech = [r for r in rows if r["split"] == "mechsplit"]
    assert all(r["delta_pp"] is None for r in mech)
    assert all(r["paired_sd_pp"] is None for r in mech)
    assert all(r["n_paired_seeds"] == 2 for r in mech)
    assert f"mechsplit_seed44/{on_row}" in missing


# --------------------------------------------------------------------------
# cofactor_stratified.py — stratified and protein-paired reduction
# --------------------------------------------------------------------------
@pytest.fixture
def fake_ec_mapping(tmp_path, monkeypatch):
    """A 12-class EC vocabulary over 3 L1 groups, enough to exercise acc_L*."""
    proc = tmp_path / "proc"
    proc.mkdir()
    ecs = [f"{a}.{b}.{c}.1" for a in (1, 2, 3) for b in (1, 2) for c in (1, 2)]
    with open(proc / "ec_mapping.pkl", "wb") as fh:
        pickle.dump({"ec_to_idx": {e: i for i, e in enumerate(ecs)},
                     "num_classes": len(ecs)}, fh)
    monkeypatch.setattr(cs, "PROC", proc)
    return len(ecs)


def test_stratification_localises_an_injected_effect(tmp_path, fake_ec_mapping, capsys):
    """Inject a gain ONLY on cofactor-bearing proteins and require it to land there.

    This is the property the stratified read exists for: a pooled delta diluted
    by proteins the cofactor branch cannot act on. The absent subset must come
    back exactly flat, since not one of its predictions differs between arms.
    """
    n_classes = fake_ec_mapping
    on_row, off_row = cs.PAIRS["mechsplit"]
    dst = tmp_path / "run" / "stratified" / "mechsplit"
    dst.mkdir(parents=True)

    rng = np.random.default_rng(0)
    n = 800
    mask = rng.random(n) < 0.6
    np.savez_compressed(dst / "eval_index.npz", cofactor_present=mask,
                        uniprot_ids=np.array([f"P{i:05d}" for i in range(n)]))
    y = rng.integers(0, n_classes, n).astype(np.int32)
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        corr_off = r.random(n) < 0.40
        corr_on = corr_off | ((r.random(n) < 0.10) & mask)
        for row, corr in ((on_row, corr_on), (off_row, corr_off)):
            pred = np.where(corr, y, (y + 1) % n_classes).astype(np.int32)
            np.savez_compressed(dst / f"{row}_seed{seed}_pred.npz", preds=pred, targets=y)

    assert cs.main(["reduce", "--run-dir", str(tmp_path / "run"),
                    "--split", "mechsplit"]) == 0
    out = capsys.readouterr().out
    absent = [ln for ln in out.splitlines()
              if ln.startswith("cofactor_absent") and "acc_L1" in ln]
    bearing = [ln for ln in out.splitlines()
               if ln.startswith("cofactor_bearing") and "acc_L1" in ln]
    assert len(absent) == 1 and len(bearing) == 1
    # arms are prediction-identical off the mask, so the delta must be exactly 0
    assert "+0.00" in absent[0]
    # and strictly positive where the effect was injected
    bearing_delta = float(bearing[0].split()[5])
    assert bearing_delta > 0.5


def test_arms_scored_on_different_targets_is_an_error(tmp_path, fake_ec_mapping):
    """A silent target mismatch would corrupt every paired statistic."""
    n_classes = fake_ec_mapping
    on_row, off_row = cs.PAIRS["mechsplit"]
    dst = tmp_path / "run" / "stratified" / "mechsplit"
    dst.mkdir(parents=True)
    n = 50
    np.savez_compressed(dst / "eval_index.npz",
                        cofactor_present=np.ones(n, dtype=bool),
                        uniprot_ids=np.array([f"P{i:05d}" for i in range(n)]))
    y = np.arange(n, dtype=np.int32) % n_classes
    for seed in SEEDS:
        np.savez_compressed(dst / f"{on_row}_seed{seed}_pred.npz", preds=y, targets=y)
        np.savez_compressed(dst / f"{off_row}_seed{seed}_pred.npz",
                            preds=y, targets=(y + 1) % n_classes)
    with pytest.raises(AssertionError, match="different targets"):
        cs.main(["reduce", "--run-dir", str(tmp_path / "run"), "--split", "mechsplit"])


@pytest.mark.parametrize("b,c,expected", [
    (0, 0, None),        # no discordant pairs: undefined, not 1.0
    (5, 0, 0.0625),      # 2 * (1/2)^5
    (1, 1, 1.0),         # symmetric
    (10, 0, 0.001953125),
])
def test_mcnemar_exact_matches_the_binomial(b, c, expected):
    got = cs._mcnemar_exact(b, c)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected, rel=1e-12)


# --------------------------------------------------------------------------
# verify_paper_tables.check_cofactor_ablation — the guards on limitation (v)
# --------------------------------------------------------------------------
def _cofactor_fixtures(tmp_path, absent_l1="5.62", l1_multiple="1.0976"):
    """CSVs in the exact shape the two reducers emit.

    Values are the ones the completed MechSplit run produced, so the guard is
    exercised against the real paragraph rather than invented prose. Changing
    a value here simulates a re-run, which is how the negative controls work.
    """
    d = tmp_path / "cofactor_delta.csv"
    with d.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "metric", "n_paired_seeds", "on_mean", "off_mean",
                    "delta_pp", "pooled_sd_pp", "delta_over_pooled_sd",
                    "paired_sd_pp", "delta_over_paired_sd",
                    "delta_seed42_pp", "delta_seed43_pp", "delta_seed44_pp"])
        w.writerow(["mechsplit", "acc_L1", 3, 0.4636, 0.4299, 3.3700, 3.07,
                    l1_multiple, 2.82, 1.1950, 2.52, 1.08, 6.51])
        w.writerow(["mechsplit", "acc_L2", 3, 0.2560, 0.2346, 2.1467, 2.81,
                    0.7640, 4.29, 0.5004, -0.35, -0.32, 7.10])
        w.writerow(["mechsplit", "acc_L3", 3, 0.1262, 0.1405, -1.4433, 1.84,
                    -0.7844, 2.48, -0.5820, -2.76, -2.98, 1.43])
    s = tmp_path / "cofactor_stratified.csv"
    with s.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "stratum", "n", "metric", "n_paired_seeds",
                    "on_mean", "off_mean", "delta_pp", "pooled_sd_pp",
                    "delta_over_pooled_sd", "paired_sd_pp", "delta_over_paired_sd"])
        w.writerow(["mechsplit", "all", 6309, "acc_L1", 3, 0.4636, 0.4299,
                    3.37, 3.07, 1.10, 2.82, 1.20])
        w.writerow(["mechsplit", "cofactor_bearing", 5829, "acc_L1", 3, 0.4617,
                    0.4298, 3.19, 3.52, 0.90, 3.76, 0.85])
        w.writerow(["mechsplit", "cofactor_absent", 480, "acc_L1", 3, 0.4868,
                    0.4306, absent_l1, 4.90, 1.15, 8.97, 0.63])
    m = tmp_path / "cofactor_stratified_mcnemar.csv"
    with m.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "stratum", "n", "on_only_correct",
                    "off_only_correct", "p_exact"])
        w.writerow([43, "cofactor_bearing", 5829, 735, 738, 0.9584])
        w.writerow([43, "cofactor_absent", 480, 91, 20, 0.0])
    return d, s, m


@pytest.fixture()
def vpt(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import verify_paper_tables as v
    d, s, m = _cofactor_fixtures(tmp_path)
    monkeypatch.setattr(v, "COFACTOR_DELTA_CSV", d)
    monkeypatch.setattr(v, "COFACTOR_STRAT_CSV", s)
    monkeypatch.setattr(v, "COFACTOR_MCNEMAR_CSV", m)
    v.failures.clear(); v.skipped.clear(); v.checked = 0
    return v, tmp_path


def test_limitation_v_matches_the_reduced_csvs(vpt):
    """Every number the paragraph quotes is in the artifacts it cites."""
    v, _ = vpt
    v.check_cofactor_ablation(verbose=False)
    assert v.failures == []
    assert v.skipped == []
    assert v.checked >= 20


def test_guard_fires_if_a_rerun_clears_two_pooled_sd(vpt, tmp_path):
    """The null claim must not survive a re-run that resolves an effect."""
    v, _ = vpt
    _cofactor_fixtures(tmp_path, l1_multiple="2.4")
    v.check_cofactor_ablation(verbose=False)
    assert any("clears two pooled SD" in f for f in v.failures)


def test_guard_fires_if_the_specificity_claim_inverts(vpt, tmp_path):
    """'no smaller where no cofactor exists' must be checked, not asserted."""
    v, _ = vpt
    _cofactor_fixtures(tmp_path, absent_l1="1.00")
    v.check_cofactor_ablation(verbose=False)
    assert any("no smaller on the cofactor-absent subset" in f for f in v.failures)


def test_absent_artifacts_skip_rather_than_fail(vpt, tmp_path):
    """A checkout without the run directory skips; it does not report a null."""
    v, _ = vpt
    v.COFACTOR_DELTA_CSV = tmp_path / "nope.csv"
    v.check_cofactor_ablation(verbose=False)
    assert v.failures == [] and len(v.skipped) == 1
