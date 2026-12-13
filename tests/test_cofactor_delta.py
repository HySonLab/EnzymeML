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
def _cofstudy_fixtures(tmp_path, ci_lo="-0.3745", boot_lo="-1.2703",
                       sz_holm="0.067", sz_delta="2.0605", osh_delta="0.2219",
                       n_pairs=10):
    """CSVs in the exact shape `cofactor_study.py reduce` emits.

    Values are the ones the completed 50-run study produced, so the guards are
    exercised against the real paragraph rather than invented prose. Changing
    one argument simulates a re-run, which is how the negative controls work.
    """
    seeds = " ".join(str(s) for s in range(42, 52))
    c = tmp_path / "contrasts.csv"
    with c.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "contrast", "level", "n_pairs", "seeds",
                    "delta_pp", "paired_sd_pp", "ci_lo_pp", "ci_hi_pp",
                    "t", "p", "n_positive", "p_holm"])
        w.writerow(["primary", "on-zero", "acc_L1", n_pairs, seeds,
                    "2.2825", "3.7141", ci_lo, "4.9394",
                    "1.9433", "0.0839", 7, "0.0839"])
        w.writerow(["secondary_contrast", "on-shuffle", "acc_L1", n_pairs, seeds,
                    osh_delta, "4.3365", "-2.8802", "3.3240",
                    "0.1618", "0.8750", 5, "1.0"])
        w.writerow(["secondary_contrast", "on-off", "acc_L1", n_pairs, seeds,
                    "2.9181", "6.7949", "-1.9428", "7.7789",
                    "1.3580", "0.2075", 6, "1.0"])
        w.writerow(["secondary_contrast", "zero-off", "acc_L1", n_pairs, seeds,
                    "0.6356", "4.3377", "-2.4674", "3.7386",
                    "0.4634", "0.6541", 5, "1.0"])
        w.writerow(["secondary_contrast", "shuffle-zero", "acc_L1", n_pairs, seeds,
                    sz_delta, "2.0483", "0.5953", "3.5258",
                    "3.1811", "0.0112", 9, sz_holm])
        w.writerow(["secondary_contrast", "noleak-zero", "acc_L1", n_pairs, seeds,
                    "1.5628", "4.3944", "-1.5807", "4.7064",
                    "1.1246", "0.2898", 6, "1.0"])
        w.writerow(["secondary_contrast", "on-noleak", "acc_L1", n_pairs, seeds,
                    "0.7196", "2.3266", "-0.9448", "2.3840",
                    "0.9781", "0.3536", 7, "1.0"])
        w.writerow(["secondary_level", "on-zero", "acc_L2", n_pairs, seeds,
                    "0.2393", "2.5176", "-1.5617", "2.0404",
                    "0.3006", "0.7705", 5, "1.0"])
        w.writerow(["secondary_level", "on-zero", "acc_L3", n_pairs, seeds,
                    "-0.0048", "1.5655", "-1.1246", "1.1151",
                    "-0.0096", "0.9925", 7, "1.0"])
    p = tmp_path / "protein_level_intervals.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["contrast", "level", "delta_pp", "boot_lo_pp",
                    "boot_hi_pp", "n_clusters", "n_seed_pairs"])
        w.writerow(["on-zero", "acc_L1", "2.2825", boot_lo, "6.2633", 222, 10])
        w.writerow(["on-zero", "acc_L2", "0.2393", "-2.4353", "3.0082", 222, 10])
        w.writerow(["on-zero", "acc_L3", "-0.0048", "-1.6075", "1.4514", 222, 10])
    s = tmp_path / "stratified.csv"
    with s.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["contrast", "level", "stratum", "n_proteins", "n_pairs",
                    "delta_pp", "paired_sd_pp"])
        w.writerow(["on-zero", "acc_L1", "cofactor_bearing", 5829, 10,
                    "2.3589", "3.9255"])
        w.writerow(["on-zero", "acc_L1", "cofactor_absent", 480, 10,
                    "1.3542", "2.0489"])
    return c, p, s


@pytest.fixture()
def vpt(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import verify_paper_tables as v
    c, p, s = _cofstudy_fixtures(tmp_path)
    monkeypatch.setattr(v, "COFSTUDY_CONTRASTS", c)
    monkeypatch.setattr(v, "COFSTUDY_PROTEIN_CI", p)
    monkeypatch.setattr(v, "COFSTUDY_STRAT", s)
    v.failures.clear(); v.skipped.clear(); v.checked = 0
    return v, tmp_path


def test_limitation_v_matches_the_reduced_csvs(vpt):
    """Every number the paragraphs quote is in the artifacts they cite."""
    v, _ = vpt
    v.check_cofactor_ablation(verbose=False)
    assert v.failures == []
    assert v.skipped == []
    assert v.checked >= 20


def test_guard_fires_if_the_primary_interval_excludes_zero(vpt, tmp_path):
    """"Not demonstrated" must not survive a re-run that resolves an effect.

    The protocol demonstrates a contribution only when BOTH lower bounds clear
    zero, so the control moves both.
    """
    v, _ = vpt
    _cofstudy_fixtures(tmp_path, ci_lo="0.5000", boot_lo="0.3000")
    v.check_cofactor_ablation(verbose=False)
    assert any("both lower bounds above zero" in f for f in v.failures)


def test_guard_does_not_fire_when_only_one_bound_clears_zero(vpt, tmp_path):
    """One bound above zero is not a demonstration under the protocol."""
    v, _ = vpt
    _cofstudy_fixtures(tmp_path, ci_lo="0.5000")
    v.check_cofactor_ablation(verbose=False)
    assert not any("both lower bounds above zero" in f for f in v.failures)


def test_guard_fires_if_a_secondary_contrast_clears_holm(vpt, tmp_path):
    """shuffle-zero sits at Holm 0.067; a re-run could cross 0.05."""
    v, _ = vpt
    _cofstudy_fixtures(tmp_path, sz_holm="0.0300")
    v.check_cofactor_ablation(verbose=False)
    assert any("Holm p < 0.05" in f for f in v.failures)


def test_guard_fires_if_the_shuffle_reading_inverts(vpt, tmp_path):
    """"A permuted descriptor reproduces most of the difference" is checked."""
    v, _ = vpt
    _cofstudy_fixtures(tmp_path, sz_delta="0.5000", osh_delta="1.8000")
    v.check_cofactor_ablation(verbose=False)
    assert any("reproduces most of" in f for f in v.failures)


def test_guard_fires_if_the_seed_count_changes(vpt, tmp_path):
    """Ten paired seeds are pre-registered; adding or dropping runs must show."""
    v, _ = vpt
    _cofstudy_fixtures(tmp_path, n_pairs=8)
    v.check_cofactor_ablation(verbose=False)
    assert any("different number of pairs" in f for f in v.failures)


def test_absent_artifacts_skip_rather_than_fail(vpt, tmp_path):
    """A checkout without the study skips; it does not report a null."""
    v, _ = vpt
    v.COFSTUDY_CONTRASTS = tmp_path / "nope.csv"
    v.check_cofactor_ablation(verbose=False)
    assert v.failures == [] and len(v.skipped) == 1
