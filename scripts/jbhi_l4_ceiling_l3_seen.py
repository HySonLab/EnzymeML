#!/usr/bin/env python3
"""L4 ceiling, seen/unseen-L3 accuracy and the M-CSA cross-link (J-BHI review).

CPU only. Writes new files only, under reports/jbhi_revision/mustfix/l4_l3/
(refuses to overwrite a non-empty directory).

(i)  Closed-set ceiling. Share of MechSplit test proteins whose EC prefix at
     L1..L4 occurs in the training labels, under two rules:
       primary : the test protein's first-listed EC vs training first-listed ECs
                 (the label convention of build_records_from_pickles);
       any     : any of the test protein's ECs vs any training EC.
(ii) Per-subset accuracy for every row/seed with reports/ground_truth/mechsplit/
     <row>_seed<S>_pred.npz, plus CLEAN (clean_pred.npz): acc_L3 on test proteins
     whose primary L3 is seen vs unseen in training, and acc_L4 on proteins whose
     primary L4 is seen. Seed-mean, with a cluster-bootstrap 95% interval
     resampling target-EC (L4) clusters as scripts/cluster_bootstrap.py does.
     Skipped (reported as MISSING) when the prediction files are absent.
(iii) M-CSA cross-link under the EC-join rule: an M-CSA entry is linked to every
     protein that carries the entry's EC among its ECs. Counts entries linked to
     both training and test proteins, their ECs, and the test proteins covered.

Labels: --labels pkl (data/enzymeforge/processed/clean_records.pkl, server) or
--labels csv (CLEAN Training_set.csv + NEW-392.csv + Price-149.csv, laptop).

Usage:
  python scripts/jbhi_l4_ceiling_l3_seen.py --labels pkl
  python scripts/jbhi_l4_ceiling_l3_seen.py --labels csv --skip-preds --out /tmp/l4
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IDS = ROOT / "enzymeforge_v2/ablation/ids"
GT = ROOT / "reports/ground_truth/mechsplit"


def prefix(ec: str, lvl: int) -> str:
    return ".".join(ec.strip().split(".")[:lvl])


def split_ecs(raw: str) -> list[str]:
    return [e.strip() for e in str(raw).split(";") if e.strip()]


def load_labels(source: str) -> dict[str, list[str]]:
    if source == "pkl":
        recs = pickle.load(open(ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb"))
        return {r["entry"]: split_ecs(r["ec"]) for r in recs if "entry" in r and "ec" in r}
    out: dict[str, list[str]] = {}
    for name in ("Training_set.csv", "NEW-392.csv", "Price-149.csv"):
        with open(ROOT / "dataset/ec_numbers" / name) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                out.setdefault(row["Entry"], split_ecs(row["EC number"]))
    return out


def read_ids(p: Path) -> list[str]:
    return [ln.strip() for ln in open(p) if ln.strip()]


def boot_mean(x: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int = 0):
    ids, inv = np.unique(clusters, return_inverse=True)
    k = len(ids)
    s = np.bincount(inv, weights=x, minlength=k)
    c = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    b = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, k, k)
        b[i] = s[j].sum() / c[j].sum()
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", choices=["pkl", "csv"], default="pkl")
    ap.add_argument("--train-ids", default=str(IDS / "train_mechsplit.txt"))
    ap.add_argument("--test-ids", default=str(IDS / "mechsplit.txt"))
    ap.add_argument("--mcsa", default="data/processed/mechsplit/mcsa_entries.json")
    ap.add_argument("--skip-preds", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="reports/jbhi_revision/mustfix/l4_l3")
    args = ap.parse_args()

    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if out.exists() and any(out.iterdir()):
        print(f"REFUSING: {out} exists and is not empty"); return 2
    out.mkdir(parents=True, exist_ok=True)
    summary: list[str] = []

    def say(s: str) -> None:
        print(s, flush=True); summary.append(s)

    lab = load_labels(args.labels)
    train = read_ids(Path(args.train_ids)); test = read_ids(Path(args.test_ids))
    say(f"labels={args.labels} train_ids={Path(args.train_ids).name} n_train={len(train)} n_test={len(test)} overlap={len(set(train) & set(test))}")
    tr = [u for u in train if u in lab]; te = [u for u in test if u in lab]
    say(f"labelled: train {len(tr)}/{len(train)}, test {len(te)}/{len(test)}")

    # (i) ceilings
    with open(out / "ceiling.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["rule", "level", "n_test_labelled", "n_seen", "pct_seen"])
        for rule in ("primary", "any"):
            for lvl in (1, 2, 3, 4):
                if rule == "primary":
                    seen_set = {prefix(lab[u][0], lvl) for u in tr}
                    n = sum(prefix(lab[u][0], lvl) in seen_set for u in te)
                else:
                    seen_set = {prefix(e, lvl) for u in tr for e in lab[u]}
                    n = sum(any(prefix(e, lvl) in seen_set for e in lab[u]) for u in te)
                w.writerow([rule, f"L{lvl}", len(te), n, round(100 * n / len(te), 2)])
                say(f"ceiling {rule} L{lvl}: {n}/{len(te)} = {100 * n / len(te):.2f}%")

    # (iii) M-CSA cross-link (EC-join rule)
    mp = Path(args.mcsa) if Path(args.mcsa).is_absolute() else ROOT / args.mcsa
    if mp.exists():
        entries = json.load(open(mp))
        ec_tr: dict[str, set] = {}; ec_te: dict[str, set] = {}
        for u in tr:
            for e in lab[u]:
                ec_tr.setdefault(e, set()).add(u)
        for u in te:
            for e in lab[u]:
                ec_te.setdefault(e, set()).add(u)
        both = [e for e in entries if ec_tr.get(e["ec_number"].strip()) and ec_te.get(e["ec_number"].strip())]
        ecs = sorted({e["ec_number"].strip() for e in both})
        covered = set().union(*[ec_te[ec] for ec in ecs]) if ecs else set()
        multi = sum(1 for u in covered if len(lab[u]) > 1)
        say(f"mcsa entries={len(entries)}; linked to both sides={len(both)} entries, {len(ecs)} ECs; "
            f"test proteins covered={len(covered)} (multi-EC among them={multi})")
        with open(out / "mcsa_crosslink.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["mcsa_id", "ec", "n_train_proteins", "n_test_proteins"])
            for e in both:
                ec = e["ec_number"].strip()
                w.writerow([e["id"], ec, len(ec_tr[ec]), len(ec_te[ec])])
    else:
        say(f"MISSING mcsa entries file: {mp}")

    # (ii) subset accuracies
    if args.skip_preds:
        say("subset accuracies: SKIPPED (--skip-preds)")
    else:
        import pickle as _p
        ecm = _p.load(open(ROOT / "data/enzymeforge/processed/ec_mapping.pkl", "rb"))
        idx_to_ec = {v: k for k, v in ecm["ec_to_idx"].items()}
        npzs = sorted(GT.glob("*_seed*_pred.npz"))
        if not npzs:
            say(f"MISSING prediction files under {GT}")
        else:
            prim = [lab[u][0] if u in lab else None for u in test]
            y0 = np.load(npzs[0])["targets"]
            y_ec = [idx_to_ec[int(i)] for i in y0]
            mism = sum(1 for a, b in zip(prim, y_ec) if a is not None and a != b)
            say(f"alignment: npz targets vs primary EC of {Path(args.test_ids).name} order: "
                f"n_npz={len(y_ec)} n_ids={len(test)} mismatches={mism}")
            if len(y_ec) != len(test) or mism:
                say("ABORT subset accuracies: prediction order does not match the test id list")
            else:
                tr_l3 = {prefix(lab[u][0], 3) for u in tr}; tr_l4 = {lab[u][0] for u in tr}
                seen3 = np.array([prefix(e, 3) in tr_l3 for e in y_ec])
                seen4 = np.array([e in tr_l4 for e in y_ec])
                clusters = np.array(y_ec)
                say(f"subsets: seen_L3={int(seen3.sum())} unseen_L3={int((~seen3).sum())} seen_L4={int(seen4.sum())}")
                runs: dict[str, list] = {}
                for f in npzs:
                    row = f.name.rsplit("_seed", 1)[0]
                    d = np.load(f)
                    if not np.array_equal(d["targets"], y0):
                        say(f"SKIP {f.name}: targets differ from reference order"); continue
                    runs.setdefault(row, []).append([idx_to_ec[int(i)] for i in d["preds"]])
                cf = GT / "clean_pred.npz"
                if cf.exists():
                    d = np.load(cf, allow_pickle=True)
                    cids = [str(x) for x in d["ids"]]
                    if cids == test:
                        runs["clean"] = [[str(x) for x in d["preds"]]]
                    else:
                        say("SKIP clean: clean_pred.npz id order differs from the test id list")
                else:
                    say("MISSING clean_pred.npz")
                with open(out / "subset_accuracy.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["row", "n_seeds", "subset", "level", "n_proteins", "acc",
                                "ci95_lo", "ci95_hi", "n_clusters", "pred_L4_in_train_frac"])
                    for row, plist in sorted(runs.items()):
                        c3 = np.mean([[prefix(p, 3) == prefix(t, 3) for p, t in zip(pl, y_ec)] for pl in plist], axis=0)
                        c4 = np.mean([[p == t for p, t in zip(pl, y_ec)] for pl in plist], axis=0)
                        intrain = float(np.mean([[p in tr_l4 for p in pl] for pl in plist]))
                        for subset, mask, lvl, c in (("seen_L3", seen3, "L3", c3),
                                                      ("unseen_L3", ~seen3, "L3", c3),
                                                      ("all", np.ones_like(seen3), "L3", c3),
                                                      ("seen_L4", seen4, "L4", c4),
                                                      ("all", np.ones_like(seen4), "L4", c4)):
                            if mask.sum() == 0:
                                continue
                            m, lo, hi, k = boot_mean(c[mask].astype(float), clusters[mask], args.n_boot)
                            w.writerow([row, len(plist), subset, lvl, int(mask.sum()), round(m, 4),
                                        round(lo, 4), round(hi, 4), k, round(intrain, 4)])
                        say(f"{row} ({len(plist)} seeds): L3 seen={c3[seen3].mean():.4f} "
                            f"unseen={c3[~seen3].mean():.4f}; L4 on seen_L4={c4[seen4].mean():.4f}")

    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (out / "summary.txt").write_text(f"git {sha}\ncommand {' '.join(sys.argv)}\n" + "\n".join(summary) + "\n")
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
