import sys, csv, numpy as np
sys.path.insert(0, "scripts")
import significance_tests as st
from cluster_bootstrap import seed_mean, clusters_from_targets, boot

cf = np.load(st.GT / "mechsplit" / "clean_pred.npz", allow_pickle=True)
order = [str(x) for x in cf["ids"]]
cl = clusters_from_targets("mechsplit")
assert len(order) == len(cl), (len(order), len(cl))
refs = ["clean", "baseline_no_forgeas", "ar_baseline", "ar_scalar_forgeas"]
out = []
for name, path in (("homology_blast", "reports/jbhi_revision/homology/homology_per_protein.csv"),
                   ("knn_esm2_k10", "reports/jbhi_revision/knn_esm2_perprotein.csv")):
    d = {r["id"]: r for r in csv.DictReader(open(path))}
    assert set(order) <= set(d), f"{name}: {len(set(order) - set(d))} ids missing"
    for L in (1, 2, 3):
        a = np.array([float(d[i][f"primary_L{L}"]) for i in order])
        for ref in refs:
            b = seed_mean("mechsplit", ref, f"acc_L{L}")
            x = boot(a, b, cl, 10000, np.random.default_rng(0))
            lo, hi = np.percentile(x, [2.5, 97.5])
            out.append(dict(method=name, level=f"L{L}", ref=ref, method_acc=round(a.mean(), 4),
                            ref_acc=round(b.mean(), 4), delta_pp=round(100 * (a.mean() - b.mean()), 2),
                            ci_lo=round(100 * lo, 2), ci_hi=round(100 * hi, 2), n_clusters=len(np.unique(cl))))
            print(out[-1])
w = csv.DictWriter(open("reports/jbhi_revision/external_cluster_ci.csv", "w", newline=""), fieldnames=list(out[0]))
w.writeheader(); w.writerows(out)
