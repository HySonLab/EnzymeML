# Standard-split test set, partitioned by input provenance

Recomputed from the saved per-protein predictions in
`reports/ground_truth/standard/` by
`scripts/analysis_test_subset_sensitivity.py`. EF rows are
mean±std over seeds 42/43/44; CLEAN is a single run. Macro F1
averages over `y_true ∪ y_pred` (scikit-learn default), as in
main-text Table 1.

## all (541) — 541 proteins

| Model | Acc | mF1 | acc_L1 | f1_L1 |
|---|---|---|---|---|
| CLEAN | 0.490 | 0.332 | 0.950 | 0.950 |
| EF baseline | 0.466±0.012 | 0.297±0.011 | 0.930±0.010 | 0.921±0.020 |
| EF + G + FA | 0.503±0.024 | 0.328±0.014 | 0.948±0.019 | 0.927±0.040 |
| EF + G + AR | 0.504±0.015 | 0.331±0.009 | 0.965±0.006 | 0.969±0.012 |
| EF + G + AR + FA | 0.511±0.015 | 0.329±0.009 | 0.972±0.007 | 0.974±0.011 |

EF + G + AR + FA vs CLEAN: accuracy +2.1 pp, macro_f1 -0.2 pp, acc_L1 +2.2 pp, f1_L1 +2.4 pp

## NEW-392 (AlphaFold + cofactors) — 392 proteins

| Model | Acc | mF1 | acc_L1 | f1_L1 |
|---|---|---|---|---|
| CLEAN | 0.526 | 0.388 | 0.957 | 0.935 |
| EF baseline | 0.538±0.009 | 0.372±0.007 | 0.959±0.016 | 0.942±0.033 |
| EF + G + FA | 0.563±0.017 | 0.397±0.010 | 0.968±0.014 | 0.969±0.009 |
| EF + G + AR | 0.563±0.010 | 0.403±0.013 | 0.972±0.004 | 0.967±0.017 |
| EF + G + AR + FA | 0.565±0.008 | 0.402±0.006 | 0.979±0.006 | 0.980±0.008 |

EF + G + AR + FA vs CLEAN: accuracy +3.9 pp, macro_f1 +1.4 pp, acc_L1 +2.2 pp, f1_L1 +4.5 pp

## Price-149 (ESMFold + zero cofactors) — 149 proteins

| Model | Acc | mF1 | acc_L1 | f1_L1 |
|---|---|---|---|---|
| CLEAN | 0.396 | 0.197 | 0.933 | 0.937 |
| EF baseline | 0.275±0.024 | 0.142±0.018 | 0.852±0.018 | 0.839±0.015 |
| EF + G + FA | 0.345±0.046 | 0.180±0.016 | 0.895±0.032 | 0.828±0.111 |
| EF + G + AR | 0.349±0.036 | 0.183±0.009 | 0.946±0.012 | 0.949±0.015 |
| EF + G + AR + FA | 0.369±0.034 | 0.186±0.017 | 0.955±0.010 | 0.952±0.018 |

EF + G + AR + FA vs CLEAN: accuracy -2.7 pp, macro_f1 -1.1 pp, acc_L1 +2.2 pp, f1_L1 +1.4 pp
