# Paper tables under both macro-F1 conventions

Rebuilt from 60 re-evaluated checkpoints (seeds [42, 43, 44]).

`ytrue` = average over classes present in y_true only (the current repo
convention, which reproduces the published numbers). `union` = average
over y_true ∪ y_pred (sklearn default) — the like-for-like value against
CLEAN, which is already union-scored.

## standard split

| Model | Acc | mF1 (ytrue) | mF1 (union) | acc_L1 | f1_L1 (ytrue) | f1_L1 (union) | f1_L2 (ytrue) | f1_L2 (union) | f1_L3 (ytrue) | f1_L3 (union) |
|---|---|---|---|---|---|---|---|---|---|---|
| CLEAN (union-scored) | 0.490 | 0.332 | 0.332 | 0.950 | 0.950 | 0.950 | 0.811 | 0.811 | 0.732 | 0.732 |
| GraphEC (5-fold) | 0.320 | 0.285 | 0.213 | 0.749 | — | — | — | — | — | — |
| EF baseline | 0.466±0.012 | 0.453±0.023 | 0.297±0.011 | 0.930±0.010 | 0.921±0.020 | 0.921±0.020 | 0.813±0.019 | 0.721±0.012 | 0.734±0.012 | 0.630±0.017 |
| EF + G + FA | 0.503±0.024 | 0.488±0.009 | 0.328±0.014 | 0.948±0.019 | 0.927±0.040 | 0.927±0.040 | 0.836±0.043 | 0.727±0.043 | 0.782±0.023 | 0.690±0.031 |
| EF + G + AR | 0.504±0.015 | 0.492±0.009 | 0.331±0.009 | 0.965±0.006 | 0.969±0.012 | 0.969±0.012 | 0.858±0.011 | 0.762±0.041 | 0.782±0.007 | 0.718±0.018 |
| EF + G + AR + FA | 0.511±0.015 | 0.496±0.016 | 0.329±0.009 | 0.972±0.007 | 0.974±0.011 | 0.974±0.011 | 0.847±0.022 | 0.757±0.006 | 0.795±0.034 | 0.720±0.030 |

### Convention gap (ytrue − union), EF rows

| Model | mF1 | f1_L1 | f1_L2 | f1_L3 |
|---|---|---|---|---|
| EF baseline | +15.6 pp | +0.0 pp | +9.3 pp | +10.3 pp |
| EF + G + FA | +16.0 pp | +0.0 pp | +10.9 pp | +9.2 pp |
| EF + G + AR | +16.1 pp | +0.0 pp | +9.7 pp | +6.4 pp |
| EF + G + AR + FA | +16.7 pp | +0.0 pp | +8.9 pp | +7.5 pp |


## mechsplit split

| Model | Acc | mF1 (ytrue) | mF1 (union) | acc_L1 | f1_L1 (ytrue) | f1_L1 (union) | f1_L2 (ytrue) | f1_L2 (union) | f1_L3 (ytrue) | f1_L3 (union) |
|---|---|---|---|---|---|---|---|---|---|---|
| CLEAN (union-scored) | 0.003 | 0.002 | 0.002 | 0.411 | 0.350 | 0.350 | 0.085 | 0.085 | 0.038 | 0.038 |
| EF baseline | 0.003±0.000 | 0.005±0.002 | 0.002±0.001 | 0.395±0.013 | 0.346±0.011 | 0.346±0.011 | 0.098±0.004 | 0.079±0.003 | 0.073±0.002 | 0.041±0.001 |
| EF + AR | 0.003±0.000 | 0.008±0.003 | 0.003±0.001 | 0.453±0.029 | 0.428±0.015 | 0.428±0.015 | 0.139±0.006 | 0.116±0.003 | 0.078±0.008 | 0.045±0.005 |
| EF + AR + FA(sc) | 0.003±0.000 | 0.008±0.004 | 0.003±0.001 | 0.481±0.021 | 0.428±0.034 | 0.428±0.034 | 0.130±0.015 | 0.109±0.014 | 0.074±0.011 | 0.042±0.006 |
| EF + G + FA | 0.002±0.001 | 0.005±0.003 | 0.002±0.001 | 0.412±0.019 | 0.375±0.057 | 0.375±0.057 | 0.114±0.025 | 0.096±0.021 | 0.076±0.014 | 0.044±0.008 |

### Convention gap (ytrue − union), EF rows

| Model | mF1 | f1_L1 | f1_L2 | f1_L3 |
|---|---|---|---|---|
| EF baseline | +0.3 pp | +0.0 pp | +1.8 pp | +3.1 pp |
| EF + AR | +0.5 pp | +0.0 pp | +2.3 pp | +3.4 pp |
| EF + AR + FA(sc) | +0.6 pp | +0.0 pp | +2.1 pp | +3.2 pp |
| EF + G + FA | +0.3 pp | +0.0 pp | +1.8 pp | +3.2 pp |
