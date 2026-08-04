# Ground-truth results

Recomputed from the saved checkpoints by `scripts/recompute_ground_truth.py`, all methods scored with scikit-learn. Every run reproduces the accuracy logged by its original training run.

## standard

| Model | Acc | mF1 | mF1 lenient | AUROC | acc_L1 | f1_L1 |
|---|---|---|---|---|---|---|
| CLEAN (retrained) | .490 | .332 | — | — | .950 | .950 |
| GraphEC (5-fold) | .320 | .213 | .285 | .941 | .749 | .797 |
| |  |  |  |  |  |  |
| EF baseline | .466±.012 | .297±.011 | .453±.023 | .942±.006 | .930±.010 | .921±.020 |
| EF + G + FA | .503±.024 | .328±.014 | .488±.009 | .944±.005 | .948±.019 | .927±.040 |
| EF + G + AR | .504±.015 | .331±.009 | .492±.009 | .933±.002 | .965±.006 | .969±.012 |
| EF + G + AR + FA | .511±.015 | .329±.009 | .496±.016 | .933±.006 | .972±.007 | .974±.011 |

Best EF variant per column: **Acc** EF + G + AR + FA; **mF1** EF + G + AR; **mF1 lenient** EF + G + AR + FA; **AUROC** EF + G + FA; **acc_L1** EF + G + AR + FA; **f1_L1** EF + G + AR + FA

Constant-predictor floor (largest class in test): acc_L1 0.266, acc_L3 0.118

## mechsplit

| Model | acc_L1 | acc_L2 | acc_L3 | f1_L1 | f1_L2 | f1_L3 | f1_L3 lenient |
|---|---|---|---|---|---|---|---|
| CLEAN (retrained) | .411 | .202 | .108 | .350 | .085 | .038 | — |
| |  |  |  |  |  |  |  |
| EF baseline | .395±.013 | .194±.024 | .121±.014 | .346±.011 | .079±.003 | .041±.001 | .073±.002 |
| EF + AR | .453±.029 | .260±.019 | .140±.012 | .428±.015 | .116±.003 | .045±.005 | .078±.008 |
| EF + AR + FA(sc) | .481±.021 | .274±.015 | .135±.021 | .428±.034 | .109±.014 | .042±.006 | .074±.011 |
| EF + G + FA | .412±.019 | .229±.033 | .135±.029 | .375±.057 | .096±.021 | .044±.008 | .076±.014 |

Best EF variant per column: **acc_L1** EF + AR + FA(sc); **acc_L2** EF + AR + FA(sc); **acc_L3** EF + AR; **f1_L1** EF + AR; **f1_L2** EF + AR; **f1_L3** EF + AR; **f1_L3 lenient** EF + AR

Constant-predictor floor (largest class in test): acc_L1 0.328, acc_L3 0.147
