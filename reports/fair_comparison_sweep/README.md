# fair_comparison_sweep — NOT the main results

This directory holds the **GraphEC fair-comparison subset** experiment only:
EnzymeForge trained/evaluated on the same ~31k-protein / 276-test-protein
subset as GraphEC, for the head-to-head comparison in Methods/Supplementary.

These `metrics.json` (e.g. `gated_ar_forgeas`: 276 samples, acc 0.348,
acc_L1 0.851, num_train_records 30,998) are a **different, harder setup** and
are NOT the paper's Table 1 numbers. Table 1 (541 test proteins, 66,735 train)
lives in `../ablation_sweep_standard/` and `../reviewer_experiments/all_multiseed_summary.json`.
See `../ARTIFACTS.md`.
