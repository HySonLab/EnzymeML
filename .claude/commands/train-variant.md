---
description: Train a specific EnzymeForge variant on a given split and device
argument-hint: <split:standard|mechsplit> <variant:baseline|enzymeforge|enzymeforge_v3_crossattn|enzymeforge_v4|seq_only|mechsplit_robust> <device:cpu|cuda:0|cuda:1>
---

Train an EnzymeForge variant using the canonical command from `CLAUDE.md`.

Arguments (positional):
1. `{split}` — one of `standard`, `mechsplit`
2. `{variant}` — any key in `VARIANT_PRESETS` (see `enzymeforge/models/enzymeforge.py`); common choices: `baseline`, `enzymeforge`, `enzymeforge_v3_crossattn`, `enzymeforge_v4`, `seq_only`, `mechsplit_robust`. Append `_ar` to enable the autoregressive head.
3. `{device}` — e.g. `cpu`, `cuda:0`, `cuda:1`

Before running:

1. Confirm `enzymeforge/configs/enzymeforge_config.yaml` exists.
2. Confirm `data/enzymeforge/processed/` (or the relevant split dir) is populated.
3. If `{device}` starts with `cuda`, run `nvidia-smi` and verify the target GPU has >8 GB free. If not, stop and report.
4. Remind the user that training typically runs for many hours — ask for confirmation before starting unless they have already authorized the long-running job.

Then run:

```bash
python -m enzymeforge.train.train_enzymeforge \
  --config enzymeforge/configs/enzymeforge_config.yaml \
  --split {split} --variant {variant} --device {device}
```

After launch, tail the log file from `enzymeforge/runs/` and summarize the first 5 iterations (loss trend, tokens/sec, peak VRAM). Do NOT block on the full run — hand the job back to the user to monitor.
