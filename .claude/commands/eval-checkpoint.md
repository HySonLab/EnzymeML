---
description: Evaluate a trained checkpoint and summarize the metrics table
argument-hint: <checkpoint_path> [split:standard|mechsplit]
---

Evaluate an EnzymeForge checkpoint using `enzymeforge/evaluate/evaluate.py`.

Arguments:
1. `{checkpoint}` — path to a `.pt` file under `enzymeforge/checkpoints/` or `enzymeforge/runs/`
2. `{split}` — optional, defaults to `standard`. One of `standard`, `mechsplit`.

Steps:

1. Read the checkpoint metadata (training config, variant, best-epoch metrics) with `python -c 'import torch; sd = torch.load("{checkpoint}", map_location="cpu"); print({k: type(v).__name__ for k, v in sd.items()})'`. If the user did not specify `{split}`, infer it from the checkpoint directory name (e.g. `mechsplit_*` → `mechsplit`).
2. Run the evaluation:

```bash
python enzymeforge/evaluate/evaluate.py \
  --checkpoint {checkpoint} --split {split}
```

3. Parse the resulting metrics (accuracy, macro F1, F1-max, top-1/3/5) and render a markdown table. Highlight any regression vs. the numbers recorded in the checkpoint's training metadata.
4. If macro F1 on MechSplit is below 0.50, flag it as a likely regression and recommend running `/diagnose-oom` or inspecting the last training log before trusting the number.
