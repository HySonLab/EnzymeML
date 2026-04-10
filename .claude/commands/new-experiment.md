---
description: Scaffold a new ablation experiment (config + results dir + analysis script)
argument-hint: <experiment_name> [base_config:enzymeforge_config.yaml]
---

Create a new ablation experiment following the "one experiment → one config → one results dir → one analysis script" convention from `CLAUDE.md`.

Arguments:
1. `{experiment_name}` — short kebab-case name, e.g. `active-site-mask`, `3di-prosst5`, `homolog-ec-histogram`.
2. `{base_config}` — optional base YAML to clone. Defaults to `enzymeforge/configs/enzymeforge_config.yaml`.

Steps:

1. **Config**: copy `enzymeforge/configs/{base_config}` → `enzymeforge/configs/{experiment_name}.yaml`. At the top of the new file, add a comment block documenting:
   - The hypothesis this experiment tests (one sentence).
   - Which fields differ from the base config and why.
   - Expected runtime and expected F1 delta from the plan.

2. **Results dir**: `mkdir -p reports/{experiment_name}/`. Add a `reports/{experiment_name}/README.md` with sections: *Hypothesis*, *Config diff*, *Results*, *Interpretation*. Leave the last three empty for the user to fill as the experiment runs.

3. **Analysis script**: create `scripts/analysis_{experiment_name}.py` with this header:

```python
"""Analysis script for the '{experiment_name}' ablation.

Reads training artifacts from reports/{experiment_name}/ and produces figures
and a metrics table in the same directory. Run AFTER training completes.
"""
import argparse
from pathlib import Path

REPORT_DIR = Path("reports") / "{experiment_name}"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # TODO: load checkpoint, run eval, emit figures/tables
    raise NotImplementedError("Fill in analysis logic once training results are in")


if __name__ == "__main__":
    main()
```

4. **Ablation matrix**: open `new_enzyme_function_prediction/CLAUDE.md`, find the "12-Experiment Ablation Matrix" section, and append a row for the new experiment (name, hypothesis, status=`planned`).

5. Print a summary of the four artifacts created and the next command the user should run (typically `/train-variant` with the new config).
