---
description: Run the full EnzymeForge pipeline via scripts/run_all.sh
argument-hint: [--dry-run] [--split standard|mechsplit] [--variant baseline|enzymeforge|enhanced] [--device cpu|cuda:0]
---

Invoke the master orchestration script at `scripts/run_all.sh`.

Default arguments: `--dry-run --split standard --variant baseline --device cpu`.

Steps:

1. If `scripts/run_all.sh` does not exist, stop and tell the user to create it (it is part of the repo hygiene layer).
2. Run:

```bash
bash scripts/run_all.sh {args}
```

3. Stream stdout/stderr and watch for any non-zero exit from a stage. If a stage fails, stop immediately, extract the last 30 lines of output, and propose a minimum-change fix. Do not keep retrying.
4. On success, summarize: (a) which stages ran, (b) where the report landed (`reports/<timestamp>/`), (c) any warnings printed during the run.
