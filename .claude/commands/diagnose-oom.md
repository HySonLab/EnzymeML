---
description: Triage an OOM from a recent training run and propose minimum-change fixes
argument-hint: [run_dir_or_log_path]
---

Diagnose a CUDA out-of-memory (OOM) failure in a recent EnzymeForge training run and propose the smallest possible mitigation.

Optional argument: path to a specific `enzymeforge/runs/<run_id>/` or log file. If omitted, default to the most recently modified directory under `enzymeforge/runs/`.

Steps:

1. **Find the log** — identify the most recent training stderr/stdout log under `enzymeforge/runs/`. Grep for `CUDA out of memory`, `OutOfMemoryError`, or `torch.cuda.OutOfMemoryError`.
2. **Extract context** — grab the 20 lines preceding the OOM (batch index, sequence lengths if logged, peak VRAM reported by the training loop).
3. **Read the active config** — the training script typically dumps its resolved config to `run_dir/config.yaml` or prints it at startup. Identify current values for: `train.batch_size`, `train.grad_accum_steps`, `model.gearnet_steps`, `model.embed_dim`, and any max-length / padding settings in `enzymeforge/train/data_loader_ec.py`.
4. **Propose fixes in this strict order** (stop at the first one that plausibly fits within memory):
   - Reduce `train.batch_size` by a factor of 2 and double `train.grad_accum_steps` to keep the effective batch size constant.
   - Reduce `model.gearnet_steps` from 3 → 1 (only applies to `enhanced` variant).
   - Cap sequence length in the data loader (add a `max_len` argument if missing).
   - Switch to mixed precision (`torch.cuda.amp.autocast`) if not already on.
   - Reduce `model.embed_dim` (last resort — this changes the model capacity).
5. **Never** propose switching to a smaller model checkpoint or dropping features as a first response. Those are big changes; batch/accum is always the right first lever.
6. Return findings as a short markdown report with: symptom, config snapshot, ordered fix list, exact command to retry with the top-ranked fix applied.
