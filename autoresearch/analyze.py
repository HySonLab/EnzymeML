"""Quick analysis of autoresearch experiment results.
Usage: python analyze.py
"""

import sys
from pathlib import Path

TSV_PATH = Path(__file__).parent / "results.tsv"

if not TSV_PATH.exists():
    print("No results.tsv found. Run some experiments first!")
    sys.exit(0)

lines = TSV_PATH.read_text().strip().split("\n")
if len(lines) <= 1:
    print("No experiments logged yet (only header row).")
    sys.exit(0)

header = lines[0].split("\t")
rows = [line.split("\t") for line in lines[1:]]

print(f"{'#':>3}  {'commit':>7}  {'val_macro_f1':>12}  {'mem_gb':>6}  {'status':>7}  description")
print("-" * 80)

best_f1 = 0.0
best_idx = -1

for i, row in enumerate(rows):
    commit = row[0] if len(row) > 0 else "?"
    f1 = float(row[1]) if len(row) > 1 else 0.0
    mem = row[2] if len(row) > 2 else "?"
    status = row[3] if len(row) > 3 else "?"
    desc = row[4] if len(row) > 4 else ""
    marker = ""
    if f1 > best_f1 and status == "keep":
        best_f1 = f1
        best_idx = i
        marker = " <-- best"
    print(f"{i+1:>3}  {commit:>7}  {f1:>12.6f}  {mem:>6}  {status:>7}  {desc}{marker}")

print("-" * 80)

keeps = sum(1 for r in rows if len(r) > 3 and r[3] == "keep")
discards = sum(1 for r in rows if len(r) > 3 and r[3] == "discard")
crashes = sum(1 for r in rows if len(r) > 3 and r[3] == "crash")

print(f"Total: {len(rows)} experiments | {keeps} kept | {discards} discarded | {crashes} crashed")
if best_idx >= 0:
    print(f"Best: val_macro_f1={best_f1:.6f} (experiment #{best_idx + 1})")
