---
description: Run ruff check --fix and ruff format on staged/touched files only (never the whole repo)
---

Run `ruff check --fix` and `ruff format` on **only the files you are actively touching** — never across the entire repo.

Rules (from `CLAUDE.md` tooling preferences):

- Do not run `ruff format .` or `ruff check --fix .` — repo-wide format runs collide with in-flight training branches and destroy git blame.
- Only operate on (a) files listed in `git diff --name-only --cached`, or (b) files passed as arguments to this command.
- If no files are staged and no arguments are given, stop and ask the user which files to format.

Steps:

1. Identify target files:
   - First check `git diff --name-only --cached` for `.py` files.
   - If empty, check `git diff --name-only` (unstaged but modified) for `.py` files.
   - If still empty, ask the user which files to format.
2. Run `ruff check --fix <files>` on the target list.
3. Run `ruff format <files>` on the target list.
4. Show the resulting `git diff` for the user to review.
5. Do NOT auto-stage or auto-commit the changes — the user reviews and commits themselves.
