#!/usr/bin/env bash
# Pre-commit check script for EnzymeForge.
# Install: ln -sf ../../scripts/pre-commit-check.sh .git/hooks/pre-commit
#
# Checks:
#   1. No .env or credential files staged
#   2. No repo-wide ruff format/fix in staged files
#   3. seed_everything() present in modified train*.py files
#   4. No numpy>=2 in modified pyproject.toml
#   5. ruff check on staged .py files
#   6. verify_paper_tables.py when any paper source is staged

set -euo pipefail

STAGED=$(git diff --cached --name-only --diff-filter=ACM)
ERRORS=0

# 1. Reject .env / credential files
CRED_FILES=$(echo "$STAGED" | grep -E '\.env$|credentials\.json$|\.pem$|\.key$' || true)
if [ -n "$CRED_FILES" ]; then
    echo "ERROR: Credential/secret files staged:"
    echo "$CRED_FILES"
    ERRORS=$((ERRORS + 1))
fi

# 2. Warn if anything that launches training lacks seed_everything.
#    This matched only train*.py for most of the project's life, which is
#    exactly how ablation/run_sweep.py -- the driver behind every number in
#    the paper -- shipped seeding only its train/val partition and never
#    torch's generators. Any file that builds an optimiser or a DataLoader is
#    a training entry point regardless of what it is called.
TRAIN_FILES=$(echo "$STAGED" | grep -E '\.py$' || true)
for f in $TRAIN_FILES; do
    [ -f "$f" ] || continue
    if grep -qE 'torch\.optim\.|DataLoader\(' "$f" \
       && ! grep -q 'seed_everything' "$f"; then
        echo "WARNING: $f drives training but does not call seed_everything()"
    fi
done

# 3. Check pyproject.toml for numpy>=2
if echo "$STAGED" | grep -q 'pyproject.toml'; then
    if git diff --cached -- pyproject.toml | grep -qE '^\+.*numpy[>= ]*2'; then
        echo "ERROR: pyproject.toml bumps numpy to >=2.0 (breaks torch/rdkit)"
        ERRORS=$((ERRORS + 1))
    fi
fi

# 4. Run ruff on staged .py files
PY_FILES=$(echo "$STAGED" | grep '\.py$' || true)
if [ -n "$PY_FILES" ]; then
    if command -v ruff &>/dev/null; then
        if ! echo "$PY_FILES" | xargs ruff check --quiet 2>/dev/null; then
            echo "ERROR: ruff check failed on staged files"
            ERRORS=$((ERRORS + 1))
        fi
    fi
fi

# 5. Re-derive every guarded paper number whenever paper source is staged.
#    Rounds 1-4 of the paper/code audit each found defects in the previous
#    round's fixes, because a corrected number in one section could drift from
#    its artifact -- or from the same number in another section -- with nothing
#    to notice. This is the mechanical guard that breaks that cycle, so it is
#    an error and not a warning.
#    The verifier itself is in the trigger list: a change that breaks it would
#    otherwise land unchecked and every later commit would pass vacuously.
PAPER_FILES=$(echo "$STAGED" | grep -E '^paper(_bmc)?/(main|supplementary)\.tex$|^paper(_bmc)?/sections/.*\.tex$|^paper/scripts/(make_docx|update_revised_docx)\.py$|^scripts/verify_paper_tables\.py$' || true)
if [ -n "$PAPER_FILES" ]; then
    if [ -d reports/ground_truth ]; then
        echo "Paper source staged; re-deriving guarded numbers..."
        if ! python scripts/verify_paper_tables.py; then
            echo "ERROR: verify_paper_tables.py failed. The manuscript has"
            echo "       drifted from reports/. Fix the paper (or recompute the"
            echo "       artifact and say so in the commit message)."
            ERRORS=$((ERRORS + 1))
        fi
    else
        echo "WARNING: reports/ground_truth missing; paper numbers unverified"
    fi
fi

if [ $ERRORS -gt 0 ]; then
    echo "Pre-commit: $ERRORS error(s) found. Commit aborted."
    exit 1
fi

exit 0
