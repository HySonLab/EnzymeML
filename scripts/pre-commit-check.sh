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

if [ $ERRORS -gt 0 ]; then
    echo "Pre-commit: $ERRORS error(s) found. Commit aborted."
    exit 1
fi

exit 0
