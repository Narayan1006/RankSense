#!/usr/bin/env bash
# Verification script for Linux / macOS / WSL / CI
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -d ".venv" ]; then
  echo "[verify] Creating .venv ..."
  python3 -m venv .venv
fi

VENV_PY="$REPO_ROOT/.venv/bin/python"
VENV_ALEMBIC="$REPO_ROOT/.venv/bin/alembic"

echo "[verify] Installing CPU PyTorch and project dependencies ..."
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
"$VENV_PY" -m pip install -e ".[dev]"

export DATABASE_URL="sqlite:///./verify_ranksense.db"
export JWT_SECRET_KEY="verify-script-temporary-secret-32chars-min"

cleanup() {
  rm -f "$REPO_ROOT/verify_ranksense.db"
}
trap cleanup EXIT

echo "[verify] Running Alembic upgrade -> downgrade -> upgrade ..."
"$VENV_ALEMBIC" upgrade head
"$VENV_ALEMBIC" downgrade base
"$VENV_ALEMBIC" upgrade head

echo "[verify] Running idempotent seed script twice ..."
"$VENV_PY" -m ranksense.db.seed
"$VENV_PY" -m ranksense.db.seed

echo "[verify] Running full test suite ..."
TEST_LOG="$(mktemp)"
"$VENV_PY" -m unittest discover -s tests -v 2>&1 | tee "$TEST_LOG"

NON_TORCH_SKIPS=$(grep -E "\.\.\. skipped '" "$TEST_LOG" | grep -vi "torch" || true)
rm -f "$TEST_LOG"

if [ -n "$NON_TORCH_SKIPS" ]; then
  echo "[verify] ERROR: Found non-torch skipped tests:"
  echo "$NON_TORCH_SKIPS"
  exit 1
fi

echo "[verify] Summary: All tests passed with 0 non-torch skips."
