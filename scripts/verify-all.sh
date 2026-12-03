#!/usr/bin/env bash
set -euo pipefail

echo "[verify] 1/4 Type-checking TypeScript..."
npm run lint

echo "[verify] 2/4 Running Node.js integration & pipeline test suite..."
npm test

echo "[verify] 3/4 Building frontend bundle..."
npm run build

echo "[verify] 4/4 Checking standalone Python toolkit (vtf/tests)..."
if python3 -c "import pytest, PIL, numpy" >/dev/null 2>&1; then
  pytest vtf/tests
else
  if [ "${REQUIRE_PYTHON_SUITE:-0}" = "1" ]; then
    echo "[verify] ERROR: Python dependencies (pytest, pillow, numpy) missing while REQUIRE_PYTHON_SUITE=1" >&2
    exit 1
  fi
  echo "[verify] Skipping pytest vtf/tests (install requirements.txt or run inside Docker to enable)"
fi

echo "[verify] All verification checks passed."
