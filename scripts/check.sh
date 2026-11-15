#!/usr/bin/env bash
# Kislap full local check: unit tests + lint + end-to-end smoke. Must stay green.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== syntax =="
python3 -m compileall -q kislap tests scripts >/dev/null
echo "ok"

echo
echo "== lint (pyflakes, optional) =="
if python3 -m pyflakes --version >/dev/null 2>&1; then
  python3 -m pyflakes kislap tests scripts
  echo "ok"
else
  echo "skipped (pip3 install --user pyflakes)"
fi

echo
echo "== unit tests =="
python3 -m unittest discover -s tests -v

echo
echo "== end-to-end smoke =="
python3 scripts/smoke.py

echo
echo "ALL GREEN ✅"
