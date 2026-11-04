#!/usr/bin/env bash
# Kislap full local check: unit tests + end-to-end smoke. Must stay green.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== unit tests =="
python3 -m unittest discover -s tests -v

echo
echo "== end-to-end smoke =="
python3 scripts/smoke.py

echo
echo "ALL GREEN ✅"
