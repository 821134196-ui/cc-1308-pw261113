#!/usr/bin/env bash
# Run the whole verification suite: unit tests, invariant checks, cleanup demo.
set -euo pipefail
cd "$(dirname "$0")"

echo "== unit tests =="
python3 -m unittest discover -s tests -t . -v

echo
echo "== invariants =="
python3 -m columnar.cli check

echo
echo "== fault cleanup =="
python3 -m columnar.cli faults

echo
echo "== scheme comparison =="
python3 -m columnar.cli demo --verify --repeats 1

echo
echo "all checks passed"
