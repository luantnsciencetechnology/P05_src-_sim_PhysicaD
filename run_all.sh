#!/usr/bin/env bash
# Usage: ./run_all.sh [--quick]   (tests, then experiments e01..e10; figures go to figures/*.eps)
set -e
cd "$(dirname "$0")"
python3 -m pytest -q tests
cd experiments
python3 e13_fisher_avg.py "$@"; python3 e13_fisher_avg.py --system B "$@"
for e in e01 e02 e03 e04 e05 e06 e07 e08 e09 e10 e11 e12; do
  echo "== $e"; python3 ${e}_*.py "$@"
done
