#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
set -a; . ./.env 2>/dev/null; set +a
export GITHUB_TOKEN=$(gh auth token)
PY=.venv/bin/python3
for seed in 1 2 3; do
  for ds in medqa pubmedqa; do
    echo "=== $ds seed=$seed ==="
    $PY -u -m research.context_engineering.signed_gate_features \
      --dataset "$ds" --seed "$seed" --n-questions 100 2>&1
  done
done
echo "ALLDONE_FEATURES"
