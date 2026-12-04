#!/bin/bash
# Leave-one-out reliability estimator: seeds 1-3, both regimes, gpt-4o-mini.
set -e
cd "$(dirname "$0")/../.."
export GITHUB_TOKEN=$(gh auth token)
for ds in medqa pubmedqa; do
  for s in 1 2 3; do
    echo "=== LOO $ds seed $s ==="
    .venv/bin/python3 -m research.context_engineering.loo_study \
      --dataset "$ds" --seed "$s" --n-questions 100 --throttle 0.2
  done
done
echo "ALLDONE $(date +%H:%M:%S)"
