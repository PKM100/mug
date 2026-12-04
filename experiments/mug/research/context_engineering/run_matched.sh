#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
set -a; . ./.env 2>/dev/null; set +a
export GITHUB_TOKEN=$(gh auth token)
PY=.venv/bin/python3
for seed in 1 2 3; do
  for variant in pubmedqa_nogold medqa_gold; do
    echo "=== $variant seed=$seed ==="
    $PY -u -m research.context_engineering.matched_pool_study \
      --variant "$variant" --n-questions 100 --seed "$seed" --tag _4om 2>&1
  done
done
echo "ALLDONE_MATCHED"
