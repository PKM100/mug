#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
export GITHUB_TOKEN=$(gh auth token)
for s in 1 2 3; do
  echo "=== poison sweep seed $s ==="
  .venv/bin/python3 -u -m research.context_engineering.poison_sweep --seed $s --n-questions 100 --tag _4om
done
echo "POISON_ALLDONE"
