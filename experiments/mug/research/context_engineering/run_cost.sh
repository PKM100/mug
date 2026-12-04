#!/bin/bash
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env 2>/dev/null; set +a
export GITHUB_TOKEN="$(gh auth token)"
PY=.venv/bin/python3
for gate in flip grounded; do
  for ds in medqa pubmedqa; do
    echo "START cost ${gate} ${ds} $(date +%H:%M:%S)"
    ADP_OUT_TAG="_cost_s1" $PY -u -m research.context_engineering.adaptive_study \
      --dataset "$ds" --n-questions 50 --seed 1 --gate "$gate" \
      --model gpt-4o-mini --throttle 0.3 \
      > "/tmp/cost_${gate}_${ds}.log" 2>&1
    echo "DONE  cost ${gate} ${ds} $(date +%H:%M:%S)"
  done
done
echo "COSTDONE $(date +%H:%M:%S)"
