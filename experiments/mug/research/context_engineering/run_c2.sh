#!/bin/bash
# Comprehensive C2 (grounded gate) experiment, resumable + sleep-tolerant.
# Runs on gpt-4o-mini (logprobs). Skips any run whose output already has 300 rows.
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env 2>/dev/null; set +a
export GITHUB_TOKEN="$(gh auth token)"
PY=.venv/bin/python3
RES=research/context_engineering/results

run_one () {
  local gate="$1" suf="$2" ds="$3" seed="$4"
  local out="$RES/adaptive_${ds}${suf}_4om_s${seed}.jsonl"
  local have=0
  [ -f "$out" ] && have=$(grep -c '' "$out" 2>/dev/null || echo 0)
  if [ "$have" -ge 300 ]; then
    echo "SKIP ${gate} ${ds} s${seed} (already ${have} rows)"
    return
  fi
  echo "START ${gate} ${ds} s${seed} $(date +%H:%M:%S)"
  ADP_OUT_TAG="_4om_s${seed}" $PY -u -m research.context_engineering.adaptive_study \
    --dataset "$ds" --n-questions 100 --seed "$seed" --gate "$gate" \
    --model gpt-4o-mini --throttle 0.3 \
    > "/tmp/c2_${gate}_${ds}_s${seed}.log" 2>&1
  echo "DONE  ${gate} ${ds} s${seed} $(date +%H:%M:%S)"
}

# 1) grounded gate (the C2) — full 3 seeds, both datasets
for seed in 1 2 3; do
  for ds in medqa pubmedqa; do
    run_one grounded _grounded "$ds" "$seed"
  done
done

# 2) fill logit_shift + flip seeds 2,3 for 3-seed significance (seed1 already done)
for seed in 2 3; do
  for ds in medqa pubmedqa; do
    run_one logit_shift _shift "$ds" "$seed"
    run_one flip _flip "$ds" "$seed"
  done
done

echo "ALLDONE $(date +%H:%M:%S)"
