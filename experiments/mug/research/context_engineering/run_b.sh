#!/bin/bash
# (B) revision experiments from the 3-model review, resumable + sleep-tolerant.
# Priorities:
#   1. Power the C2 inversion  -> grounded gate, extra seeds 4-8 (more moved qs).
#   2. Within-model ablation   -> verbalized + consistency on gpt-4o-mini
#      (so Table 1 is single-model, fixing the Claude-vs-4om conflation).
#   3. Second-model robustness -> flip + grounded on gpt-4o (mechanism not 4om-specific).
# Skips any run whose output already has 300 rows. gpt-4o-mini exposes logprobs.
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env 2>/dev/null; set +a
export GITHUB_TOKEN="$(gh auth token)"
PY=.venv/bin/python3
RES=research/context_engineering/results

# args: gate suffix dataset seed model tag
run_one () {
  local gate="$1" suf="$2" ds="$3" seed="$4" model="$5" tag="$6"
  local out="$RES/adaptive_${ds}${suf}${tag}.jsonl"
  local have=0
  [ -f "$out" ] && have=$(grep -c '' "$out" 2>/dev/null || echo 0)
  if [ "$have" -ge 300 ]; then
    echo "SKIP ${gate} ${ds} s${seed} ${model} (already ${have} rows)"
    return
  fi
  echo "START ${gate} ${ds} s${seed} ${model} $(date +%H:%M:%S)"
  ADP_OUT_TAG="${tag}" $PY -u -m research.context_engineering.adaptive_study \
    --dataset "$ds" --n-questions 100 --seed "$seed" --gate "$gate" \
    --model "$model" --throttle 0.3 \
    > "/tmp/b_${gate}_${ds}_s${seed}_$(echo $model | tr -d '.-').log" 2>&1
  echo "DONE  ${gate} ${ds} s${seed} ${model} $(date +%H:%M:%S)"
}

# 1) POWER C2 INVERSION: grounded gate, extra seeds 4-8, both datasets (gpt-4o-mini)
for seed in 4 5 6 7 8; do
  for ds in medqa pubmedqa; do
    run_one grounded _grounded "$ds" "$seed" gpt-4o-mini "_4om_s${seed}"
  done
done

# 2) WITHIN-MODEL ABLATION on gpt-4o-mini: verbalized (seeds 1-3) + consistency (seed 1)
for seed in 1 2 3; do
  for ds in medqa pubmedqa; do
    run_one verbalized "" "$ds" "$seed" gpt-4o-mini "_4om_s${seed}"
  done
done
for seed in 1; do
  for ds in medqa pubmedqa; do
    run_one consistency _sc "$ds" "$seed" gpt-4o-mini "_4om_s${seed}"
  done
done

# 3) SECOND-MODEL ROBUSTNESS: flip + grounded on gpt-4o, seed 1, both datasets
for seed in 1; do
  for ds in medqa pubmedqa; do
    run_one flip _flip "$ds" "$seed" gpt-4o "_4o_s${seed}"
    run_one grounded _grounded "$ds" "$seed" gpt-4o "_4o_s${seed}"
  done
done

echo "ALLDONE $(date +%H:%M:%S)"
