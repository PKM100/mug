#!/bin/bash
# Revision round-3 experiments (all on gpt-4o-mini; NOT rate-limited):
#   A) Flip-vs-filter isolation ablation: flip_nofilter (trigger only),
#      eval_only (filter only), rand_trigger (exposure-matched random trigger).
#      Compared against the existing flip_4om runs (same seeds/questions).
#   B) Exact-probe reliability audit: re-run the grounded gate with cb_pred/ctx_pred
#      logged, under a separate tag (_4omprb) so the canonical 8-seed C2 logs are
#      untouched.
# Resumable: skips any run whose output already has >=300 rows.
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env 2>/dev/null; set +a
export GITHUB_TOKEN="$(gh auth token)"
PY=.venv/bin/python3
RES=research/context_engineering/results

run_one () {
  local gate="$1" suf="$2" ds="$3" seed="$4" tag="$5"
  local out="$RES/adaptive_${ds}${suf}${tag}.jsonl"
  local have=0
  [ -f "$out" ] && have=$(grep -c '' "$out" 2>/dev/null || echo 0)
  if [ "$have" -ge 300 ]; then
    echo "SKIP ${gate} ${ds} s${seed} (already ${have} rows)"; return
  fi
  echo "START ${gate} ${ds} s${seed} $(date +%H:%M:%S)"
  ADP_OUT_TAG="${tag}" $PY -u -m research.context_engineering.adaptive_study \
    --dataset "$ds" --n-questions 100 --seed "$seed" --gate "$gate" \
    --model gpt-4o-mini --throttle 0.3 \
    > "/tmp/iso_${gate}_${ds}_s${seed}.log" 2>&1
  echo "DONE  ${gate} ${ds} s${seed} $(date +%H:%M:%S)"
}

# A) isolation variants, seeds 1-3, both regimes
for seed in 1 2 3; do
  for ds in medqa pubmedqa; do
    run_one flip_nofilter _flipnf   "$ds" "$seed" "_4om_s${seed}"
    run_one eval_only     _evalonly "$ds" "$seed" "_4om_s${seed}"
    run_one rand_trigger  _randtrig "$ds" "$seed" "_4om_s${seed}"
  done
done

# B) grounded gate re-run WITH exact probe logging (separate tag), seeds 1-3
for seed in 1 2 3; do
  for ds in medqa pubmedqa; do
    run_one grounded _grounded "$ds" "$seed" "_4omprb_s${seed}"
  done
done

echo "ALLDONE $(date +%H:%M:%S)"
