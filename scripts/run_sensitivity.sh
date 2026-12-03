#!/usr/bin/env bash
# Phase 4 sensitivity driver (docs/REVALIDATION_PLAN.md §6). Run detached:
#   setsid nohup bash scripts/run_sensitivity.sh > use_case/logs/sensitivity/driver.out 2>&1 &
#
# Tier A: for every non-reference air scenario, on the 90-day season window:
#   - tuned baseline (21 °C) + the S0-trained RL policy (seed 0, eval-selected)
#   - the 18 °C supply-air rule
# Tier B (part 1): retrain on S6 = ach0p9_occupied, 3 seeds.
# S★ retraining waits for the Jan-2025 heat-meter closure check.
#
# PARALLEL caps concurrent simulations (~1 GB RSS each).
set -u
cd "$(dirname "$0")/.."
export CI=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PARALLEL=${PARALLEL:-3}
LOG=use_case/logs/sensitivity
mkdir -p "$LOG/tierA" "$LOG/tierB"

SCENARIOS="ach2_continuous ach1p5_continuous ach0p9_continuous ach3_occupied ach1p5_occupied
ach0p9_occupied ach3_coilcap1 ach3_coilcap0p5 ach3_fan0p5 ach3_fan2 ach0p9_occupied_coilcap1"

jobs() {
  for s in $SCENARIOS; do
    echo "$s compare"
    echo "$s rule18"
  done
}

run_job() {
  s=$1; kind=$2; out="$LOG/tierA/${s}_${kind}.out"
  if grep -q "^DONE" "$out" 2>/dev/null; then echo "skip $s $kind"; return 0; fi
  # Stagger starts: concurrent model builds race on Twin4Build's generated
  # config JSON (one process reads it half-written). Hold a lock for 20 s.
  ( flock 9; sleep 20 ) 9> "$LOG/.start.lock"
  echo "$(date +%T) start $s $kind"
  if [ "$kind" = compare ]; then
    uv run python use_case/baseline_eval.py --compare --windows season --air-scenario "$s" \
      --policy-air-scenario ref_3ach_continuous --seed 0 --models best_model.zip > "$out" 2>&1
  else
    uv run python use_case/baseline_eval.py --windows season --air-scenario "$s" \
      --supply-air-C 18 > "$out" 2>&1
  fi
  rc=$?
  [ $rc -eq 0 ] && echo "DONE" >> "$out"
  echo "$(date +%T) end $s $kind rc=$rc"
}
export -f run_job
export LOG

echo "$(date) Tier A: $(jobs | wc -l) jobs, $PARALLEL in parallel"
jobs | xargs -P "$PARALLEL" -L 1 bash -c 'run_job "$0" "$1"'
echo "$(date) Tier A finished"

echo "$(date) Tier B: S6 ach0p9_occupied, seeds 0-2"
for seed in 0 1 2; do
  uv run python use_case/skoven_RL_control.py --variant hydronic --air-scenario ach0p9_occupied \
    --seed "$seed" > "$LOG/tierB/ach0p9_occupied_seed${seed}.out" 2>&1 &
  sleep 20
done
wait
echo "$(date) Tier B S6 training finished"

for seed in 0 1 2; do
  uv run python use_case/baseline_eval.py --compare --windows dec_30d,season \
    --air-scenario ach0p9_occupied --seed "$seed" --models best_model.zip,ppo_skoven.zip \
    > "$LOG/tierB/ach0p9_occupied_compare_seed${seed}.out" 2>&1 &
  sleep 10
done
wait
echo "$(date) ALL DONE"
