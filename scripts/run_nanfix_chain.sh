#!/usr/bin/env bash
# Re-run the zero-flow (opening-hours) cases after the 2026-12-03 NaN guard, memory-guarded.
#   setsid nohup bash scripts/run_refit_chain.sh > use_case/logs/refit_chain/driver.out 2>&1 &
#
# Stages (each job skipped if its log already ends in DONE, so a rerun resumes):
#   1 train S0 (ref_3ach_continuous), seeds 0-2
#   2 S0 compare (3 seeds x best/final, dec_4d/dec_30d/season) + 18 °C rule
#   3 S0 season time series (baseline, rule18, RL seed 0) for the day figures
#   4 Tier A: 11 air scenarios x (S0 policy re-evaluated, 18 °C rule), season
#   5 Tier B: train S6 (ach0p9_occupied), seeds 0-2, then compare
#   6 Jan-2025 heat-meter check, tuned baseline per scenario
#
# Memory: PARALLEL jobs at a time (default 2, ~1 GB each). A guard loop checks
# free memory every 10 s; below FLOOR_MB it kills every job and stops the chain.
set -u
cd "$(dirname "$0")/.."
export CI=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PARALLEL=${PARALLEL:-2}
FLOOR_MB=${FLOOR_MB:-1200}
LOG=use_case/logs/nanfix_chain
mkdir -p "$LOG"
rm -f "$LOG/ABORT"
JOBPAT="use_case/skoven_RL_control.py|use_case/baseline_eval.py|scripts/export_timeseries.py"

guard() {
  while kill -0 $$ 2>/dev/null; do
    avail=$(free -m | awk 'NR==2{print $7}')
    rss=$(ps -eo rss,args | grep -E "$JOBPAT" | grep -v "grep\|uv run" | awk '{s+=$1} END{print int(s/1024)}')
    n=$(ps -eo args | grep -E "$JOBPAT" | grep -v "grep\|uv run" | wc -l)
    echo "$(date +%T) avail=${avail}MB jobs=${n} rss=${rss}MB" >> "$LOG/mem.log"
    if [ "$avail" -lt "$FLOOR_MB" ]; then
      echo "$(date +%T) KILL: avail ${avail}MB < ${FLOOR_MB}MB" | tee -a "$LOG/mem.log"
      touch "$LOG/ABORT"
      pkill -f -E "$JOBPAT"
      return
    fi
    sleep 10
  done
}
guard &

# run_job <name> <command...>: log to $LOG/<name>.out, append DONE on success.
run_job() {
  name=$1; shift; out="$LOG/$name.out"
  [ -e "$LOG/ABORT" ] && return 1
  if grep -q "^DONE" "$out" 2>/dev/null; then echo "skip $name"; return 0; fi
  # Concurrent model builds race on Twin4Build's generated config JSON: stagger starts.
  ( flock 9; sleep 20 ) 9> "$LOG/.start.lock"
  [ -e "$LOG/ABORT" ] && return 1
  echo "$(date +%T) start $name"
  "$@" > "$out" 2>&1
  rc=$?
  [ $rc -eq 0 ] && echo "DONE" >> "$out"
  echo "$(date +%T) end $name rc=$rc"
}
export -f run_job
export LOG

# stage <title> < jobfile: each line "name cmd args..." runs via run_job, PARALLEL at once.
stage() {
  [ -e "$LOG/ABORT" ] && { echo "$(date) ABORTED before: $1"; exit 1; }
  echo "$(date) == $1"
  xargs -P "$PARALLEL" -L 1 bash -c 'run_job "$@"' _
  [ -e "$LOG/ABORT" ] && { echo "$(date) ABORTED in: $1"; exit 1; }
}

PY="uv run python"
S0=ref_3ach_continuous
OCC="ach3_occupied ach1p5_occupied ach0p9_occupied ach0p9_occupied_coilcap1"
{
  for s in 0 1 2; do
    echo "compare_S6_seed$s $PY use_case/baseline_eval.py --compare --windows dec_30d,season --air-scenario ach0p9_occupied --seed $s --models best_model.zip,ppo_skoven.zip"
  done
  for s in $OCC; do
    echo "tierA_${s}_compare $PY use_case/baseline_eval.py --compare --windows season --air-scenario $s --policy-air-scenario $S0 --seed 0 --models best_model.zip"
    echo "tierA_${s}_rule18 $PY use_case/baseline_eval.py --windows season --air-scenario $s --supply-air-C 18"
  done
} | stage "1 zero-flow re-evaluation"
echo "$(date) ALL DONE"
