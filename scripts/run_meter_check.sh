#!/usr/bin/env bash
# Jan-2025 heat-meter closure check: tuned baseline per air scenario over the
# Stage-1 envelope window (15-22 Jan 2025, heat meter 5344947 available).
# Waits for the sensitivity driver's Tier A to finish so memory stays in budget.
set -u
cd "$(dirname "$0")/.."
export CI=1 OMP_NUM_THREADS=4
LOG=use_case/logs/sensitivity/meter; mkdir -p "$LOG"
until grep -q "Tier A finished" use_case/logs/sensitivity/driver.out 2>/dev/null; do sleep 60; done
sleep 90   # let Tier B training finish building its models (shared config JSON)
for s in ref_3ach_continuous ach2_continuous ach1p5_continuous ach0p9_continuous ach3_occupied \
         ach1p5_occupied ach0p9_occupied ach3_coilcap1 ach3_coilcap0p5 ach3_fan0p5 ach3_fan2 \
         ach0p9_occupied_coilcap1; do
  uv run python scripts/export_timeseries.py --controller baseline --air-scenario "$s" \
    --start 2025-01-15 --end 2025-01-22 > "$LOG/$s.out" 2>&1
  echo "$(date +%T) $s rc=$?"
done
echo "METER CHECK DONE"
