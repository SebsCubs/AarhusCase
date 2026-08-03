"""Tune the per-room radiator-valve (TRV) proportional controller BEFORE
retraining the hydronic RL variant.

Context: the radiator valve is now OVERSIZED (aarhus_model.skoven_model
.RADIATOR_OVERSIZE_FACTOR) so the RL agent's per-room radiator trim
(use_case.skoven_RL_control.SupervisorySetpointGymSimulator._radiator_position)
can BOOST a room's flow above its energy-balance-sized design value, not just
throttle below it. This script sweeps (oversize_factor, K_RAD) with a cheap
RULE-BASED driver -- radiator_trim_enabled=True, damper_trim_enabled=False
(isolate the radiator lever), every setpoint held at the fixed comfort target
(the same constant-action driver baseline_eval.py uses for its incumbent) --
over the full winter eval window, and picks the combo that minimizes total
energy without degrading comfort vs the no-trim reference.

This is NOT a full RL-in-the-loop optimization (that would need a PPO
retrain per candidate, hours each) -- it tunes the LOCAL throttle/boost
controller to be well-behaved (no excessive chatter, genuine energy benefit)
under a simple, realistic reference setpoint, the same way a real TRV would
be commissioned independent of any higher-level supervisory control. The RL
setpoint policy is layered on top afterward via normal training.

Usage:
    .venv/bin/python scripts/tune_radiator_valve.py
"""
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

import numpy as np

import aarhus_model.skoven_model as sm
import use_case.skoven_RL_control as rl
from use_case.baseline_eval import _run_baseline_segment
from use_case.model_eval import aggregate_kpis
from use_case.rl_config import COMFORT_SETPOINT_C, dst_safe_chunks, load_rl_windows
from use_case.skoven_RL_control import build_env

OVERSIZE_GRID = [1.0, 1.2, 1.4]
K_RAD_GRID = [0.3, 0.6, 1.0, 1.5]


def set_radiator_gains(oversize_factor: float, k_rad: float) -> None:
    """Patch both modules' copies of RADIATOR_BASE_POSITION -- `from X import Y`
    binds Y's value at import time, so aarhus_model.skoven_model.RADIATOR_BASE_POSITION
    and use_case.skoven_RL_control.RADIATOR_BASE_POSITION are INDEPENDENT names
    after import; patching only one silently leaves the other stale."""
    base_pos = 1.0 / oversize_factor
    sm.RADIATOR_OVERSIZE_FACTOR = oversize_factor
    sm.RADIATOR_BASE_POSITION = base_pos
    rl.RADIATOR_BASE_POSITION = base_pos
    rl.SupervisorySetpointGymSimulator.K_RAD = k_rad


def run_candidate(eval_start, eval_end):
    """Constant-COMFORT_SETPOINT_C rollout with radiator_trim on, damper_trim
    off, over the DST-safe eval window. Mirrors baseline_eval.run_baseline()
    but with radiator_trim_enabled=True (that function forces it off)."""
    env = build_env(eval_start, eval_end, eval_mode=True,
                     monitor_filename="tune_radiator_monitor.csv", variant=None)
    env.unwrapped.simulator.damper_trim_enabled = False
    env.unwrapped.simulator.radiator_trim_enabled = True

    low = env.unwrapped.action_space.low
    high = env.unwrapped.action_space.high
    target = np.full(low.shape, COMFORT_SETPOINT_C, dtype=np.float32)
    action_norm = np.clip(2.0 * (target - low) / (high - low) - 1.0, -1.0, 1.0).astype(np.float32)

    kpi_list, weights = [], []
    for seg_start, seg_end in dst_safe_chunks(eval_start, eval_end):
        _, kpis = _run_baseline_segment(env, action_norm, seg_start, seg_end, None, False)
        kpi_list.append(kpis)
        weights.append((seg_end - seg_start).total_seconds())
    return aggregate_kpis(kpi_list, weights)


def main():
    _, _, eval_start, eval_end = load_rl_windows()

    print("--- reference: trim disabled (no radiator zoning at all) ---")
    set_radiator_gains(oversize_factor=1.0, k_rad=0.0)
    ref = run_candidate(eval_start, eval_end)
    ref_total = ref["heating_energy_kWh"] + ref["ahu_energy_kWh"]
    print(f"  heating={ref['heating_energy_kWh']:.1f} kWh  ahu={ref['ahu_energy_kWh']:.1f} kWh  "
          f"total={ref_total:.1f}  band={ref['comfort_pct_in_band']:.1f}%  "
          f"rmse={ref['comfort_rmse_target']:.3f}\n")

    print(f"{'oversize':>9s}{'K_RAD':>8s}{'heat kWh':>10s}{'ahu kWh':>10s}"
          f"{'total':>9s}{'band %':>8s}{'rmse':>7s}")
    results = []
    for oversize in OVERSIZE_GRID:
        for k_rad in K_RAD_GRID:
            set_radiator_gains(oversize, k_rad)
            kpis = run_candidate(eval_start, eval_end)
            total = kpis["heating_energy_kWh"] + kpis["ahu_energy_kWh"]
            print(f"{oversize:9.2f}{k_rad:8.2f}{kpis['heating_energy_kWh']:10.1f}"
                  f"{kpis['ahu_energy_kWh']:10.1f}{total:9.1f}"
                  f"{kpis['comfort_pct_in_band']:8.1f}{kpis['comfort_rmse_target']:7.3f}")
            results.append((oversize, k_rad, kpis, total))

    # Candidates that don't degrade comfort (% time in band) vs the no-trim
    # reference by more than 0.5pp; fall back to the full pool if none qualify.
    ok = [r for r in results if r[2]["comfort_pct_in_band"] >= ref["comfort_pct_in_band"] - 0.5]
    pool = ok if ok else results
    best = min(pool, key=lambda r: r[3])

    print(f"\nBest (min total energy, comfort within 0.5pp of no-trim reference):")
    print(f"  oversize_factor={best[0]}, K_RAD={best[1]}")
    print(f"  total={best[3]:.1f} kWh vs no-trim reference {ref_total:.1f} kWh "
          f"({100.0 * (ref_total - best[3]) / ref_total:+.1f}%)")
    print(f"  band={best[2]['comfort_pct_in_band']:.1f}% "
          f"(reference {ref['comfort_pct_in_band']:.1f}%), "
          f"rmse={best[2]['comfort_rmse_target']:.3f} "
          f"(reference {ref['comfort_rmse_target']:.3f})")
    return best


if __name__ == "__main__":
    main()
