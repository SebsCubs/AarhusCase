"""Rule-based baseline for the Skoven sim-mode twin, and an RL-vs-baseline
comparison.

The incumbent holds every setpoint (4 indoor + supply-air) constant at
COMFORT_SETPOINT_C and runs the SAME supervisory cascade the RL policy uses
(mean setpoint → outdoor-reset heating curve → ECL310 PID; economizer floor)
with BOTH per-zone trims disabled — i.e. a conventional outdoor-compensated
hydronic loop plus constant design-rate ventilation (following the air-loop
scenario's schedule), the control strategy the RL agent is trying to beat. It is
variant-independent, so one baseline run is comparable across the `air` and
`hydronic` scenarios.

Every run appends its KPIs to a COMMITTED csv under results/ (logs/ and plots/
are gitignored), so paper tables can be regenerated from git alone.

Usage:
    python use_case/baseline_eval.py                       # baseline, season window
    python use_case/baseline_eval.py --windows season,dec_30d --step-size 60
    python use_case/baseline_eval.py --compare --seed 0    # RL best_model vs baseline
    python use_case/baseline_eval.py --compare --air-scenario ach0p9_occupied \\
        --policy-air-scenario ref_3ach_continuous          # re-evaluate a policy
                                                           # trained on another scenario
"""
import argparse
import os

import numpy as np
from stable_baselines3 import PPO

from aarhus_model.air_loop import load_air_scenario, list_scenarios
from use_case.model_eval import plot_results, aggregate_kpis, test_model_chunked
from use_case.rl_config import (
    COMFORT_SETPOINT_C, STEP_SIZE, dst_safe_chunks, VARIANTS, DEFAULT_VARIANT,
    run_dirs, eval_windows, append_kpi_row, run_metadata, write_json, RESULTS_DIR,
)
from use_case.skoven_RL_control import build_env

KPI_CSV = os.path.join(RESULTS_DIR, "kpis.csv")


def _run_baseline_segment(env, action_norm, seg_start, seg_end, plots_dir, save_plots):
    """Run the constant-setpoint incumbent over one DST-safe segment on the
    (already-built, reused) env."""
    episode_length = int((seg_end - seg_start).total_seconds() / env.unwrapped.step_size)
    env.unwrapped.random_start = False
    env.unwrapped.global_start_time = seg_start
    env.unwrapped.episode_length = episode_length

    obs, _ = env.reset()
    rewards = []
    print(f"Simulating rule-based baseline {seg_start} -> {seg_end} ({episode_length} steps)...")
    for _ in range(episode_length):
        obs, reward, terminated, truncated, _ = env.step(action_norm)
        rewards.append(reward)
        if terminated or truncated:
            break

    kpis = plot_results(env.unwrapped.simulator, rewards, save_plots=save_plots, plots_dir=plots_dir)
    return rewards, kpis


def _row(kind, air, window, step_size, kpis, **extra):
    row = {"kind": kind, "air_scenario": air, "window": window, "step_size_s": step_size}
    row.update(extra)
    row.update({k: round(float(v), 4) for k, v in kpis.items()})
    return row


def run_baseline(window: str = "season", air_scenario: str = None,
                 step_size: int = STEP_SIZE, save_plots: bool = True, record: bool = True,
                 supply_air_C: float = None):
    """Incumbent baseline on a named eval window (rl_config.eval_windows).

    supply_air_C overrides only the AHU supply-air setpoint (last action), e.g. 18
    for the "supply air at its floor" rule — the constant the RL policy converges to.
    Recorded as kind=baseline_sa<T> so it never mixes with the 21 °C incumbent."""
    air = load_air_scenario(air_scenario)
    start, end = eval_windows()[window]
    dirs = run_dirs(DEFAULT_VARIANT, air.name)
    kind = "baseline" if supply_air_C is None else f"baseline_sa{supply_air_C:g}"
    plots_dir = os.path.join(dirs["plots_baseline"], f"{window}_{step_size}s"
                             + ("" if supply_air_C is None else f"_sa{supply_air_C:g}"))

    env = build_env(start, end, eval_mode=True, monitor_filename="baseline_monitor.csv",
                    variant=None, air_scenario=air.name, step_size=step_size,
                    log_dir=os.path.join(dirs["plots_baseline"], "monitor"))
    # Conventional incumbent: BOTH per-zone trims off — dampers at the design
    # (or setback) position, radiator valves at the sized fixed flow (0.77 open).
    env.unwrapped.simulator.damper_trim_enabled = False
    env.unwrapped.simulator.radiator_trim_enabled = False

    # Constant action: every setpoint (4 indoor + supply-air) = 21 °C, mapped into
    # the NormalizedActionWrapper's [-1, 1] input.
    low = env.unwrapped.action_space.low
    high = env.unwrapped.action_space.high
    target = np.full(low.shape, COMFORT_SETPOINT_C, dtype=np.float32)
    if supply_air_C is not None:
        target[-1] = supply_air_C   # policy_input_output.json: supply-air setpoint is last
    action_norm = np.clip(2.0 * (target - low) / (high - low) - 1.0, -1.0, 1.0).astype(np.float32)

    kpi_list, weights = [], []
    chunks = dst_safe_chunks(start, end)
    for i, (seg_start, seg_end) in enumerate(chunks):
        seg_dir = plots_dir if len(chunks) == 1 else f"{plots_dir}_seg{i}"
        _, kpis = _run_baseline_segment(env, action_norm, seg_start, seg_end,
                                        seg_dir if save_plots else None, save_plots)
        kpi_list.append(kpis)
        weights.append((seg_end - seg_start).total_seconds())

    agg = aggregate_kpis(kpi_list, weights)
    print(f"Baseline KPIs [{kind} / {air.name} / {window} / {step_size}s]:", agg)
    if record:
        append_kpi_row(KPI_CSV, _row(kind, air.name, window, step_size, agg,
                                     variant="", run="", model="", train_air_scenario="",
                                     train_steps=""))
    return agg


def run_policy(model_path, window="season", variant=DEFAULT_VARIANT, air_scenario=None,
               step_size=STEP_SIZE, plots_dir=None, run="", train_air_scenario=None,
               record=True):
    """Deterministic rollout of one PPO checkpoint on a named eval window."""
    air = load_air_scenario(air_scenario)
    start, end = eval_windows()[window]
    log_dir = os.path.dirname(model_path)
    env = build_env(start, end, eval_mode=True, monitor_filename="rl_eval_monitor.csv",
                    variant=variant, log_dir=log_dir, air_scenario=air.name, step_size=step_size)
    ppo_model = PPO.load(model_path, env=env, device="cpu")
    name = os.path.basename(model_path)
    print(f"Evaluating {name} ({ppo_model.num_timesteps} training steps) on "
          f"{air.name}/{window}/{step_size}s")
    _, kpis = test_model_chunked(env, ppo_model, eval_start=start, eval_end=end,
                                 plots_dir=plots_dir)
    if record:
        append_kpi_row(KPI_CSV, _row("rl", air.name, window, step_size, kpis,
                                     variant=variant, run=run, model=name,
                                     train_air_scenario=train_air_scenario or air.name,
                                     train_steps=ppo_model.num_timesteps))
    return kpis


def _print_compare_table(b, r, label="RL"):
    print(f"\n=== {label} vs. baseline ===")
    rows = [
        ("total_energy_kWh", "TOTAL energy (kWh)", "pct"),
        ("heating_energy_kWh", "Radiator energy (kWh)", "pct"),
        ("ahu_energy_kWh", "AHU energy (kWh)", "pct"),
        ("ahu_share_pct", "AHU share of total (%)", "pp"),
        ("comfort_degree_hours", "Comfort viol. (degC*h)", "abs"),
        ("comfort_pct_in_band", "Time in comfort band (%)", "pp"),
        ("comfort_rmse_target", "Temp RMSE vs 21degC (degC)", "abs"),
        ("supply_air_mean_C", "Supply-air mean (degC)", "abs"),
        ("coil_saturated_hours", "Coil at capacity (h)", "abs"),
    ]
    print(f"{'metric':30s}{'baseline':>12s}{'RL':>12s}{'change':>16s}")
    for key, name, mode in rows:
        bv, rv = b[key], r[key]
        if mode == "pct":
            ch = f"{100.0 * (bv - rv) / bv:+.1f}% saved" if bv else "n/a"
        elif mode == "pp":
            ch = f"{rv - bv:+.1f} pp"
        else:
            ch = f"{rv - bv:+.2f}"
        print(f"{name:30s}{bv:12.2f}{rv:12.2f}{ch:>16s}")
    energy_ok = r["total_energy_kWh"] <= b["total_energy_kWh"]
    comfort_ok = r["comfort_pct_in_band"] >= b["comfort_pct_in_band"] - 1.0
    print("Acceptance:", "PASS (<= baseline total energy at no worse comfort)"
          if energy_ok and comfort_ok else "trade-off / not dominant")


def compare(windows=("season",), variant=DEFAULT_VARIANT, air_scenario=None,
            policy_air_scenario=None, seed=0, tag=None, models=None, step_size=STEP_SIZE):
    """Baseline vs RL checkpoint(s) on each named window, all under `air_scenario`.

    The policy is taken from the run trained on `policy_air_scenario` (default:
    the same scenario). Passing a different one is the sensitivity analysis'
    Tier-A re-evaluation: a policy trained on one air-loop assumption scored on
    another (out of distribution by design)."""
    air = load_air_scenario(air_scenario)
    train_air = load_air_scenario(policy_air_scenario or air.name)
    dirs = run_dirs(variant, train_air.name, seed=seed, tag=tag)
    if models is None:
        models = ["best_model.zip"]
    model_paths = [m if (os.path.isabs(m) or os.path.exists(m)) else os.path.join(dirs["log"], m)
                   for m in models]
    run = os.path.relpath(dirs["log"], os.path.dirname(os.path.dirname(os.path.dirname(dirs["log"]))))

    results = {}
    for window in windows:
        base = run_baseline(window, air.name, step_size=step_size)
        for i, mp in enumerate(model_paths):
            pdir = os.path.join(dirs["plots"], f"eval_{air.name}_{window}_{step_size}s") if i == 0 else None
            k = run_policy(mp, window, variant, air.name, step_size, plots_dir=pdir,
                           run=run, train_air_scenario=train_air.name)
            _print_compare_table(base, k, label=f"{os.path.basename(mp)} [{window}]")
            results[(window, os.path.basename(mp))] = (base, k)
    write_json(os.path.join(dirs["results"], f"compare_{air.name}_{step_size}s.json"),
               run_metadata(kind="compare", air_scenario=air.to_dict(),
                            policy_air_scenario=train_air.name, variant=variant, seed=seed,
                            models=models, step_size=step_size,
                            results={f"{w}|{m}": {"baseline": b, "rl": r}
                                     for (w, m), (b, r) in results.items()}))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true",
                        help="Also evaluate RL checkpoint(s) and print RL-vs-baseline tables")
    parser.add_argument("--windows", default="season",
                        help="Comma-separated eval windows (season, dec_4d, dec_30d)")
    parser.add_argument("--step-size", type=int, default=STEP_SIZE,
                        help="Control/sim step [s]; must divide 600 (e.g. 60)")
    parser.add_argument("--air-scenario", choices=list_scenarios(), default=None,
                        help="Air-loop scenario of the PLANT being simulated")
    parser.add_argument("--policy-air-scenario", choices=list_scenarios(), default=None,
                        help="Air-loop scenario the POLICY was trained on (default: same)")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=DEFAULT_VARIANT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--supply-air-C", type=float, default=None,
                        help="Baseline only: hold the AHU supply-air setpoint at this value "
                             "instead of 21 °C (e.g. 18 = the floor the RL policy uses)")
    parser.add_argument("--models", default=None,
                        help="Comma-separated checkpoints (default best_model.zip); bare names "
                             "resolve inside the run's log dir")
    args = parser.parse_args()
    windows = [w.strip() for w in args.windows.split(",") if w.strip()]

    if args.compare:
        compare(windows, variant=args.variant, air_scenario=args.air_scenario,
                policy_air_scenario=args.policy_air_scenario, seed=args.seed, tag=args.tag,
                models=args.models.split(",") if args.models else None,
                step_size=args.step_size)
    else:
        for w in windows:
            run_baseline(w, args.air_scenario, step_size=args.step_size,
                         supply_air_C=args.supply_air_C)
