"""Rule-based baseline for the Skoven sim-mode twin, and an RL-vs-baseline
comparison.

The incumbent holds every setpoint (4 indoor + supply-air) constant at
COMFORT_SETPOINT_C and runs the SAME supervisory cascade the RL policy uses
(mean setpoint → outdoor-reset heating curve → ECL310 PID; economizer floor)
with BOTH per-zone trims disabled — i.e. a conventional outdoor-compensated
hydronic loop plus constant 3-ACH ventilation, the control strategy the RL
agent is trying to beat. It is variant-independent, so one baseline run is
comparable across the `air` and `hydronic` scenarios.

Usage:
    python use_case/baseline_eval.py            # baseline only
    python use_case/baseline_eval.py --compare   # RL (best_model.zip) vs. baseline
"""
import argparse
import os

import numpy as np
from stable_baselines3 import PPO

from use_case.model_eval import plot_results, aggregate_kpis, test_model_chunked
from use_case.rl_config import (
    PLOTS_DIR, COMFORT_SETPOINT_C, load_rl_windows,
    dst_safe_chunks, VARIANTS, DEFAULT_VARIANT, variant_dirs,
)
from use_case.skoven_RL_control import build_env

BASELINE_PLOTS_DIR = PLOTS_DIR + "_baseline"


def _run_baseline_segment(env, action_norm, seg_start, seg_end, plots_dir, save_plots):
    """Run the constant-setpoint incumbent over one DST-safe segment on the
    (already-built, reused) env. The supervisory cascade in
    SupervisorySetpointGymSimulator turns the fixed setpoints into supply-water
    (mean setpoint → heating curve → ECL310 PID), supply-air (with economizer
    floor), and the per-room damper trim — so the baseline uses the SAME plant
    path as the RL policy, just with a constant action."""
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


def run_baseline(save_plots: bool = True, plots_dir: str = None,
                  eval_start=None, eval_end=None):
    """Incumbent baseline: hold every indoor-temp setpoint AND the supply-air
    setpoint at COMFORT_SETPOINT_C (21 °C) and run the SAME supervisory cascade
    the RL policy uses, for a like-for-like compare (mean setpoint → outdoor-
    reset curve → ECL310 PID; economizer floor; per-room damper trim, which for
    equal setpoints sits at its 3-ACH baseline).

    eval_start/eval_end default to the shared config window (skoven.yaml) but
    can be overridden for a quick smoke-sized run. DST-safe: splits the
    window at any transition (rl_config.dst_safe_chunks) and aggregates KPIs
    across segments, since a single continuous Twin4Build simulation cannot
    cross a DST transition (see rl_config.py's dst_transition_instants
    docstring for why).
    """
    if plots_dir is None:
        plots_dir = BASELINE_PLOTS_DIR

    if eval_start is None or eval_end is None:
        _, _, eval_start, eval_end = load_rl_windows()

    # variant=None: the baseline sets its own lever flags rather than adopting a
    # scenario's. The incumbent is identical for every scenario, so one baseline
    # is directly comparable across all of them.
    env = build_env(eval_start, eval_end, eval_mode=True,
                    monitor_filename="baseline_monitor.csv", variant=None)
    # Conventional incumbent: outdoor-reset hydronic + constant 3-ACH ventilation.
    # BOTH per-zone trims off — dampers pinned at their 3-ACH position, radiator
    # valves fully open at the sized flow. Per-zone authority is the RL
    # controller's innovation, so the incumbent must have none of it.
    env.unwrapped.simulator.damper_trim_enabled = False
    env.unwrapped.simulator.radiator_trim_enabled = False

    # Constant incumbent action: every setpoint (4 indoor + supply-air) = 21 °C,
    # mapped per-dimension into the NormalizedActionWrapper's [-1, 1] input using
    # the physical action-space bounds.
    low = env.unwrapped.action_space.low
    high = env.unwrapped.action_space.high
    target = np.full(low.shape, COMFORT_SETPOINT_C, dtype=np.float32)
    action_norm = np.clip(
        2.0 * (target - low) / (high - low) - 1.0, -1.0, 1.0
    ).astype(np.float32)

    chunks = dst_safe_chunks(eval_start, eval_end)
    if len(chunks) > 1:
        print(f"Eval window spans {len(chunks) - 1} DST transition(s) — "
              f"running as {len(chunks)} segments and aggregating KPIs.")

    kpi_list, weights = [], []
    for i, (seg_start, seg_end) in enumerate(chunks):
        seg_dir = plots_dir if len(chunks) == 1 else f"{plots_dir}_seg{i}"
        _, kpis = _run_baseline_segment(env, action_norm, seg_start, seg_end,
                                        seg_dir if save_plots else None, save_plots)
        kpi_list.append(kpis)
        weights.append((seg_end - seg_start).total_seconds())

    agg_kpis = aggregate_kpis(kpi_list, weights)
    print("Baseline KPIs:", agg_kpis)
    return agg_kpis


def _print_compare_table(baseline_kpis, rl_kpis):
    print("\n=== RL vs. baseline ===")
    # mode: "pct" -> "% saved" (lower better, energy/viol); "pp" -> percentage
    # points (higher better, % in band); "degC" -> absolute °C delta (lower
    # better, RMSE-to-target — a fraction of a % is meaningless for a temperature).
    rows = [
        ("heating_energy_kWh", "Heating energy (kWh)", "pct"),
        ("ahu_energy_kWh", "AHU energy (kWh)", "pct"),
        ("comfort_degree_hours", "Comfort viol. (degC*h)", "pct"),
        ("comfort_pct_in_band", "Time in comfort band (%)", "pp"),
        ("comfort_rmse_target", "Temp RMSE vs 21degC (degC)", "degC"),
    ]
    print(f"{'metric':28s}{'baseline':>14s}{'RL':>14s}{'change':>16s}")
    for key, label, mode in rows:
        b, r = baseline_kpis[key], rl_kpis[key]
        if mode == "pct":
            change = 100.0 * (b - r) / b if b != 0 else float("nan")
            change_str = f"{change:+.1f}% saved"
        elif mode == "pp":
            change_str = f"{r - b:+.1f} pp"
        else:  # degC — absolute delta, negative = closer to target
            change_str = f"{r - b:+.2f} degC"
        print(f"{label:28s}{b:14.2f}{r:14.2f}{change_str:>16s}")

    total_b = baseline_kpis["heating_energy_kWh"] + baseline_kpis["ahu_energy_kWh"]
    total_r = rl_kpis["heating_energy_kWh"] + rl_kpis["ahu_energy_kWh"]
    print(f"{'TOTAL energy (kWh)':28s}{total_b:14.2f}{total_r:14.2f}"
          f"{100.0*(total_b-total_r)/total_b:+15.1f}%")

    # Gate on TOTAL energy, never on the heating term alone: the agent can cut
    # radiator heat while shifting the load to the AHU coil, so a heating-only
    # test certifies a PASS for a policy that burns far more energy overall.
    energy_ok = total_r <= total_b
    comfort_ok = rl_kpis["comfort_pct_in_band"] >= baseline_kpis["comfort_pct_in_band"] - 1.0
    if energy_ok and comfort_ok:
        print("Acceptance: RL uses <= baseline TOTAL energy at no worse comfort. PASS")
    else:
        print("Acceptance: RL does not clearly dominate the baseline — "
              "report as a documented energy/comfort trade-off.")


def compare(model_paths=None, variant=DEFAULT_VARIANT):
    """Run the rule-based baseline once, then evaluate each RL checkpoint in
    `model_paths` on the identical eval window and print a savings table for each.
    Evaluating several checkpoints (e.g. best_model + the converged final model +
    late checkpoints) confirms a result is robust, not an artifact of a single
    noisy best-model selection. Defaults to [<variant>/best_model.zip].

    `variant` selects which per-zone levers the policy's setpoints reach — it MUST
    match the scenario the checkpoint was trained on, or the policy is scored on a
    plant it never saw. The baseline is variant-independent (both trims off).
    """
    dirs = variant_dirs(variant)
    if model_paths is None:
        model_paths = [os.path.join(dirs["log"], "best_model.zip")]

    print(f"=== Rule-based baseline (outdoor-reset curve) — incumbent, "
          f"variant-independent ===")
    baseline_kpis = run_baseline(save_plots=True, plots_dir=dirs["plots_baseline"])

    _, _, eval_start, eval_end = load_rl_windows()
    results = {}
    for i, model_path in enumerate(model_paths):
        name = os.path.basename(model_path)
        print(f"\n=== RL policy [{name}] — scenario '{variant}' ===")
        env = build_env(eval_start, eval_end, eval_mode=True,
                        monitor_filename="rl_eval_monitor.csv",
                        variant=variant, log_dir=dirs["log"])
        ppo_model = PPO.load(model_path, env=env, device="cpu")
        print(f"Evaluating {name} ({ppo_model.num_timesteps} training steps)")
        # Only the first model writes the trajectory plots (avoids overwriting).
        _, rl_kpis = test_model_chunked(
            env, ppo_model, plots_dir=(dirs["plots"] if i == 0 else None))
        _print_compare_table(baseline_kpis, rl_kpis)
        results[name] = rl_kpis

    if len(results) > 1:
        print("\n=== ROBUSTNESS SUMMARY across checkpoints ===")
        tb = baseline_kpis["heating_energy_kWh"] + baseline_kpis["ahu_energy_kWh"]
        print(f"{'checkpoint':26s}{'heat kWh':>10s}{'AHU kWh':>10s}"
              f"{'total kWh':>11s}{'vs base':>9s}{'RMSE':>7s}{'%band':>7s}")
        print(f"{'baseline':26s}{baseline_kpis['heating_energy_kWh']:10.0f}"
              f"{baseline_kpis['ahu_energy_kWh']:10.0f}{tb:11.0f}{'—':>9s}"
              f"{baseline_kpis['comfort_rmse_target']:7.2f}"
              f"{baseline_kpis['comfort_pct_in_band']:7.1f}")
        for name, k in results.items():
            t = k["heating_energy_kWh"] + k["ahu_energy_kWh"]
            print(f"{name:26s}{k['heating_energy_kWh']:10.0f}{k['ahu_energy_kWh']:10.0f}"
                  f"{t:11.0f}{100.0*(tb-t)/tb:+8.1f}%{k['comfort_rmse_target']:7.2f}"
                  f"{k['comfort_pct_in_band']:7.1f}")

    return baseline_kpis, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true",
                         help="Also evaluate best_model.zip and print the RL-vs-baseline table")
    parser.add_argument("--models", default=None,
                         help="Comma-separated RL checkpoint paths to evaluate against one "
                              "baseline run (default: <variant>/best_model.zip). Use to confirm a "
                              "result across best_model + the converged final + late checkpoints.")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=DEFAULT_VARIANT,
                         help="Scenario the checkpoints were TRAINED on — must match, or the "
                              "policy is scored on a plant it never saw.")
    args = parser.parse_args()

    if args.compare:
        model_paths = None
        if args.models:
            # Accept absolute paths, paths that already resolve from the CWD
            # (e.g. checkpoints/... or use_case/logs/...), or bare filenames in the
            # variant's log dir (best_model.zip). Only bare names are joined.
            _vlog = variant_dirs(args.variant)["log"]
            model_paths = [
                p if (os.path.isabs(p) or os.path.exists(p))
                else os.path.join(_vlog, p)
                for p in args.models.split(",")
            ]
        compare(model_paths, variant=args.variant)
    else:
        run_baseline(plots_dir=variant_dirs(args.variant)["plots_baseline"])
