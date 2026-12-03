"""Per-step time series of one controller over an eval window, for day-level figures.

Controllers:
  baseline   21 °C everywhere, both per-zone trims off (the tuned incumbent)
  rule18     as baseline, but the AHU supply-air setpoint held at 18 °C
  rl         a trained PPO checkpoint (deterministic), trims per --variant

Writes results/timeseries/<name>_<air>_<window>.csv with, per 600 s step:
outdoor T, room temps, room setpoints (actions), radiator valve + power, damper
positions, supply-air setpoint (action and effective) and measured supply air,
supply-water setpoint and measured supply/return water, coil + fan power, reward.

    uv run python scripts/export_timeseries.py --controller baseline
    uv run python scripts/export_timeseries.py --controller rl --seed 0
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stable_baselines3 import PPO  # noqa: E402

from aarhus_model.air_loop import load_air_scenario  # noqa: E402
from use_case.rl_config import (  # noqa: E402
    COMFORT_SETPOINT_C, DEFAULT_VARIANT, RESULTS_DIR, eval_windows, run_dirs,
    comfort_bands_for_index, dst_safe_chunks,
)
from use_case.skoven_RL_control import build_env  # noqa: E402

ZONES = ["room_a", "room_b", "room_c", "room_d"]


def _get(sim, cid, port):
    comp = sim.model.components.get(cid)
    if comp is None or port not in comp.output:
        return np.nan
    v = comp.output[port].get()
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def snapshot(sim, reward):
    row = {
        "time": pd.Timestamp(sim.dateTime),
        "reward": float(reward),
        "T_outdoor": sim._outdoor_temp(),
        "occupied": bool(sim._occupied()),
        "sa_setpoint_action": sim._rl_value(sim.AIR_SETPOINT_COMPONENT, "scheduleValue", np.nan),
        "sa_setpoint_eff": _get(sim, sim.AIR_SETPOINT_COMPONENT, "scheduleValue"),
        "T_supply_air": _get(sim, "vent_supply_air_temp_sensor", "measuredValue"),
        "sw_setpoint": _get(sim, sim.ECL_SETPOINT_COMPONENT, "scheduleValue"),
        "T_supply_water": _get(sim, "ecl310_TSupHea_y", "measuredValue"),
        "T_return_water": _get(sim, "ecl310_TRetHea_y", "measuredValue"),
        "P_coil_W": _get(sim, "supply_heating_coil", "heatingPower"),
        "P_fan_W": _get(sim, "vent_power_sensor", "measuredValue"),
    }
    for z in ZONES:
        row[f"T_{z}"] = _get(sim, f"{z}_indoor_temp_sensor", "measuredValue")
        row[f"set_{z}"] = sim._indoor_setpoint(z)
        row[f"valve_{z}"] = _get(sim, f"{z}_radiator_position", "scheduleValue")
        row[f"damper_{z}"] = _get(sim, f"{z}_damper_position", "scheduleValue")
        row[f"P_rad_{z}_W"] = _get(sim, f"{z}_radiator", "Power")
    return row


def rollout(env, act, start, end):
    u = env.unwrapped
    u.random_start = False
    u.global_start_time = start
    u.episode_length = int((end - start).total_seconds() / u.step_size)
    obs, _ = env.reset()
    rows = []
    for _ in range(u.episode_length):
        obs, reward, terminated, truncated, _ = env.step(act(obs))
        rows.append(snapshot(u.simulator, reward))
        if terminated or truncated:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["baseline", "rule18", "rl"], required=True)
    ap.add_argument("--window", default="season")
    ap.add_argument("--start", default=None, help="YYYY-MM-DD; with --end, overrides --window")
    ap.add_argument("--end", default=None)
    ap.add_argument("--air-scenario", default=None)
    ap.add_argument("--variant", default=DEFAULT_VARIANT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="best_model.zip")
    ap.add_argument("--policy-air-scenario", default=None,
                    help="load the RL policy trained on this scenario (default: --air-scenario)")
    args = ap.parse_args()

    air = load_air_scenario(args.air_scenario)
    if args.start and args.end:
        from dateutil.tz import gettz
        start = pd.Timestamp(args.start).to_pydatetime().replace(tzinfo=gettz("Europe/Copenhagen"))
        end = pd.Timestamp(args.end).to_pydatetime().replace(tzinfo=gettz("Europe/Copenhagen"))
        args.window = f"{args.start}_{args.end}"
    else:
        start, end = eval_windows()[args.window]
    if args.controller == "rl":
        env = build_env(start, end, eval_mode=True, variant=args.variant,
                        air_scenario=air.name, log_dir=None)
        pol_air = args.policy_air_scenario or air.name
        path = os.path.join(run_dirs(args.variant, pol_air, seed=args.seed)["log"], args.model)
        model = PPO.load(path, env=env, device="cpu")
        act = lambda obs: model.predict(obs, deterministic=True)[0]  # noqa: E731
        name = f"rl_{args.variant}_seed{args.seed}"
        if pol_air != air.name:
            name += f"_pol-{pol_air}"
    else:
        env = build_env(start, end, eval_mode=True, variant=None, air_scenario=air.name,
                        log_dir=None)
        env.unwrapped.simulator.damper_trim_enabled = False
        env.unwrapped.simulator.radiator_trim_enabled = False
        low, high = env.unwrapped.action_space.low, env.unwrapped.action_space.high
        target = np.full(low.shape, COMFORT_SETPOINT_C, dtype=np.float32)
        if args.controller == "rule18":
            target[-1] = 18.0
        a = np.clip(2.0 * (target - low) / (high - low) - 1.0, -1, 1).astype(np.float32)
        act = lambda obs: a  # noqa: E731
        name = args.controller

    rows = []
    for c_start, c_end in dst_safe_chunks(start, end):
        print(f"[{name}] {c_start} -> {c_end}")
        rows += rollout(env, act, c_start, c_end)
    df = pd.DataFrame(rows).set_index("time")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert("Europe/Copenhagen")
    lo, hi = comfort_bands_for_index(df.index)
    df["band_lo"], df["band_hi"] = lo[: len(df)], hi[: len(df)]

    out = os.path.join(RESULTS_DIR, "timeseries")
    os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"{name}_{air.name}_{args.window}.csv")
    df.to_csv(fn, float_format="%.4g")
    print(f"wrote {fn} ({len(df)} rows)")


if __name__ == "__main__":
    main()
