"""Long free-run check of a Stage-1 envelope fit against the measured room temps.

The Stage-1 fit uses a 7-day window, which cannot constrain modes slower than a
few days (huge C_wall, solar gain into the wall). This script runs the
envelope-only model (measured heat-input boundary) over a multi-week window and
reports per-room RMSE / bias overall and per week, so a slow drift shows up as a
growing weekly bias.

    uv run python scripts/envelope_longrun_check.py                       # current pickle
    uv run python scripts/envelope_longrun_check.py --pickle path/to/result.pickle \
        --start 2025-01-06 --end 2025-03-31
"""
import argparse
import datetime
import os
import sys

import numpy as np
import pandas as pd
from dateutil.tz import gettz

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

import twin4build as tb  # noqa: E402
from aarhus_model.skoven_model import (  # noqa: E402
    DATA_DIR, ENVELOPE_RESULT_PICKLE, ZONES, get_model, make_envelope_fcn,
)

TZ = "Europe/Copenhagen"
STEP = 600


def simulate(pickle, start, end):
    model = get_model(id="skoven_envelope_longrun", fcn_=make_envelope_fcn(True),
                      calibration_mode=True)
    if pickle:
        model.load_estimation_result(pickle)
    tb.Simulator(model).simulate(start_time=start, end_time=end, step_size=STEP)
    out = {}
    for z in ZONES:
        arr = (model.components[f"{z}_indoor_temp_sensor"].output["measuredValue"]
               .history(i_s=0, i_c=0).detach().cpu().numpy().reshape(-1))
        idx = pd.date_range(start, periods=len(arr), freq=f"{STEP}s").tz_convert("UTC")
        sim = pd.Series(arr, index=idx)
        obs = pd.read_csv(os.path.join(DATA_DIR, f"{z}_indoor_temperature.csv"),
                          index_col=0, parse_dates=True)["value"]
        obs.index = pd.to_datetime(obs.index, utc=True)
        out[z] = pd.concat([sim.rename("sim"), obs.rename("obs")], axis=1).dropna()
    return out


def report(out, label=""):
    rows, weekly = [], {}
    for z, j in out.items():
        e = j.sim - j.obs
        rows.append(dict(zone=z, rmse=np.sqrt((e ** 2).mean()), bias=e.mean(),
                         sim_mean=j.sim.mean(), obs_mean=j.obs.mean()))
        weekly[z] = e.resample("W").mean()
    df = pd.DataFrame(rows).set_index("zone")
    print(f"\n== {label} overall (sim - obs, °C) ==")
    print(df.round(2).to_string())
    w = pd.DataFrame(weekly)
    w.index = w.index.strftime("%m-%d")
    print(f"\n== {label} weekly mean bias (°C) ==")
    print(w.round(2).T.to_string())
    return df, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle", default=ENVELOPE_RESULT_PICKLE)
    ap.add_argument("--start", default="2025-01-06")
    ap.add_argument("--end", default="2025-03-31")
    ap.add_argument("--csv", default=None, help="write the aligned series here")
    args = ap.parse_args()
    tz = gettz(TZ)
    start = datetime.datetime.fromisoformat(args.start).replace(tzinfo=tz)
    end = datetime.datetime.fromisoformat(args.end).replace(tzinfo=tz)
    out = simulate(args.pickle, start, end)
    report(out, f"{os.path.basename(os.path.dirname(args.pickle))} {args.start}..{args.end}")
    if args.csv:
        pd.concat({z: j for z, j in out.items()}, axis=1).to_csv(args.csv, float_format="%.3f")


if __name__ == "__main__":
    main()
