"""Shared RL config: paths + train/eval windows, single source of truth.

Read from `use_case/building_configs/skoven.yaml` so `skoven_RL_control.py`,
`model_eval.py`, and `baseline_eval.py` can't drift out of sync the way the
old hardcoded per-file datetime constants did (train/eval windows exceeded
the exported weather CSV coverage in one file but not the other).
"""
import datetime
import os

import numpy as np
import yaml
from dateutil.tz import gettz

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)

TZ = "Europe/Copenhagen"
POLICY_CONFIG_PATH = os.path.join(SCRIPT_DIR, "policy_input_output.json")
BUILDING_CONFIG_PATH = os.path.join(SCRIPT_DIR, "building_configs", "skoven.yaml")
LOG_DIR = os.path.join(SCRIPT_DIR, "logs")
PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")

STEP_SIZE = 600        # seconds
EPISODE_STEPS = int(3600 * 24 * 5 / STEP_SIZE)   # 5-day episodes

# --- RL control scenarios (model variants) ---------------------------------
# Both scenarios expose the SAME 5-D action space — 4 per-room indoor-temperature
# setpoints + 1 global supply-air-temperature setpoint — and the same cascade for
# the shared hydronic loop: the MEAN of the 4 room setpoints drives the
# outdoor-reset heating curve, which drives the untouched ECL310 PID/mixing valve.
#
# They differ in ONE controlled variable: which per-zone lever the room setpoints
# reach. That isolates the value of per-room HYDRONIC zoning, which is the
# hypothesis every earlier variant failed to test cleanly (the old `trim_enabled`
# flag gated the air and hydronic trims together, so they could not be separated).
#
#   air      — per-room VAV dampers only. Radiator valves stay fully open at the
#              energy-balance-sized flow, so the ONLY hydronic authority is the
#              shared supply-water setpoint. A room can be served differently from
#              its neighbours only by ventilation.
#   hydronic — dampers PLUS per-room radiator valves (TRV-style). A room's setpoint
#              error now also throttles its own radiator flow, so heat can be
#              redistributed between rooms rather than only added.
#
# The rule-based baseline disables BOTH trims and is therefore identical for the
# two scenarios — one incumbent, directly comparable across both.
VARIANTS = {
    "air": {
        "damper_trim": True,
        "radiator_trim": False,
        "description": "Per-room VAV dampers only; shared supply water is the sole hydronic lever",
    },
    "hydronic": {
        "damper_trim": True,
        "radiator_trim": True,
        "description": "Per-room VAV dampers + per-room radiator valves (hydronic zoning)",
    },
}
DEFAULT_VARIANT = "hydronic"


def variant_dirs(variant: str) -> dict:
    """Per-variant output paths, so concurrent scenario runs cannot clobber each
    other's checkpoints, tensorboard, monitors or plots."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
    log = os.path.join(LOG_DIR, variant)
    return {
        "log": log,
        "checkpoints": os.path.join(log, "checkpoints"),
        "plots": os.path.join(SCRIPT_DIR, f"plots_{variant}"),
        "plots_baseline": os.path.join(SCRIPT_DIR, f"plots_baseline_{variant}"),
    }

# ---------------------------------------------------------------------------
# Comfort band — FLAT [COMFORT_MIN_C, COMFORT_MAX_C] = [18, 24] °C.
#
# Comfort is a RANGE, not a fixed point: the supervisory RL controller emits
# per-room indoor-temperature setpoints and is only asked to keep every room
# inside this band while minimising energy. Excursions BELOW the min and ABOVE
# the max are both penalised (two-sided); anywhere inside the band costs zero
# comfort, so the only gradient inside is "use less energy".
#
# This is the single source of truth for the band, shared by:
#   - the reward       (skoven_RL_control.SkovenGymEnv.get_reward)
#   - the KPIs         (model_eval.plot_results)
#   - the baseline     (baseline_eval, via the shared plot_results KPIs)
# so the three cannot drift apart.
#
# The band was previously TIME-OF-DAY dependent (tight [19,24] by day, wide
# [12,30] at night for setback tolerance). It is now flat and time-invariant:
# the same band applies at every hour, which also means the reward no longer
# needs the datetime of the step. The comfort_band_for_* helpers below are kept
# (same signatures) so the reward/KPI/baseline call sites are unchanged — they
# now simply ignore the time argument.
COMFORT_MIN_C = 18.0
COMFORT_MAX_C = 24.0
# Kept as the baseline target / plot reference (a sensible operating point
# inside the band); the reward itself has no target-temperature term.
COMFORT_SETPOINT_C = 21.0


def comfort_band_for_datetime(dt) -> tuple:
    """(min, max) comfort bounds [°C]. Flat band — `dt` is ignored."""
    return COMFORT_MIN_C, COMFORT_MAX_C


def comfort_bands_for_index(index):
    """Vectorised (min_arr, max_arr) comfort bounds [°C] for a pandas
    DatetimeIndex. Flat band, so both arrays are constant — kept as arrays so
    the eval/baseline KPI code can score a whole trajectory elementwise."""
    n = len(index)
    return np.full(n, COMFORT_MIN_C), np.full(n, COMFORT_MAX_C)


def load_building_config() -> dict:
    with open(BUILDING_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def load_rl_windows():
    """Returns (train_start, train_end, eval_start, eval_end) as tz-aware
    datetimes in Europe/Copenhagen, parsed from skoven.yaml."""
    cfg = load_building_config()
    tz = gettz(TZ)

    def parse(s: str) -> datetime.datetime:
        return datetime.datetime.combine(
            datetime.date.fromisoformat(s), datetime.time.min, tzinfo=tz
        )

    return (
        parse(cfg["train_start"]), parse(cfg["train_end"]),
        parse(cfg["eval_start"]), parse(cfg["eval_end"]),
    )


# ---------------------------------------------------------------------------
# DST-transition avoidance.
#
# dateutil's gettz() returns a SINGLETON tzinfo object per zone name, so any
# two Europe/Copenhagen datetimes we construct end up sharing the identical
# tzinfo instance. CPython's aware-datetime subtraction has a fast path for
# "same tzinfo object" that subtracts naive wall-clock fields WITHOUT
# re-resolving each operand's utcoffset — which is wrong whenever a DST
# transition falls between the two instants (confirmed empirically: a
# 720-step/600s window starting before an Oct DST fall-back reports 432000s
# elapsed via direct subtraction, but is actually 435600s / 726 real steps).
# Twin4Build's `Simulator.get_simulation_timesteps` and the CSV loader's
# `pandas.date_range` disagree in exactly this way, crashing with a shape
# mismatch. There is no safe way to fix this from the caller's side other
# than never handing Twin4Build a simulation window that crosses a
# transition — hence the helpers below.
def _last_sunday(year: int, month: int) -> datetime.date:
    next_month = (
        datetime.date(year + 1, 1, 1) if month == 12
        else datetime.date(year, month + 1, 1)
    )
    last_day = next_month - datetime.timedelta(days=1)
    offset = (last_day.weekday() - 6) % 7  # Monday=0 .. Sunday=6
    return last_day - datetime.timedelta(days=offset)


def dst_transition_instants(start: datetime.datetime, end: datetime.datetime) -> list:
    """EU DST transitions (last Sunday of March / October, 01:00 UTC) that
    fall within [start, end]."""
    instants = []
    for year in range(start.year, end.year + 2):
        for month in (3, 10):
            d = _last_sunday(year, month)
            instant = datetime.datetime(d.year, d.month, d.day, 1, 0, tzinfo=datetime.timezone.utc)
            if start <= instant <= end:
                instants.append(instant)
    return sorted(instants)


def dst_safe_chunks(start: datetime.datetime, end: datetime.datetime) -> list:
    """Split [start, end) into sub-windows that never cross a DST transition
    — used to run a long eval/baseline simulation as several back-to-back
    segments instead of one continuous (and DST-unsafe) run."""
    bounds = [start] + dst_transition_instants(start, end) + [end]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def dst_excluding_periods(start: datetime.datetime, end: datetime.datetime,
                           episode_length: int, step_size: int) -> list:
    """`T4BGymEnv(excluding_periods=...)` value that blocks any randomly
    sampled `episode_length`-step start time whose episode window would
    straddle a DST transition."""
    episode_span = datetime.timedelta(seconds=episode_length * step_size)
    return [
        (instant - episode_span, instant + datetime.timedelta(days=1))
        for instant in dst_transition_instants(start, end)
    ]


def window_step_count(start: datetime.datetime, end: datetime.datetime,
                       step_size: int) -> int:
    """Number of `step_size`-second steps spanning [start, end), computed
    DST-safely: summed over dst_safe_chunks so no elapsed-time subtraction
    ever crosses a transition (which dateutil's singleton tzinfo would get
    wrong — see the note above). Used to size a full-window eval episode."""
    return sum(
        int(round((b - a).total_seconds() / step_size))
        for a, b in dst_safe_chunks(start, end)
    )
