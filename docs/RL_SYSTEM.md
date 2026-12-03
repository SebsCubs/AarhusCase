# Skoven RL Control — Current System

Current state of the RL control layer on the calibrated Skoven digital twin.
Model calibration is covered separately in `CALIBRATION_RUNBOOK.md`. Historical
planning docs (v1 direct-actuator control, the v2 plan, retracted pre-coil-fix
runs) have been removed; the implementation below is the single source of truth,
with the detailed rationale in the referenced docstrings.

## Control architecture (supervisory setpoints)

The agent emits **setpoints**, not actuator commands — 5 continuous actions
(`use_case/policy_input_output.json`):

- 4 per-room indoor-temperature setpoints `{zone}_indoor_temp_setpoint` (18–26 °C)
- 1 global AHU supply-air-temperature setpoint `supply_air_temp_setpoint_sensor` (18–30 °C)

`SupervisorySetpointGymSimulator` (`use_case/skoven_RL_control.py`) turns these
into low-level signals every step, leaving the ECL310 supply-water PID + mixing
valve untouched:

1. **Shared hydronic loop** — the MEAN of the 4 room setpoints drives the
   outdoor-reset heating curve (`aarhus_model/heating_curve.py`) → supply-water
   setpoint → ECL310 PID.
2. **Supply air** — the RL setpoint drives the coil/heat-recovery, with the
   economizer kept as a cooling-only safety floor.
3. **Per-room air trim** — each room's VAV damper opens above its 3-ACH baseline
   toward the room's own setpoint when the supply air is on the helpful side.
4. **Per-room radiator trim (TRV)** — each room's radiator valve modulates around
   its energy-balance-sized baseline flow (`RADIATOR_BASE_POSITION`, boost up to
   `RADIATOR_OVERSIZE_FACTOR`× via the oversized valve) on the room's own
   setpoint error. Constants tuned in `scripts/tune_radiator_valve.py`.

## Model variants (`use_case/rl_config.py` — `VARIANTS`)

Two scenarios, same 5-D action space, differing only in whether the per-room
radiator valves are an active lever — this isolates the value of hydronic zoning:

| variant    | damper trim | radiator-valve trim | hydronic authority |
|------------|-------------|---------------------|--------------------|
| `air`      | on          | **off** (valves fixed at sized flow) | shared supply-water setpoint only |
| `hydronic` | on          | **on** (per-room TRV) | shared setpoint + per-room valves |

The rule-based baseline (`use_case/baseline_eval.py`) disables BOTH trims and
holds all setpoints at 21 °C — one conventional incumbent (outdoor-reset curve +
constant 3-ACH ventilation), identical for and comparable across both variants.

## Observations

`policy_input_output.json`: outdoor temperature, supply/return water
temperatures, fan power, supply-air temperature, 4 zone temperatures, 4 damper
airflows, 4 setpoint readbacks, time-of-day/week/year embeddings, and 50-step
forecasts of outdoor temperature and global irradiation.

## Reward (`SkovenGymEnv.get_reward`)

```
reward = -(0.6 * comfort_norm + 0.4 * energy_norm)
comfort_norm = mean_zones(°C outside the band) / 2 °C
# band: [18,24] occupied (Mon–Fri 06:30–17:00), [16,26] otherwise (skoven.yaml: comfort)
energy_norm  = (radiator heat kW + AHU fan+coil kW) / 10 kW
```

Two normalized, always-on terms; no gating, no target-temperature pull, no
in-band gradient other than "use less energy". The full rationale (why the old
comfort gate, AHU discount, and exponential violation were removed) is in the
`get_reward` docstring and comments.

## Air-loop scenarios (`skoven.yaml: air_loop`, `aarhus_model/air_loop.py`)

The AHU has no telemetry, so its assumptions are a named scenario rather than
constants: design ventilation rate (ACH), schedule (`continuous` or `occupied`
day-care hours with a setback rate), coil capacity (unlimited idealized coil, or a
fraction of the design load at −12 °C), and fan-power scale. `ref_3ach_continuous`
(the default) is the model the conference draft was built on. The same scenario
name sizes the AHU in the model build and drives the supervisory simulator
(time-varying damper baseline, no damper trim while in setback, post-step coil-cap
override). See `docs/REVALIDATION_PLAN.md` §6 for the sensitivity grid.

## PPO protocol (conference-draft spec)

`gamma=0.997`, linear LR 3e-4→0, `n_steps=720` (one 5-day episode), minibatch 120,
10 epochs, `ent_coef=0.01`, 500k steps, seed via `--seed`. The eval callback scores
the full held-out season and keeps `best_model.zip`. Every run writes
`run_config.json` (git + Twin4Build SHAs, all hyperparameters, scenario, windows).

## Workflow

Environment: Twin4Build pinned to dev commit `74e4b0a9` (checked out as branch
`aarhus-pin` in `../Twin4Build`); run with `CI=1` (disables Twin4Build's curses
progress UI, which fails without a TTY).

```bash
# quick wiring check (any scenario / step size)
CI=1 uv run python use_case/skoven_RL_control.py --smoke [--air-scenario ach0p9_occupied] [--eval-step-size 60]

# train (per variant / air scenario / seed)
CI=1 uv run python use_case/skoven_RL_control.py --variant hydronic --air-scenario ref_3ach_continuous --seed 0

# RL vs rule-based baseline on named windows (season, dec_4d, dec_30d) and step size
CI=1 uv run python use_case/baseline_eval.py --compare --seed 0 --windows season,dec_30d,dec_4d
CI=1 uv run python use_case/baseline_eval.py --compare --seed 0 --windows dec_30d --step-size 60

# Tier-A sensitivity: a policy trained on one air scenario, scored on another
CI=1 uv run python use_case/baseline_eval.py --compare --air-scenario ach0p9_occupied \
    --policy-air-scenario ref_3ach_continuous --seed 0
```

At a 60 s step, forecasts keep their 600 s spacing (`forecast_stride`), so the
policy sees the same 8.3 h forecast window it was trained on.

Outputs: `use_case/logs/<variant>/<air_scenario>/seed<N>/` (checkpoints,
best_model, TensorBoard; gitignored), `use_case/plots/...` (gitignored), and the
committed summaries `results/kpis.csv` (one row per baseline / policy evaluation)
and `results/rl/<variant>/<air_scenario>/seed<N>/run_config.json`.

Train/eval windows come from `use_case/building_configs/skoven.yaml`; episodes
are 5 days at 600 s steps, and eval runs DST-safely
(`rl_config.dst_safe_chunks` — Twin4Build cannot simulate across a DST
transition).

## Model-validation plots (calibration side)

- `scripts/validation_plots.py` — simulated-vs-measured overlays, scatter
  panels, CV-RMSE/NMBE table, AHU diagnostics, spring energy-consistency check.
- `scripts/analyze_calibration.py` — per-signal RMSE for a chosen window.
- `scripts/closed_loop_diagram.py` — closed-loop substation block diagram.
