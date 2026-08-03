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
- 1 global AHU supply-air-temperature setpoint `supply_air_temp_setpoint_sensor` (14–30 °C)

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
reward = -(0.8 * comfort_norm + 0.2 * energy_norm)
comfort_norm = mean_zones(°C outside the flat [18,24] band) / 2 °C
energy_norm  = (radiator heat kW + AHU fan+coil kW) / 10 kW
```

Two normalized, always-on terms; no gating, no target-temperature pull, no
in-band gradient other than "use less energy". The full rationale (why the old
comfort gate, AHU discount, and exponential violation were removed) is in the
`get_reward` docstring and comments.

## Workflow

```bash
# train (per variant; ~500k steps, PPO)
.venv/bin/python use_case/skoven_RL_control.py --variant hydronic
.venv/bin/python use_case/skoven_RL_control.py --variant air

# quick wiring check
.venv/bin/python use_case/skoven_RL_control.py --smoke

# evaluate the saved best model on the held-out winter window
.venv/bin/python use_case/skoven_RL_control.py --eval --variant hydronic

# RL vs rule-based baseline (KPI table + trajectory plots; --models for
# multi-checkpoint robustness)
.venv/bin/python use_case/baseline_eval.py --compare --variant hydronic

# training-curve diagnostics from a TensorBoard run dir
.venv/bin/python scripts/plot_rl_training.py --run-dir use_case/logs/hydronic/PPO_1 \
    --out use_case/plots_rl_training/training_stats.png --title "..."
```

Outputs are variant-scoped (`rl_config.variant_dirs`): logs/checkpoints/best
model under `use_case/logs/<variant>/`, trajectory plots under
`use_case/plots_<variant>/` and `use_case/plots_baseline_<variant>/`.

Train/eval windows come from `use_case/building_configs/skoven.yaml`; episodes
are 5 days at 600 s steps, and eval runs the full winter window DST-safely
(`rl_config.dst_safe_chunks` — Twin4Build cannot simulate across a DST
transition).

## Model-validation plots (calibration side)

- `scripts/validation_plots.py` — simulated-vs-measured overlays, scatter
  panels, CV-RMSE/NMBE table, AHU diagnostics, spring energy-consistency check.
- `scripts/analyze_calibration.py` — per-signal RMSE for a chosen window.
- `scripts/closed_loop_diagram.py` — closed-loop substation block diagram.
