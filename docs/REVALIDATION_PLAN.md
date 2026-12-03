# Re-validation Plan — Calibration, RL Policies, Air-Loop Sensitivity

_Drafted 2026-11-16 against `main` @ `4aeec9e` and the conference draft
`aarhus_skoven.pdf` (version 2026-09-07, submitted to Appl. Sci.)._

## 0. Why

The draft's headline saving (−19.7 % / 30 d, −12.9 % / 90 d) sits almost
entirely in the AHU coil, a component with **no telemetry**. The assumptions that
make the coil large are a constant **3 ACH, 24/7**, an **idealized coil with no
capacity limit**, and a **nominal fan curve**. On the twin these give a winter mean
total of about 6.5 kW, against a provisional heat meter reading of about 0.9 kW
(5–7× more). This plan:

1. records how far the repo can reproduce the draft;
2. re-runs calibration and RL training from a single pinned spec;
3. measures how much the result depends on the air-loop assumptions.

Decisions already taken (2026-11-16):
- The code that produced the draft's Table 2 is **lost**. The **draft's settings are
  the spec**, and the code is brought in line with them (Phase 1).
- Sensitivity is **hybrid**: the reference policy and the baseline are re-evaluated on
  the full scenario grid, and only 2–3 key scenarios are retrained.
- Parameters to vary: **ventilation rate (ACH)**, **occupancy schedule**, **coil
  capacity / fan power**. Heat-recovery effectiveness stays fixed at 0.75 / 0.70.

---

## 1. How the draft compares with the repo

Raw run outputs (`use_case/logs/`, `plots_*/`, `generated_files/models/`) are
gitignored and **not available**, so the draft's Table 2 can't be checked
against stored outputs. The table compares the draft with committed code,
committed docs and the last recorded run (deleted doc
`RL_CONTROL_NEXT_STEPS.md` @ `e230715`).

| Item | Draft | Repo (`4aeec9e`) | Status |
|---|---|---|---|
| Table 1 zone CV-RMSE / NMBE (air active and inactive) | 2.39/2.45/2.87/5.80; 3.15/2.26/3.57/4.60 | `CALIBRATION_RUNBOOK.md`: identical | ✅ match |
| Supply / return CV-RMSE | 26.9 / 43.5 | identical | ✅ |
| Heating curve | 23.6 + 1.2·(21 − T_oa) | `skoven.yaml` s = 1.2, b = 23.6 | ✅ |
| Train / eval windows | 2024-25 / 2025-26, Dec 1 – Mar 1 | `skoven.yaml` | ✅ |
| Comfort band, v_ref, P_ref | [18,24], 2 °C, 10 kW | identical | ✅ |
| Coil priced at true power | yes (`heatingPower`) | yes | ✅ |
| Eval callback on full held-out window | yes | yes (`window_step_count`) | ✅ |
| Observation count | 17 model outputs | 17 in `policy_input_output.json` | ✅ |
| Baseline radiator valve | "fixed 0.77", but also "radiators fully open" (§2.4) | `RADIATOR_BASE_POSITION = 1/1.3 = 0.77` | ⚠️ draft contradicts itself; 0.77 is correct |
| Baseline 90-d radiator energy | 2778.0 kWh | last recorded run: 2778 kWh | ✅ consistent |
| Baseline 90-d AHU energy | 11 234 kWh | last recorded run: 802 kWh (coil read as 0 then) | ✅ explained by the coil-port fix |
| Reward weights w_c / w_e | **0.6 / 0.4** | **0.8 / 0.2** (`--w-comfort` can override) | ❌ |
| γ | **0.997** | **0.99** | ❌ |
| Entropy coefficient | **0.01** | **0.0** | ❌ |
| Supply-air action range | **[18,30] °C** ("18 °C action floor") | **[14,30] °C** (18 is only the economizer floor) | ❌ |
| Evaluation at 60 s | 4-d and 30-d rows | **not implemented**: `STEP_SIZE = 600` everywhere | ❌ |
| Table 2 RL numbers, checkpoint sensitivity (0.8 % terminal) | reported | no stored logs | ❓ cannot verify |

**Method issue in the draft (not just a mismatch).** Forecast observations are
step-indexed (`forecast_horizon=50` steps). At 600 s that covers 8.3 h; when the same policy
runs at 60 s it covers only 50 min. So "evaluated unchanged at 60 s" feeds the policy an
input distribution it never saw in training. Either make forecasts time-based (resample to a
fixed 8.3 h horizon whatever the step), or report the 600 s numbers as the headline
(see Phase 1.4).

---

## 2. Phase 0 — Make the environment runnable and reproducible

**Status (2026-11-16): done.**
- Twin4Build pinned to dev `74e4b0a9` (2026-07-24, branch `aarhus-pin`): the last
  dev commit with both the gym stepping API (`_assign_component_inputs`, absent on
  `main`) and `BuildingSpaceThermalTorchSystem.adjacentZoneTemperature` (removed on
  dev 2026-07-30 by the WallTorchSystem refactor).
- `psycopg2` replaced by `psycopg2-binary` via a uv override (twin4build imports
  it at module load; the source build needs libpq headers).
- Run with `CI=1` (Twin4Build's curses progress UI fails without a TTY).
- Timing (16-core WSL, 7 GB): ~10 ms per sim step; PPO training ~70 steps/s
  → ~2 h per 500k-step run plus ~30 min of full-season eval callbacks.
- `run_config.json` per run (SHAs, hyperparameters, scenario, windows), `--seed`,
  committed `results/kpis.csv` + `results/rl/.../run_config.json`.
- Bug fixed: the radiator-sizing cache was keyed only on the date window, so a
  re-calibrated (or not-yet-calibrated) envelope silently reused stale sizing.
  Now keyed on the envelope pickle's mtime too.

Prerequisites. None of these are available on this machine right now:
- [ ] `uv` installed; `../Twin4Build` checked out (editable dependency in
      `pyproject.toml`). **Pin the Twin4Build commit** in this doc and in each run's metadata.
- [ ] Raw source data (BMS xlsx, ReMoni, meters) if Step 1 export needs re-running.
      The committed processed CSVs cover the current windows, so this is optional.
- [ ] `uv run python use_case/skoven_RL_control.py --smoke` passes.
- [ ] **Timing benchmark:** wall-clock for one 5-day episode and for one 90-day eval at
      600 s. This sets the compute budget for Phases 3–4.

Reproducibility changes (small, do first):
- [ ] Every run writes a `run_config.json` (git SHA, Twin4Build SHA, all reward / PPO /
      air-loop parameters, seed, windows) next to its logs.
- [ ] Explicit `--seed` for PPO and env.
- [ ] Commit a **results summary** (`results/<run_id>/kpis.csv`, small PNGs). `logs/`
      stays gitignored, so the tables in the paper must not depend on files that live on
      one machine only.

## 3. Phase 1 — Bring the code in line with the draft spec

**Status (2026-11-16): done** (items 1–5; item 6 runs after calibration).
Implemented as: reward 0.6/0.4, γ 0.997, ent 0.01 (`PPO_KWARGS`); supply-air
[18,30] °C; `air_loop` block in `skoven.yaml` + `aarhus_model/air_loop.py` +
`--air-scenario` on training/eval/baseline; `--policy-air-scenario` for Tier-A
re-evaluation; `--step-size`/`--eval-step-size` with `forecast_stride`; named eval
windows `season`/`dec_4d`/`dec_30d`; KPIs `total_energy_kWh`, `ahu_share_pct`,
fan/coil split, `coil_saturated_hours`, mean supply-air/water temperatures.
Design choices: fan + heat-recovery design flows scale with ACH/3 (constant SFP);
dampers stay oversized 2× the scenario's design flow (same relative RL boost
authority); in setback the dampers sit at the setback flow with no RL trim; the
coil cap is a post-step clamp (exact, no delay); a stopped fan still draws its
7 W polynomial constant term (negligible).

1. Defaults: `W_COMFORT=0.6`, `W_ENERGY=0.4`, `gamma=0.997`, `ent_coef=0.01`.
2. Supply-air action range: `[18, 30]` in `policy_input_output.json`.
3. **Air-loop scenario config.** Move ventilation / coil / fan assumptions out of
   `AHU_DEFAULTS` constants into an `air_loop:` block in `skoven.yaml`, plus a
   `--air-scenario <name>` CLI flag on training, eval and `baseline_eval.py`. Scenario
   output dirs: `logs/<variant>/<air_scenario>/`. Parameters:
   - `ventilation_ach` (design rate, occupied)
   - `schedule`: `continuous` | `occupied` (weekday hours) with `setback_ach` outside them
   - `coil_capacity_kW` (`null` = unlimited, as now)
   - `fan_nominal_power_W` (or SFP)

   The occupancy schedule needs a time-varying ventilation flow. Implement it in
   `SupervisorySetpointGymSimulator` by scaling the damper baseline position, so the RL
   and baseline paths share one mechanism. If `CoilTorchSystem` has no native capacity
   limit, cap the coil by clipping the effective supply-air setpoint so that
   `ṁ·cp·(T_set − T_after_HR) ≤ Q_cap`, and add a KPI for capacity-saturated hours.
4. **Evaluation resolution.** Implement `--eval-step-size` (60 / 600 s) with
   **time-based forecasts** (§1 method issue). Report the 600 s results as primary
   and 60 s as a robustness check.
5. Add a `total_energy_kWh` KPI and an `ahu_share_pct` KPI to the compare table.
6. Re-run `--smoke` and a 7-day compare to check the wiring.

## 4. Phase 2 — Re-run calibration

Follows `CALIBRATION_RUNBOOK.md` Steps 2–4 (envelope AD → closed-loop AD + radiator
sizing → validation), at the **reference air loop (3 ACH, continuous)**.

- Acceptance: reproduce Table 1 within ±0.3 pp CV-RMSE per signal. If it does not
  reproduce, the new numbers replace Table 1 and the reason is noted.
- **New: energy-closure check per air scenario.** Jan 2025 (envelope window) is the only
  winter window with heat-meter coverage. Simulate the full sim-mode model with the
  baseline controller over 15–22 Jan 2025 for each air scenario and report
  `(radiator + coil) / meter` energy. This is the only data-based handle on which air-loop
  assumption is realistic. Caveats: the meter ID is provisional (r = 0.31), and
  whether the real AHU coil is on the district-heating meter is unknown (see
  open questions).
- Calibration itself is close to insensitive to ACH (during calibration the coil
  setpoint follows return air, so it is neutral). Re-calibrate per scenario only if
  zone CV-RMSE moves by more than 0.5 pp under a scenario; otherwise share one
  calibration.

### Status (2026-11-16): done, after three model fixes

Logs: `results/calibration/stage{1_envelope,2_hydronic}.log`, `validation.log`; plots in
`scripts/plots/`. Twin4Build pinned at dev `74e4b0a9`.

**Stage 1 (envelope, 2025-01-15..22, maxiter 40).** It stopped at the iteration cap, but
the objective had flattened. RMSE: a 0.25 / b 0.26 / c 0.21 / d 0.67 °C (mean 0.39), so
every zone passes the < 1 °C gate. About 19 min.

**A first Stage 2 run exposed three problems, all now fixed:**

1. **Twin4Build radiator UA bug, so radiators were 10× too conductive.**
   - Cause: `SpaceHeaterTorchSystem.initialize()` writes the solved UA with
     `UA.data.fill_()`, i.e. into the *normalised* slot of a Parameter whose placeholder
     froze max = 10. `UA.get()` therefore returned 111 instead of 11.1 W/K. The same
     code is on Twin4Build `main` and the issue-99 branch (`UA.data = ...`).
   - Effect: water left every radiator at room temperature. Simulated return was flat at
     21.5 °C against 37 °C measured, and the sizing under-rated the radiators (887 W
     rating, 1414 W delivered).
   - This, not a modelling assumption, was the draft's return-water error (43.5 % /
     −42.7 %).
   - Fix (`skoven_model._pin_radiator_ua`): UA is computed from the nominal rating with
     the same steady-state n-element equations, written in physical units, and
     `initialize_UA=False`. Worth reporting upstream.
2. **Radiators re-sized with the correct UA.**
   - Rating 1425 W total (356 W per radiator), design flow 0.0059 kg/s per radiator
     (was 0.0037).
   - Realised output at the zone match is 1392 W (98 % of the rating, so
     self-consistent).
3. **ECL310 PID: Ti fixed at 1800 s; kp fitted within [0.001, 0.06].**
   - Free, Ti ran to its 60 s bound, a numerical artefact: there are no actuator
     dynamics and the step is 600 s.
   - In a sweep at Ti = 1800 s, the supply oscillated 7–12 K per step at kp ≥ 0.1, while
     kp = 0.05 was smooth at both 600 s and 60 s steps.

**Stage 2 refit:** converged in 12 iterations, kp = 0.0517, radiator thermal mass about
2690 J/K in every zone.

| Signal | Draft CV-RMSE / NMBE (%) | Re-run CV-RMSE / NMBE (%) |
|---|---|---|
| Room A | 2.39 / −0.45 | 2.40 / −0.06 |
| Room B | 2.45 / +1.42 | 4.00 / +3.36 |
| Room C | 2.87 / −2.55 | 1.57 / −0.50 |
| Room D | 5.80 / −4.53 | 4.55 / −2.78 |
| Supply water | 26.9 / −19.5 | **9.09 / −1.35** |
| Return water | 43.5 / −42.7 | **6.20 / −0.98** |

The re-run numbers replace Table 1. Rooms are about the same, except B (worse) and C/D
(better). The water temperatures move from failing to within the usual ASHRAE-14-style
hourly limits (CV-RMSE < 30 %, NMBE ±10 %).

Remaining notes:

- **Residual PID chatter at low load.** In the spring check, total radiator power shows
  a sawtooth of about ±150 W during low-load nights. It is small next to the old
  150–1400 W swings, and the mean is unaffected. If it shows up in RL training (60 s
  eval), tighten the kp upper bound to about 0.03.
- **The spring heat-meter closure is meaningless.** The meter reads about 5 kW for
  about 6 h, then 0 W for the rest of 31 Mar–5 Apr 2025, so the total heat-power
  CV-RMSE of 844 % is not a model metric. Do the closure check on Jan 2025 instead
  (above).

**Comfort band (decision 2026-11-16).**
- Occupied (`air_loop.occupied_hours`, placeholder Mon–Fri 06:30–17:00): [18, 24] °C.
- Unoccupied: relaxed to [16, 26] °C.
- Applies under all air scenarios. Configured in `skoven.yaml: comfort`.
- Read by `rl_config` for the reward, KPIs and baseline.

**Post-fix checks:**
- `--smoke` passes.
- Baseline, reference air loop, `dec_4d`, 600 s:
  - Total 556.0 kWh: radiators 95.7, AHU 460.4 (coil 424.7, fan 35.6).
  - **AHU share 82.8 %.**
  - 100 % in band; mean RMSE to 21 °C 0.45 °C.
- Earlier, `build_env` started clamping `episode_length` to the window, so short eval
  windows no longer crash.

## 5. Phase 3 — Reference RL policy (reproduces the draft's Table 2)

- Variant `hydronic`, air scenario `ref_3ach_continuous`, Phase-1 spec, 500k steps,
  **3 seeds**. The draft's "checkpoint-sensitive" finding makes seed variance a fair
  reviewer question.
- Report per seed: eval-selected checkpoint and terminal checkpoint
  (`baseline_eval.py --compare --models ...`), on the 4-d / 30-d / 90-d windows.
- Acceptance: savings within a few points of the draft (19.7 % / 12.9 %) with 0
  violation. If not, the re-run numbers become the paper's numbers and the draft
  text is updated. Either way Table 2 is regenerated from committed `kpis.csv`.
- Also run `--variant air` once, to quantify how much of the saving needs the per-room
  TRV retrofit (a cheap ablation that strengthens the paper).

## 6. Phase 4 — Air-loop sensitivity analysis

### Scenario grid

| ID | ACH (occupied) | Schedule | Coil cap | Fan | Purpose |
|---|---|---|---|---|---|
| S0 `ref` | 3.0 | continuous | ∞ | 800 W | draft assumption |
| S1 | 2.0 | continuous | ∞ | 800 W | ACH sweep |
| S2 | 1.5 | continuous | ∞ | 800 W | ACH sweep |
| S3 | 0.9 | continuous | ∞ | 800 W | ACH sweep (draft's quoted occupied rate) |
| S4 | 3.0 | occupied + setback | ∞ | 800 W | schedule effect at reference rate |
| S5 | 1.5 | occupied + setback | ∞ | 800 W | ACH × schedule |
| S6 | 0.9 | occupied + setback | ∞ | 800 W | **"realistic day-care"** |
| S7 | 3.0 | continuous | design-sized* | 800 W | coil cap |
| S8 | 3.0 | continuous | 0.5 × design | 800 W | coil cap (tight) |
| S9 | 3.0 | continuous | ∞ | 400 W / 1600 W | fan power ±2× |
| S10 | 0.9 | occupied + setback | design-sized* | 800 W | realistic + capped |
| S★ | (from Phase 2) | | | | **meter-anchored**: the scenario whose Jan-2025 closure ratio is closest to 1 |

\*Design-sized = coil load to heat the post-heat-recovery air to 21 °C at the Aarhus
design outdoor temperature (−12 °C) and the scenario's flow.
Occupied hours default to **Mon–Fri 06:30–17:00** with setback 0 ACH (to be confirmed).

Expected magnitude (back-of-envelope, 2 °C outdoor, ε = 0.75): the coil at 3 ACH
continuous is about 5.5 kW; at 0.9 ACH about 1.6 kW; adding the occupied schedule
(about 52 of 168 h) brings it to about 0.5 kW. The AHU share of baseline energy
therefore falls from about 80 % to roughly 20–40 %, and since the agent's main lever is
the coil, **the headline percentage is expected to shrink substantially**. The
sensitivity analysis exists to quantify this before a reviewer does.

### Tier A — re-evaluate (all scenarios)
Baseline and the Phase-3 reference policy (best seed + terminal) on the 90-day
eval window at 600 s for S0–S10 and S★. Note: under S1–S10 the reference policy is
out of distribution. That is intended: it measures robustness, not attainable savings.

### Tier B — retrain (3 scenarios)
S0 (already done in Phase 3), **S6** (realistic) and **S★** (meter-anchored), 3
seeds each. The retrained-vs-re-evaluated gap shows how much of the saving is
specific to the policy versus to the scenario.

### Outputs
- Table: per scenario, baseline radiator / AHU / total kWh, AHU share, RL total
  (re-eval and retrained where available), savings % and kWh, comfort (D, band %),
  coil-saturated hours.
- **Tornado chart** of savings % around S0 (one parameter at a time); a **heat-map**
  of savings over ACH × schedule.
- Mechanism check per Tier-B scenario: does the agent still drop the supply-air setpoint
  to the floor and buy back heat through the radiators? Report supply-air setpoint
  mean, valve mean, and radiator vs AHU deltas.
- Closure plot: Jan-2025 model / meter ratio per scenario, next to the savings %.

## 7. Phase 5 — Update the paper
- Regenerate Tables 1–2 from committed `kpis.csv`; add a sensitivity table and figure.
- Turn §3.3's first limitation from a caveat into a quantified result: "savings
  range from X % (3 ACH continuous) to Y % (0.9 ACH occupied); under the
  meter-anchored scenario Z %".
- Fix §2.4 "radiators fully open" → fixed sized position 0.77.
- State the 60 s / forecast-horizon handling, or drop the 60 s rows.
- Possibly reframe the abstract headline around the realistic or meter-anchored
  scenario rather than S0.

## 8. Compute estimate
Training is about 500k steps per run. Tier-B + Phase-3 = 3 seeds × (S0, S6, S★) + 1 `air`
ablation = **10 training runs**, plus about 24 ninety-day evaluations for Tier A. Fill in
wall-clock after the Phase-0 benchmark. Runs are independent and parallelize across cores
(`device="cpu"`).

## 9. Open questions
1. Is the real AHU heating coil fed by the same district-heating substation and meter
   (`5344947`)? This decides whether the Jan-2025 closure check can constrain the air loop.
2. Does the building's AHU have any nameplate data (design airflow, coil kW, SFP)? Even a
   datasheet would replace an assumption.
3. Actual opening hours of Skoven, and is ventilation switched off or reduced outside
   them?
4. Is three seeds per training run enough for the venue, or is five wanted?
