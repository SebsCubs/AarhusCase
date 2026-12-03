"""Skoven RL training script.

Trains a PPO agent on the Skoven T4B model to optimise district-heating
consumption and thermal comfort, using measured reward signals.

Reward — TWO NORMALIZED TERMS (direct per-step cost, NOT a Δ):
    reward = -(W_COMFORT * comfort_norm + W_ENERGY * energy_norm)

    comfort_norm = mean_zones(viol) / COMFORT_VIOL_REF_C
    energy_norm  = (heat_kW + ahu_kW) / ENERGY_REF_KW

where viol is the two-sided excursion [°C] from the FLAT [18,24] °C comfort band
(rl_config.COMFORT_MIN_C / COMFORT_MAX_C) — exactly 0 inside the band, so the
only gradient inside is "use less energy". Both terms are dimensionless and
reference-scaled, so 1.0 means one full unit of badness on either axis and the
weights (0.6 comfort / 0.4 energy, summing to 1 — the conference-draft spec)
mean what they say. Energy is
ALWAYS priced, never gated on comfort. Direct (non-Δ) so the episodic return —
and hence EvalCallback's best_model selection — is monotone in policy quality.

Usage:
    python use_case/skoven_RL_control.py           # train
    python use_case/skoven_RL_control.py --eval    # evaluate best model
"""
import argparse
import datetime
import os
import sys
import numpy as np
from dateutil.tz import gettz

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback, CallbackList, CheckpointCallback, EvalCallback,
)
from stable_baselines3.common.monitor import Monitor

from t4b_gym.t4b_gym_env import (
    T4BGymEnv, GymSimulator, NormalizedObservationWrapper, NormalizedActionWrapper,
)
from aarhus_model.skoven_model import (
    load_model_and_params, ZONES, AHU_DEFAULTS,
    zone_ventilation_flow, damper_position_for_flow, RADIATOR_BASE_POSITION,
)
from aarhus_model.heating_curve import compute_supply_setpoint
from aarhus_model.air_loop import load_air_scenario, list_scenarios
from dateutil.tz import gettz as _gettz
from use_case.model_eval import test_model_chunked
from use_case.rl_config import (
    TZ, POLICY_CONFIG_PATH, LOG_DIR, STEP_SIZE, EPISODE_STEPS,
    comfort_band_for_datetime, comfort_spec,
    load_rl_windows, dst_excluding_periods, load_building_config, window_step_count,
    VARIANTS, DEFAULT_VARIANT, run_dirs, run_metadata, write_json,
)

os.makedirs(LOG_DIR, exist_ok=True)

TRAIN_START, TRAIN_END, EVAL_START, EVAL_END = load_rl_windows()
# Random training episodes must not straddle a DST transition (dateutil's
# tzinfo objects are per-zone singletons, so Twin4Build's own elapsed-time
# arithmetic silently disagrees with pandas' across one — see rl_config.py).
TRAIN_EXCLUDING_PERIODS = dst_excluding_periods(TRAIN_START, TRAIN_END, EPISODE_STEPS, STEP_SIZE)


class SupervisorySetpointGymSimulator(GymSimulator):
    """Supervisory-setpoint plant controller.

    The RL agent emits SETPOINTS, not actuator commands: 4 per-room indoor-temp
    setpoints (`{zone}_indoor_temp_setpoint`) + 1 global supply-air-temp setpoint
    (`supply_air_temp_setpoint_sensor`). This simulator turns those setpoints into
    the low-level signals each step, leaving the ECL310 supply-water PID + mixing
    valve untouched:

      1. HYDRONIC (shared radiators): the shared loop is driven by the MEAN of the
         4 indoor setpoints through the existing outdoor-reset heating curve —
         T_water = compute_supply_setpoint(T_oa, mean(Tset)). Written to
         `ecl310_TSupSet_schedule`, which the PID then tracks (realistic: one
         substation drives all radiators together).
      2. SUPPLY AIR: the RL supply-air setpoint drives the coil/HR, with the
         economizer kept as a SAFETY FLOOR (it can force the setpoint cooler when
         the building overshoots, but never overrides the RL when it doesn't).
      3. PER-ROOM AIR TRIM: each room's VAV damper opens above its 3-ACH baseline
         to push the room toward its own setpoint, but only when the supply air is
         on the helpful side (warm air to a cold room / cool air to a hot room).
      4. PER-ROOM RADIATOR TRIM (TRV): each room's radiator valve throttles below
         its fully-open baseline as the room rises above its own setpoint — a
         strong per-zone HYDRONIC lever (the air-side trim in (3) proved too weak).
         The cold room stays fully open while warm rooms throttle, so the agent can
         push the shared supply water hotter (via higher setpoints → curve) to
         serve the cold room without overheating the others.

    All three are applied via the schedule-output-override pattern (write the
    source schedule's output after it steps; consumers read it the same step). RL
    setpoints are read from `control_inputs` (current action); T_oa and zone temps
    are read from the previous step (1-step delay, standard for supervisory control).
    """

    ECL_SETPOINT_COMPONENT = "ecl310_TSupSet_schedule"
    AIR_SETPOINT_COMPONENT = "supply_air_temp_setpoint_sensor"

    # Economizer safety-floor params (reused from the AHU defaults).
    ECON_TARGET = float(AHU_DEFAULTS["supply_air_setpoint_C"])
    ECON_DEADBAND = float(AHU_DEFAULTS["economizer_deadband_C"])
    ECON_GAIN = float(AHU_DEFAULTS["economizer_gain"])
    ECON_MIN = float(AHU_DEFAULTS["cooling_min_supply_air_C"])
    ECON_ENABLED = bool(AHU_DEFAULTS["economizer_enabled"])

    # Per-room air-trim rule: once a room is more than DAMPER_DEADBAND off its
    # setpoint (and the supply air is on the helpful side), its damper opens
    # `K_DAMPER` per °C of *excess* error above its 3-ACH baseline, up to fully
    # open (=2x design flow). The deadband keeps the dampers at the 3-ACH baseline
    # for the small perpetual offset a room has from its setpoint (so the trim is a
    # targeted correction, not a constant boost — and the fixed-21 baseline stays a
    # ~3-ACH incumbent, not a ventilation-heavy one).
    K_DAMPER = 0.4
    DAMPER_DEADBAND = 0.5

    # Per-room radiator-valve (TRV) trim: proportional control on the room's OWN
    # setpoint error. pos = clip(BASE + K_RAD·(Tset - Troom), RAD_MIN, RAD_MAX).
    # The valve is OVERSIZED (aarhus_model.skoven_model.RADIATOR_OVERSIZE_FACTOR)
    # so BASE (<1.0) reproduces exactly the sized design flow while RAD_MAX=1.0
    # reaches RADIATOR_OVERSIZE_FACTOR x that flow — a room below its setpoint
    # can now be BOOSTED above the design flow, not just held at it (previously
    # capped at BASE=1.0, so err>=0 always saturated to the SAME flow for every
    # "wants heat" room, with no way to differentiate how much). A room above
    # its setpoint still throttles down toward RAD_MIN (never fully isolates,
    # avoiding a dead leg / keeping fast recovery). K_RAD/°C sets how sharply it
    # opens/closes. K_RAD, RAD_MIN and RADIATOR_OVERSIZE_FACTOR are tuned
    # together via scripts/tune_radiator_valve.py.
    K_RAD = 2.5   # tuned via scripts/tune_radiator_valve.py: swept 0.3-4.0 at a
    # constant 21C reference setpoint (radiator_trim on, damper_trim off,
    # isolating the lever) — total energy keeps improving with K_RAD but with
    # clearly diminishing returns past ~2.5 (1.5->2.0 saved 11 kWh, 2.5->3.0
    # only 5 kWh, 3.0->4.0 only 5 kWh over double the step); 2.5 captures most
    # of the achievable gain without an unrealistically sharp gain for a real
    # TRV (this sim has no valve slew-rate/hysteresis model to penalise one).
    RAD_MIN = 0.1
    RAD_MAX = 1.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Per-room trims are the RL controller's innovation; the rule-based
        # baseline disables BOTH (dampers stay at their 3-ACH position, radiator
        # valves stay fully open) so it is a conventional incumbent —
        # outdoor-reset hydronic + constant ventilation.
        #
        # The two trims are gated INDEPENDENTLY so the per-zone lever is a
        # controlled variable across scenarios (see rl_config.VARIANTS):
        #   air      — dampers only; radiators fully open (no hydronic zoning)
        #   hydronic — dampers + per-room radiator valves (TRV-style zoning)
        # Both scenarios expose the SAME 5-D action space (4 room setpoints +
        # supply-air setpoint); they differ only in which physical levers those
        # setpoints reach, which is what isolates the value of hydronic zoning.
        self.damper_trim_enabled = True
        self.radiator_trim_enabled = True
        cfg = load_building_config()
        hc = cfg.get("heating_curve", {})
        self._hc_s = float(hc.get("s", 1.2))
        self._hc_b = float(hc.get("b", 23.6))
        self._hc_delta = float(hc.get("delta", 0.0))
        self._hc_tmin = float(hc.get("T_min", 20.0))
        self._hc_tmax = float(hc.get("T_max", 80.0))
        self._damper_pos_components = {}
        self._radiator_pos_components = {}   # {zone}_radiator_position -> zone
        for z in ZONES:
            self._damper_pos_components[f"{z}_damper_position"] = z
            self._radiator_pos_components[f"{z}_radiator_position"] = z
        self._tz = _gettz("Europe/Copenhagen")
        self.set_air_scenario(load_air_scenario(None))

    def set_air_scenario(self, air):
        """Apply an aarhus_model.air_loop.AirLoopScenario. MUST match the scenario
        the model was built with (load_model_and_params(air_scenario=...)) —
        build_env passes the same name to both.

        Baseline damper positions: the u that reproduces the scenario's design
        ACH (occupied) and setback ACH (unoccupied) on each room's oversized
        damper (nominal = vav_oversize_factor x the scenario design flow).
        Coil cap: design-load fraction (None = idealized unlimited coil)."""
        self.air = air
        oversize = float(AHU_DEFAULTS["vav_oversize_factor"])
        a = float(AHU_DEFAULTS["damper_a"])
        self._base_pos, self._setback_pos = {}, {}
        total_design = 0.0
        for z in ZONES:
            design = zone_ventilation_flow(z, air.ventilation_ach)
            total_design += design
            nominal = oversize * design
            self._base_pos[z] = damper_position_for_flow(design, nominal, a)
            setback = zone_ventilation_flow(z, air.setback_ach)
            self._setback_pos[z] = damper_position_for_flow(setback, nominal, a) if setback > 0 else 0.0
        eps = float(AHU_DEFAULTS["hr_eps_100_h"])   # conservative (full-flow) effectiveness
        self.coil_cap_W = air.coil_capacity_W(total_design, eps)
        self.coil_saturated_steps = 0

    def _occupied(self) -> bool:
        # self.dateTime: scalar datetime of the step being simulated (GymSimulator
        # sets it before stepping the components; the date_time arg passed to
        # _do_component_timestep is a per-period array).
        dt = getattr(self, "dateTime", None)
        if dt is None:
            return True
        if getattr(dt, "tzinfo", None) is not None:
            dt = dt.astimezone(self._tz)
        return self.air.is_occupied(dt)

    # --- helpers -----------------------------------------------------------
    def _rl_value(self, component_id, signal, default):
        """Current RL action value for a signal (control_inputs holds scalars once
        an action has been applied; a dict/None means not yet set → default)."""
        v = self.control_inputs.get(component_id, {}).get(signal, default)
        if isinstance(v, dict) or v is None:
            return float(default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return float(default)

    def _outdoor_temp(self) -> float:
        v = self.model.components["outdoor_environment"].output["outdoorTemperature"].get()
        return float(v) if v is not None and np.isfinite(float(v)) else 0.0

    def _prev_zone_temp(self, zone) -> float:
        comp = self.model.components.get(f"{zone}_indoor_temp_sensor")
        v = comp.output["measuredValue"].get() if comp is not None else None
        return float(v) if v is not None and np.isfinite(float(v)) else 21.0

    def _indoor_setpoint(self, zone) -> float:
        return self._rl_value(f"{zone}_indoor_temp_setpoint", "scheduleValue", 21.0)

    def _economizer_setpoint(self) -> float:
        """Free-cooling supply-air setpoint (= ECON_TARGET unless the building
        overshoots and outdoor is cooler, in which case a lower, floored value)."""
        temps = [self._prev_zone_temp(z) for z in ZONES]
        T_room = sum(temps) / len(temps)
        T_oa = self._outdoor_temp()
        overshoot = T_room - self.ECON_TARGET
        if np.isfinite(T_oa) and overshoot > self.ECON_DEADBAND and T_oa < T_room:
            setpoint = self.ECON_TARGET - self.ECON_GAIN * (overshoot - self.ECON_DEADBAND)
            return float(min(max(setpoint, self.ECON_MIN), self.ECON_TARGET))
        return self.ECON_TARGET

    def _supply_air_setpoint(self) -> float:
        """RL supply-air setpoint, with the economizer as a cooling-only floor."""
        rl_val = self._rl_value(self.AIR_SETPOINT_COMPONENT, "scheduleValue", self.ECON_TARGET)
        if not self.ECON_ENABLED:
            return rl_val
        econ = self._economizer_setpoint()
        # Only clamp when the economizer is actively demanding cooling (overshoot);
        # otherwise the RL fully owns the setpoint (including calling for heat).
        return min(rl_val, econ) if econ < self.ECON_TARGET else rl_val

    def _actual_supply_air_temp(self) -> float:
        """Coil outlet temperature from the previous step (what the dampers will
        actually deliver, after any capacity cap); the setpoint if unavailable."""
        comp = self.model.components.get(self.COIL_COMPONENT)
        v = comp.output["outletAirTemperature"].get() if comp is not None else None
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = float("nan")
        return v if np.isfinite(v) else self._supply_air_setpoint()

    def _supply_water_setpoint(self) -> float:
        T_ref = sum(self._indoor_setpoint(z) for z in ZONES) / len(ZONES)
        return compute_supply_setpoint(
            T_oa=self._outdoor_temp(), T_room_ref=T_ref,
            s=self._hc_s, b=self._hc_b, delta=self._hc_delta,
            T_min=self._hc_tmin, T_max=self._hc_tmax,
        )

    def _damper_position(self, zone) -> float:
        # Outside occupied hours the AHU is in setback: dampers sit at the setback
        # flow and the RL trim is disabled (an AHU switched to night setback does
        # not boost ventilation to air-heat a room).
        if not self._occupied():
            return self._setback_pos[zone]
        if not self.damper_trim_enabled:
            return self._base_pos[zone]
        T_set = self._indoor_setpoint(zone)
        T_room = self._prev_zone_temp(zone)
        # Whether more air helps depends on the air actually delivered, not the
        # setpoint: a saturated (capped) coil delivers air far below setpoint, and
        # opening the dampers on the setpoint's say-so pumps in cold air (the
        # 2026-11-23 S8 collapse: dampers at 1.0 with ~9 °C supply air).
        T_air = self._actual_supply_air_temp()
        base = self._base_pos[zone]
        err = T_set - T_room                       # >0: room wants to be warmer
        excess = max(0.0, abs(err) - self.DAMPER_DEADBAND)
        helpful = (err > 0 and T_air > T_room) or (err < 0 and T_air < T_room)
        if excess > 0.0 and helpful:               # meaningful deviation + air helps
            pos = base + self.K_DAMPER * excess
        else:                                       # in deadband or air can't help
            pos = base
        return float(min(max(pos, base), 1.0))

    def _radiator_position(self, zone) -> float:
        """Per-room radiator-valve position (TRV). Proportional control on the
        room's own setpoint error: at the sized design flow (RADIATOR_BASE_POSITION)
        when at setpoint, opening toward RAD_MAX (RADIATOR_OVERSIZE_FACTOR x
        design flow) as the room wants more heat, closing toward RAD_MIN as it
        overshoots. Disabled (baseline, and the `air` scenario) keeps the valve
        at RADIATOR_BASE_POSITION = exactly the sized fixed flow (the oversize
        headroom above it is never used), so the hydronic side has no per-zone
        authority and the shared supply-water setpoint is the only hydronic
        lever."""
        if not self.radiator_trim_enabled:
            return RADIATOR_BASE_POSITION
        err = self._indoor_setpoint(zone) - self._prev_zone_temp(zone)  # >0: wants heat
        pos = RADIATOR_BASE_POSITION + self.K_RAD * err
        return float(min(max(pos, self.RAD_MIN), self.RAD_MAX))

    @staticmethod
    def _write_output(component, signal, value, step_index):
        out = component.output[signal]
        fv = float(value)
        out._tensor[:] = fv
        if getattr(out, "_log_history", False):
            out._history[step_index] = fv

    COIL_COMPONENT = "supply_heating_coil"

    def _cap_coil(self, component, step_index):
        """Coil capacity limit (air-loop scenarios with coil_capacity_frac set).
        CoilTorchSystem is idealized (outlet = setpoint at any power), so the cap
        is applied as a post-step override, exactly like the setpoint writes:
        if heatingPower > cap, clamp it and lower the outlet temperature to
        T_in + cap/(m·cp). Consumers (zones, supply-air sensor) step after the
        coil and read the corrected outlet in the same step — no delay."""
        P = float(component.output["heatingPower"].get())
        if P <= self.coil_cap_W:
            return
        m = float(component.input["airFlowRate"].get())
        T_in = float(component.input["inletAirTemperature"].get())
        if m <= 1e-5 or not np.isfinite(T_in):
            return
        from aarhus_model.air_loop import CP_AIR
        T_out = T_in + self.coil_cap_W / (m * CP_AIR)
        self._write_output(component, "heatingPower", self.coil_cap_W, step_index)
        self._write_output(component, "outletAirTemperature", T_out, step_index)
        self.coil_saturated_steps += 1

    # Zero-flow NaN guard. With the AHU off (setback flow 0 in the opening-hours
    # scenarios) the return junction mixes 0/0 -> NaN, which flows on through the
    # heat recovery and fan into the coil inlet (68 % of steps in S10) and now
    # and then leaks into coil power (inf "cooling", a ~1 % energy flip between
    # otherwise identical runs). At zero flow these temperatures carry no heat,
    # so any finite value is physically equivalent; use the nearest meaningful one.
    AIR_TEMP_GUARDS = {
        "ahu_return_junction": ("airTemperatureOut", "_mean_room_temp"),
        "heat_recovery": ("primaryTemperatureOut", "_outdoor_temp"),
        "supply_fan": ("outletAirTemperature", "_outdoor_temp"),
    }
    nan_guard_hits = 0

    def _mean_room_temp(self) -> float:
        return sum(self._prev_zone_temp(z) for z in ZONES) / len(ZONES)

    def _guard_finite(self, component, port, fallback, step_index):
        out = component.output.get(port) if hasattr(component.output, "get") else component.output[port]
        if out is None:
            return
        try:
            v = float(out.get())
        except (TypeError, ValueError):
            v = float("nan")
        if not np.isfinite(v):
            self._write_output(component, port, float(fallback), step_index)
            self.nan_guard_hits += 1

    def _do_component_timestep(self, component, second_time, date_time, step_size, step_index):
        super()._do_component_timestep(component, second_time, date_time, step_size, step_index)
        cid = component.id
        guard = self.AIR_TEMP_GUARDS.get(cid)
        if guard is not None:
            port, fb = guard
            self._guard_finite(component, port, getattr(self, fb)(), step_index)
        if cid == self.COIL_COMPONENT:
            # Coil outputs: power 0 and outlet = inlet if anything is non-finite.
            for p in ("heatingPower", "coolingPower"):
                self._guard_finite(component, p, 0.0, step_index)
            self._guard_finite(component, "outletAirTemperature", self._outdoor_temp(), step_index)
        if cid == self.COIL_COMPONENT and self.coil_cap_W is not None:
            self._cap_coil(component, step_index)
        elif cid == self.ECL_SETPOINT_COMPONENT and "scheduleValue" in component.output:
            self._write_output(component, "scheduleValue", self._supply_water_setpoint(), step_index)
        elif cid == self.AIR_SETPOINT_COMPONENT and "scheduleValue" in component.output:
            self._write_output(component, "scheduleValue", self._supply_air_setpoint(), step_index)
        elif cid in self._damper_pos_components and "scheduleValue" in component.output:
            zone = self._damper_pos_components[cid]
            self._write_output(component, "scheduleValue", self._damper_position(zone), step_index)
        elif cid in self._radiator_pos_components and "scheduleValue" in component.output:
            zone = self._radiator_pos_components[cid]
            self._write_output(component, "scheduleValue", self._radiator_position(zone), step_index)


class SkovenGymEnv(T4BGymEnv):
    """Custom reward for the Skoven hydronic building model."""

    simulator_class = SupervisorySetpointGymSimulator

    # Reward weights — TWO NORMALIZED TERMS (flat [18,24] band, 2026-08-02).
    #
    #     reward = -(W_COMFORT * comfort_norm + W_ENERGY * energy_norm)
    #
    # Both terms are DIMENSIONLESS and referenced so that 1.0 means "one full
    # reference unit of badness", which puts them on a comparable scale and makes
    # the weights mean what they say. The weights sum to 1, so the per-step reward
    # is O(0.1) in normal operation and O(1) in a bad one — no REWARD_SCALE needed.
    #
    #  - comfort_norm = mean over zones of viol_z / COMFORT_VIOL_REF_C, where
    #    viol_z = max(0, band_min - T_z) + max(0, T_z - band_max) is the two-sided
    #    excursion from the occupancy-dependent band (rl_config.comfort_band_*).
    #    Exactly 0 anywhere inside the band, 1.0 when EVERY zone sits a full
    #    COMFORT_VIOL_REF_C (2 °C) outside it. Linear, not exponential: the old
    #    `viol + exp(viol)-1` reached 22 for a single zone 3 °C out of band and 55
    #    at the training extremes, which made comfort a rare explosion rather than
    #    a term with a scale (see the monitor.csv percentiles in logs/).
    #  - energy_norm = (heat_kW + ahu_kW) / ENERGY_REF_KW. Both loops priced at
    #    their true kW: a previous 0.5x AHU discount let the policy launder
    #    radiator heat through the cheaper coil while real total energy rose.
    #    Energy is ALWAYS priced, never gated on comfort — gating it on
    #    "temp_violation <= 0" was a discontinuity at the band edge that made
    #    parking a room a hair outside the band strictly optimal.
    #
    # Neither term is clipped: clipping would flatten the gradient exactly where
    # the policy most needs one (a badly cold building, a runaway coil).
    W_COMFORT = 0.6   # conference-draft spec (was 0.8/0.2 in the Aug-2 code)
    W_ENERGY = 0.4
    # Reference scales that define "1.0" for each normalized term.
    #  - 2 °C out of band per zone is a serious, unambiguous comfort failure.
    #  - 10 kW total is ~3x the fixed-21 baseline (3.34 kW = 1.23 heat + 2.11 AHU)
    #    and ~7x the best observed RL policy (~1.5 kW), while the exploratory
    #    extremes reach 50+ kW (all measured, use_case/logs/*/monitor.csv). So
    #    normal operation lands at energy_norm ~0.15-0.35 and only a genuinely
    #    wasteful policy exceeds 1.0.
    COMFORT_VIOL_REF_C = 2.0
    ENERGY_REF_KW = 10.0

    @staticmethod
    def _val(component, port, default=0.0):
        """Read a component output port as a python float (handles tps.Scalar)."""
        try:
            out = component.output[port]
        except (KeyError, TypeError):
            return default
        getter = getattr(out, "get", None)
        v = getter() if callable(getter) else out
        try:
            return float(v)
        except (TypeError, ValueError):
            try:
                return float(v.detach().cpu().reshape(-1)[-1])
            except Exception:
                return default

    def get_reward(self, observations, action):
        model = self.simulator.model

        # --- Thermal comfort violations (per room vs the occupancy band) ---
        # Two-sided: penalise below band_min AND above band_max. A room can only
        # violate one bound at a time, so `viol` is whichever excursion is
        # non-zero, in °C. Band: [18,24] occupied, [16,26] nights/weekends
        # (rl_config.comfort_band_for_datetime).
        band_min, band_max = comfort_band_for_datetime(self.simulator.dateTime)
        viols = []
        for zone_id in ZONES:
            T_zone = self._val(model.components[f"{zone_id}_indoor_temp_sensor"], "measuredValue")
            viols.append(max(0.0, band_min - T_zone) + max(0.0, T_zone - band_max))
        # Σ °C out of band — the physical quantity the eval KPIs integrate into
        # degree-hours. Reported raw; the reward uses the normalized mean below.
        temp_violation_total = float(np.sum(viols))

        # --- District heating power [kW] ---
        # In calibration mode a measured varme sensor exists; in simulation mode
        # heat is the sum of per-radiator Power (no in-graph sum component).
        if "varme_meter_power_sensor" in model.components:
            heat_kW = self._val(model.components["varme_meter_power_sensor"], "measuredValue")
        else:
            heat_kW = sum(
                self._val(model.components[f"{z}_radiator"], "Power") for z in ZONES
            ) / 1000.0

        # --- AHU power [W] = supply fan + coil heating ---
        # The coil port is "heatingPower"; CoilTorchSystem has no "Power" port.
        # Reading one via _val() returned its 0.0 default, so the coil (~6 kW,
        # several times the radiators) was free in this reward — the agent paid
        # fan energy to launder radiator heat through an unpriced term. Read the
        # port directly so a rename fails loudly instead of silently zeroing the
        # dominant energy consumer. Coil coolingPower is deliberately excluded:
        # supply_heating_coil models no chiller (see model_eval.plot_results).
        ahu_W = 0.0
        if "vent_power_sensor" in model.components:
            ahu_W += self._val(model.components["vent_power_sensor"], "measuredValue")
        if "supply_heating_coil" in model.components:
            ahu_W += float(
                model.components["supply_heating_coil"].output["heatingPower"].get()
            )

        # AHU is priced at its true kW, NOT discounted. A previous 0.5x discount
        # let the agent game the reward by shifting load off the radiators (full
        # cost) onto the AHU coil/fan (half cost) — real total energy rose (AHU
        # ~2x baseline) while the reward fell. Both loops now cost their actual
        # kW so the policy minimises real energy.
        energy_kW = heat_kW + ahu_W / 1000.0

        # --- The two normalized terms (direct per-step cost, NOT a Δ) ---
        # Direct (non-Δ) so the episodic return — and hence EvalCallback's
        # best_model selection — is monotone in policy quality.
        comfort_norm = float(np.mean(viols)) / self.COMFORT_VIOL_REF_C
        energy_norm = energy_kW / self.ENERGY_REF_KW

        # Energy is ALWAYS priced — never gated on comfort. It used to be
        # credited only when `temp_violation_total <= 0`, which was a
        # DISCONTINUITY at the band edge: the comfort term goes continuously to 0
        # as viol -> 0, so an infinitesimal violation cost ~nothing yet switched
        # the ENTIRE energy penalty off. Parking one room a hair below the band
        # floor was therefore strictly optimal — measured: room at 19.000 ->
        # reward -1.430, at 18.999 -> -0.402, a +1.03 jump for 0.001 C. This is
        # STRUCTURAL, not a weight-tuning problem: at violation eps the comfort
        # cost -> 0 while the energy saved is the full penalty, so the exploit
        # exists for ANY finite W_COMFORT.
        #
        # Without the gate the optimum is "sit anywhere in [18,24] at minimum
        # energy" — i.e. near the band floor, NOT pinned to a single setpoint.
        # There is deliberately NO gradient inside the band: the band IS the
        # comfort specification, and the only thing to optimise inside it is
        # energy. (The previous reward added a third soft-core quadratic term to
        # keep rooms off the edge; that is what the wider [18,24] band replaces —
        # a room coasting to 18.0 is now genuinely acceptable rather than a
        # near-violation, so the extra term has nothing left to protect.)
        reward = -(self.W_COMFORT * comfort_norm + self.W_ENERGY * energy_norm)
        comfort_ok = temp_violation_total <= 0.0   # diagnostic only, not a gate

        if np.isnan(reward):
            raise ValueError("Reward is NaN — check model outputs")

        # Stashed for the Monitor's info_keywords / TensorboardCallback (see
        # SkovenGymEnv.step below). The kW / °C entries are reported in PHYSICAL
        # units so training curves stay readable; comfort_norm / energy_norm are
        # the actual (dimensionless) reward terms, so a run can be diagnosed as
        # comfort- or energy-dominated straight off the curves.
        self._reward_terms = {
            "heat_kW": float(heat_kW),
            "ahu_kW": float(ahu_W / 1000.0),
            "temp_violation": float(temp_violation_total),   # Σ °C out of band
            "temp_dev": float(np.sqrt(np.mean(np.square(viols)))),  # RMS °C out of band
            "comfort_ok": float(comfort_ok),
            "comfort_norm": float(comfort_norm),
            "energy_norm": float(energy_norm),
        }
        return reward

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info.update(getattr(self, "_reward_terms", {}))
        return obs, reward, terminated, truncated, info


REWARD_INFO_KEYS = ("heat_kW", "ahu_kW", "temp_violation", "temp_dev", "comfort_ok",
                    "comfort_norm", "energy_norm")


def apply_variant(env, variant: str):
    """Set the per-zone lever flags on the env's simulator from rl_config.VARIANTS.

    Baselines pass variant=None and set the flags themselves (both off). Raises on
    an unknown variant rather than silently leaving the default scenario in place —
    a run that silently trains the wrong variant is indistinguishable from one that
    trained the right one until the results disagree.
    """
    spec = VARIANTS[variant]          # KeyError on typo, by design
    sim = env.unwrapped.simulator
    sim.damper_trim_enabled = bool(spec["damper_trim"])
    sim.radiator_trim_enabled = bool(spec["radiator_trim"])
    return env


FORECAST_HORIZON_STEPS = 50   # at the 600 s training step = 8.3 h of forecast


def build_env(start, end, eval_mode=False, monitor_filename="monitor.csv",
              excluding_periods=None, episode_length=EPISODE_STEPS,
              variant=DEFAULT_VARIANT, log_dir=None, air_scenario=None,
              step_size=STEP_SIZE):
    """Gym env on the calibrated sim-mode twin.

    air_scenario: aarhus_model.air_loop scenario name (None = reference). The
        SAME scenario is used to build the model (AHU sizing) and to configure
        the supervisory simulator (ventilation schedule, coil cap).
    step_size: simulation/control step [s]. Forecast points stay STEP_SIZE
        apart whatever the step (forecast_stride = STEP_SIZE/step_size), so a
        policy trained at 600 s sees the same 8.3 h forecast window at 60 s.
    """
    air = load_air_scenario(air_scenario)
    if STEP_SIZE % step_size != 0:
        raise ValueError(f"step_size {step_size} must divide the training step {STEP_SIZE}")
    # Eval windows (e.g. dec_4d) can be shorter than a training episode; the eval
    # loops set episode_length per DST-safe segment after reset anyway.
    episode_length = min(episode_length, int((end - start).total_seconds() // step_size))
    model = load_model_and_params(air_scenario=air.name)
    env = SkovenGymEnv(
        model=model,
        io_config_file=POLICY_CONFIG_PATH,
        start_time=start,
        end_time=end,
        episode_length=episode_length,
        random_start=not eval_mode,
        excluding_periods=excluding_periods,
        forecast_horizon=FORECAST_HORIZON_STEPS,
        forecast_stride=STEP_SIZE // step_size,
        step_size=step_size,
        warmup_period=0,
    )
    env.unwrapped.simulator.set_air_scenario(air)
    if variant is not None:
        apply_variant(env, variant)
    env = NormalizedObservationWrapper(env)
    env = NormalizedActionWrapper(env)
    monitor_dir = log_dir or LOG_DIR
    os.makedirs(monitor_dir, exist_ok=True)
    env = Monitor(
        env=env,
        filename=os.path.join(monitor_dir, monitor_filename),
        info_keywords=REWARD_INFO_KEYS,
    )
    return env


class RewardTermsCallback(BaseCallback):
    """Logs the energy/comfort reward-term breakdown to TensorBoard every
    rollout, so training curves show heat_kW / ahu_kW / temp_violation
    separately instead of only the scaled scalar reward."""

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for key in REWARD_INFO_KEYS:
            values = [info[key] for info in infos if key in info]
            if values:
                self.logger.record_mean(f"rollout/{key}", float(np.mean(values)))
        return True


def linear_schedule(initial_value: float, final_value: float = 0.0):
    """Linear anneal from initial_value (progress_remaining=1) to final_value
    (progress_remaining=0). Lets PPO take large early steps and settle late, so
    the policy std actually contracts instead of staying pinned at its init."""
    def schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return schedule


# PPO hyperparameters — the conference-draft spec (§2.4 "Protocol"). Kept in
# one dict so run_config.json records exactly what was trained.
PPO_KWARGS = dict(
    gamma=0.997,          # ~2.3-day value horizon at the 600 s step
    n_steps=720,          # one full 5-day episode per rollout → cleaner GAE
    batch_size=120,       # divides 720 evenly (6 minibatches)
    n_epochs=10,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    max_grad_norm=0.5,
)
LEARNING_RATE_INIT = 3e-4  # linearly annealed to 0


def train(reload: bool = False, total_timesteps: int = 500_000,
          checkpoint_freq: int = 25_000, eval_freq: int = 25_000,
          variant: str = DEFAULT_VARIANT, w_comfort: float = None,
          tag: str = None, air_scenario: str = None, seed: int = 0):
    air = load_air_scenario(air_scenario)
    # w_comfort overrides the class-level reward weight; the two weights sum to 1
    # so a sweep over it does not also change the overall reward scale. A
    # non-default weight should come with a --tag so it gets its own run dir.
    if w_comfort is not None:
        SkovenGymEnv.W_COMFORT = w_comfort
        SkovenGymEnv.W_ENERGY = 1.0 - w_comfort
        if tag is None:
            tag = f"w{w_comfort:g}"
    dirs = run_dirs(variant, air.name, seed=seed, tag=tag)
    log_dir = dirs["log"]
    os.makedirs(dirs["checkpoints"], exist_ok=True)
    spec = VARIANTS[variant]
    print(f"=== variant '{variant}': {spec['description']} ===")
    print(f"    air scenario: {air.to_dict()}")
    print(f"    W_COMFORT={SkovenGymEnv.W_COMFORT}  W_ENERGY={SkovenGymEnv.W_ENERGY}  seed={seed}")
    print(f"    log_dir={log_dir}")

    meta = run_metadata(
        kind="train", variant=variant, variant_spec=spec, air_scenario=air.to_dict(),
        seed=seed, tag=tag, total_timesteps=total_timesteps, reload=reload,
        checkpoint_freq=checkpoint_freq, eval_freq=eval_freq,
        reward=dict(W_COMFORT=SkovenGymEnv.W_COMFORT, W_ENERGY=SkovenGymEnv.W_ENERGY,
                    COMFORT_VIOL_REF_C=SkovenGymEnv.COMFORT_VIOL_REF_C,
                    ENERGY_REF_KW=SkovenGymEnv.ENERGY_REF_KW,
                    comfort=comfort_spec()),
        ppo=dict(PPO_KWARGS, learning_rate=f"linear({LEARNING_RATE_INIT}->0)"),
        step_size=STEP_SIZE, episode_steps=EPISODE_STEPS,
        forecast_horizon_steps=FORECAST_HORIZON_STEPS,
        windows=dict(train=[str(TRAIN_START), str(TRAIN_END)], eval=[str(EVAL_START), str(EVAL_END)]),
    )
    write_json(os.path.join(log_dir, "run_config.json"), meta)
    write_json(os.path.join(dirs["results"], "run_config.json"), meta)

    env = build_env(TRAIN_START, TRAIN_END, monitor_filename="monitor.csv",
                    excluding_periods=TRAIN_EXCLUDING_PERIODS,
                    variant=variant, log_dir=log_dir, air_scenario=air.name)
    # Held-out eval env spanning the FULL eval season (one long DST-free episode),
    # so best_model.zip is selected on the same span the final compare scores
    # (a 5-day eval slice once selected a policy overfit to mild early December).
    eval_steps = window_step_count(EVAL_START, EVAL_END, STEP_SIZE)
    eval_env = build_env(EVAL_START, EVAL_END, eval_mode=True,
                         monitor_filename="eval_monitor.csv",
                         episode_length=eval_steps,
                         variant=variant, log_dir=log_dir, air_scenario=air.name)

    ppo_model = PPO(
        "MlpPolicy", env, verbose=1,
        learning_rate=linear_schedule(LEARNING_RATE_INIT),
        tensorboard_log=log_dir, device="cpu", seed=seed,
        **PPO_KWARGS,
    )

    callback = CallbackList([
        # The eval env is deterministic + fixed-start, so one episode is enough.
        EvalCallback(eval_env, best_model_save_path=log_dir, log_path=log_dir,
                     eval_freq=eval_freq, n_eval_episodes=1, deterministic=True),
        CheckpointCallback(save_freq=checkpoint_freq, save_path=dirs["checkpoints"],
                           name_prefix="skoven_ppo"),
        RewardTermsCallback(),
    ])

    if reload:
        model_path = os.path.join(log_dir, "best_model.zip")
        ppo_model = PPO.load(model_path, env=env, device="cpu")
        ppo_model.learn(total_timesteps=total_timesteps, callback=callback, reset_num_timesteps=False)
    else:
        ppo_model.learn(total_timesteps=total_timesteps, callback=callback)

    ppo_model.save(os.path.join(log_dir, "ppo_skoven"))
    print(f"Model saved to {log_dir}/ppo_skoven.zip")
    return dirs


def evaluate(variant: str = DEFAULT_VARIANT, air_scenario: str = None, seed: int = 0,
             tag: str = None, step_size: int = STEP_SIZE):
    air = load_air_scenario(air_scenario)
    dirs = run_dirs(variant, air.name, seed=seed, tag=tag)
    env = build_env(EVAL_START, EVAL_END, eval_mode=True, variant=variant,
                    log_dir=dirs["log"], air_scenario=air.name, step_size=step_size)
    model_path = os.path.join(dirs["log"], "best_model.zip")
    ppo_model = PPO.load(model_path, env=env, device="cpu")
    print(f"Evaluating model ({ppo_model.num_timesteps} training steps)")
    _, kpis = test_model_chunked(env, ppo_model, plots_dir=dirs["plots"])
    print("Eval KPIs:", kpis)
    return kpis


def smoke(n_steps: int = 10, variant: str = DEFAULT_VARIANT, air_scenario: str = None,
          step_size: int = STEP_SIZE):
    """Minimal validation: reset, take n random steps, and a tiny learn() call."""
    smoke_start = datetime.datetime(2025, 2, 3, tzinfo=gettz(TZ))   # a Monday
    smoke_end = datetime.datetime(2025, 5, 1, tzinfo=gettz(TZ))
    env = build_env(smoke_start, smoke_end, eval_mode=True, variant=variant,
                    air_scenario=air_scenario, step_size=step_size)
    sim = env.unwrapped.simulator
    print(f"variant '{variant}': damper_trim={sim.damper_trim_enabled} "
          f"radiator_trim={sim.radiator_trim_enabled}; air={sim.air.name} "
          f"coil_cap_W={sim.coil_cap_W}")
    obs, _ = env.reset()
    print(f"reset OK — observation shape {np.asarray(obs).shape}, "
          f"action space {env.action_space.shape}")
    for i in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"  step {i:2d}: reward={float(reward):+.5f} heat={info.get('heat_kW', 0):.2f}kW "
              f"ahu={info.get('ahu_kW', 0):.2f}kW")
        if terminated or truncated:
            obs, _ = env.reset()
    ppo_model = PPO("MlpPolicy", env, n_steps=16, batch_size=8, device="cpu", verbose=0)
    ppo_model.learn(total_timesteps=32)
    print("learn(32) OK — gym + PPO wiring validated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true", help="Evaluate the saved best model")
    parser.add_argument("--reload", action="store_true", help="Resume training from saved model")
    parser.add_argument("--smoke", action="store_true", help="10-step gym/PPO smoke test")
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    # 25k: each eval episode spans the full ~90-day season.
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=DEFAULT_VARIANT,
                        help="Which per-zone lever the room setpoints reach (rl_config.VARIANTS)")
    parser.add_argument("--air-scenario", choices=list_scenarios(), default=None,
                        help="Air-loop assumption set (skoven.yaml air_loop); default = reference")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-step-size", type=int, default=STEP_SIZE,
                        help="Control/sim step [s] for --eval/--smoke (must divide 600)")
    parser.add_argument("--w-comfort", type=float, default=None,
                        help="Override W_COMFORT in [0,1] (W_ENERGY = 1 - this)")
    parser.add_argument("--tag", type=str, default=None, help="Run-dir suffix")
    args = parser.parse_args()

    if args.smoke:
        smoke(variant=args.variant, air_scenario=args.air_scenario, step_size=args.eval_step_size)
    elif args.eval:
        evaluate(variant=args.variant, air_scenario=args.air_scenario, seed=args.seed,
                 tag=args.tag, step_size=args.eval_step_size)
    else:
        train(variant=args.variant, reload=args.reload, w_comfort=args.w_comfort, tag=args.tag,
              total_timesteps=args.total_timesteps, checkpoint_freq=args.checkpoint_freq,
              eval_freq=args.eval_freq, air_scenario=args.air_scenario, seed=args.seed)
