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
weights (0.8 comfort / 0.2 energy, summing to 1) mean what they say. Energy is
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
from use_case.model_eval import test_model_chunked
from use_case.rl_config import (
    TZ, POLICY_CONFIG_PATH, LOG_DIR, STEP_SIZE, EPISODE_STEPS,
    comfort_band_for_datetime,
    load_rl_windows, dst_excluding_periods, load_building_config, window_step_count,
    VARIANTS, DEFAULT_VARIANT, variant_dirs,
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
        # Baseline damper position (the u that reproduces 3-ACH on the oversized
        # damper) per room, and the map from damper-schedule id -> zone.
        ach = float(AHU_DEFAULTS["ventilation_ach"])
        oversize = float(AHU_DEFAULTS["vav_oversize_factor"])
        a = float(AHU_DEFAULTS["damper_a"])
        self._base_pos = {}
        self._damper_pos_components = {}
        self._radiator_pos_components = {}   # {zone}_radiator_position -> zone
        for z in ZONES:
            design = zone_ventilation_flow(z, ach)
            self._base_pos[z] = damper_position_for_flow(design, oversize * design, a)
            self._damper_pos_components[f"{z}_damper_position"] = z
            self._radiator_pos_components[f"{z}_radiator_position"] = z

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

    def _supply_water_setpoint(self) -> float:
        T_ref = sum(self._indoor_setpoint(z) for z in ZONES) / len(ZONES)
        return compute_supply_setpoint(
            T_oa=self._outdoor_temp(), T_room_ref=T_ref,
            s=self._hc_s, b=self._hc_b, delta=self._hc_delta,
            T_min=self._hc_tmin, T_max=self._hc_tmax,
        )

    def _damper_position(self, zone) -> float:
        if not self.damper_trim_enabled:
            return self._base_pos[zone]
        T_set = self._indoor_setpoint(zone)
        T_room = self._prev_zone_temp(zone)
        T_air = self._supply_air_setpoint()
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

    def _do_component_timestep(self, component, second_time, date_time, step_size, step_index):
        super()._do_component_timestep(component, second_time, date_time, step_size, step_index)
        cid = component.id
        if cid == self.ECL_SETPOINT_COMPONENT and "scheduleValue" in component.output:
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
    #    excursion from the flat [18,24] °C band (rl_config.comfort_band_*).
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
    W_COMFORT = 0.8
    W_ENERGY = 0.2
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

        # --- Thermal comfort violations (per room vs the flat [18,24] band) ---
        # Two-sided: penalise below band_min AND above band_max. A room can only
        # violate one bound at a time, so `viol` is whichever excursion is
        # non-zero, in °C. The band is flat (rl_config), so the datetime of the
        # step just simulated is no longer needed to evaluate it.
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


def build_env(start, end, eval_mode=False, monitor_filename="monitor.csv",
              excluding_periods=None, episode_length=EPISODE_STEPS,
              variant=DEFAULT_VARIANT, log_dir=None):
    model = load_model_and_params()
    env = SkovenGymEnv(
        model=model,
        io_config_file=POLICY_CONFIG_PATH,
        start_time=start,
        end_time=end,
        episode_length=episode_length,
        random_start=not eval_mode,
        excluding_periods=excluding_periods,
        forecast_horizon=50,
        step_size=STEP_SIZE,
        warmup_period=0,
    )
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


def train(reload: bool = False, total_timesteps: int = 500_000,
          checkpoint_freq: int = 25_000, eval_freq: int = 25_000,
          variant: str = DEFAULT_VARIANT, w_comfort: float = None,
          tag: str = None):
    dirs = variant_dirs(variant)
    # w_comfort overrides the class-level reward weight (default set in
    # SkovenGymEnv.W_COMFORT) and gets its OWN log dir suffix so parallel
    # sweeps over this weight don't clobber each other's monitor/tensorboard/
    # checkpoints/best_model.zip — variant_dirs() only keys on the plant
    # variant, not the reward weighting.
    #
    # An explicit --tag wins over the weight suffix: use it to give a run a
    # distinctly-named dir when the reward STRUCTURE differs (not just the
    # weight), so it can't collide with a historical `_w<N>` sweep dir that used
    # a different reward. e.g. --tag bandsoft_w5 -> logs/hydronic_bandsoft_w5/.
    # The two weights sum to 1, so setting comfort implies energy — otherwise a
    # sweep over --w-comfort would also silently change the overall reward scale.
    if w_comfort is not None:
        SkovenGymEnv.W_COMFORT = w_comfort
        SkovenGymEnv.W_ENERGY = 1.0 - w_comfort
    if tag:
        suffix = f"_{tag}"
    elif w_comfort is not None:
        suffix = f"_w{w_comfort:g}"
    else:
        suffix = ""
    log_dir = dirs["log"] + suffix
    checkpoints_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)
    spec = VARIANTS[variant]
    print(f"=== scenario '{variant}': {spec['description']} ===")
    print(f"    damper_trim={spec['damper_trim']}  radiator_trim={spec['radiator_trim']}")
    print(f"    W_COMFORT={SkovenGymEnv.W_COMFORT}  W_ENERGY={SkovenGymEnv.W_ENERGY}"
          f"  (refs: {SkovenGymEnv.COMFORT_VIOL_REF_C} °C, "
          f"{SkovenGymEnv.ENERGY_REF_KW} kW)")
    print(f"    log_dir={log_dir}")
    env = build_env(TRAIN_START, TRAIN_END, monitor_filename="monitor.csv",
                     excluding_periods=TRAIN_EXCLUDING_PERIODS,
                     variant=variant, log_dir=log_dir)
    # Held-out eval env on the disjoint EVAL window (not the training window),
    # so best_model.zip is selected on out-of-sample data. The eval EPISODE
    # spans the FULL winter window (not a single 5-day slice): the previous
    # 5-day eval episode started at EVAL_START (Dec 1-6, a mild spell), so
    # best_model was picked on weather unrepresentative of the season and
    # overfit to it. A full-window episode selects on the same span the final
    # `--compare` scores. The winter window is DST-free (one continuous
    # segment) so a single long episode is safe; eval_freq is raised to 25k
    # to keep the (now ~90-day) eval episodes from dominating wall-clock.
    eval_steps = window_step_count(EVAL_START, EVAL_END, STEP_SIZE)
    eval_env = build_env(EVAL_START, EVAL_END, eval_mode=True,
                          monitor_filename="eval_monitor.csv",
                          episode_length=eval_steps,
                          variant=variant, log_dir=log_dir)

    ppo_model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        gamma=0.99,
        # lr 3e-4 (PPO default) annealed to 0 — the previous 1e-5 was ~30x too
        # low, so the policy std stayed pinned near its init for the whole 500k
        # (under-converged, still wandering between the heat-starve and
        # over-heat extremes). Anneal lets it settle late.
        learning_rate=linear_schedule(3e-4),
        n_steps=720,          # one full 5-day episode per rollout → cleaner GAE
        batch_size=120,       # divides 720 evenly (6 minibatches)
        n_epochs=10,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,         # no entropy bonus — we WANT std to contract
        max_grad_norm=0.5,
        tensorboard_log=log_dir,
        device="cpu",
    )

    callback = CallbackList([
        EvalCallback(
            eval_env,
            best_model_save_path=log_dir,
            log_path=log_dir,
            eval_freq=eval_freq,
            # eval env is deterministic + fixed-start, so repeated episodes are
            # identical — one is enough. best_model is now selected on the
            # direct (non-Δ) episodic return, a real measure of policy quality.
            n_eval_episodes=1,
            deterministic=True,
        ),
        CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=checkpoints_dir,
            name_prefix="skoven_ppo",
        ),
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


def evaluate(variant: str = DEFAULT_VARIANT):
    dirs = variant_dirs(variant)
    env = build_env(EVAL_START, EVAL_END, eval_mode=True, variant=variant,
                    log_dir=dirs["log"])
    model_path = os.path.join(dirs["log"], "best_model.zip")
    ppo_model = PPO.load(model_path, env=env, device="cpu")
    print(f"Evaluating model ({ppo_model.num_timesteps} training steps)")
    _, kpis = test_model_chunked(env, ppo_model)
    print("Eval KPIs:", kpis)


def smoke(n_steps: int = 10, variant: str = DEFAULT_VARIANT):
    """Minimal validation: reset, take n random steps, and a tiny learn() call.
    Full training/eval is run in a separate session. Uses a window inside the
    exported boundary-CSV coverage (2025-01..2025-05) with a deterministic start."""
    smoke_start = datetime.datetime(2025, 2, 1, tzinfo=gettz(TZ))
    smoke_end = datetime.datetime(2025, 5, 1, tzinfo=gettz(TZ))
    env = build_env(smoke_start, smoke_end, eval_mode=True, variant=variant)
    sim = env.unwrapped.simulator
    print(f"variant '{variant}': damper_trim={sim.damper_trim_enabled} "
          f"radiator_trim={sim.radiator_trim_enabled}")
    obs, _ = env.reset()
    print(f"reset OK — observation shape {np.asarray(obs).shape}, "
          f"action space {env.action_space.shape}")
    for i in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        print(f"  step {i:2d}: reward={float(reward):+.5f} "
              f"terminated={terminated} truncated={truncated}")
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
    # 25k (not 5k): the eval episode now spans the full ~90-day winter, so
    # each eval is ~2.5 min — evaluating every 5k steps would dominate wall-clock.
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default=DEFAULT_VARIANT,
                        help="RL control scenario: which per-zone lever the room "
                             "setpoints reach (see rl_config.VARIANTS)")
    parser.add_argument("--w-comfort", type=float, default=None,
                        help="Override SkovenGymEnv.W_COMFORT in [0,1] (default "
                             "0.8); W_ENERGY is set to 1 - this so the two "
                             "normalized terms keep summing to 1. Writes to a "
                             "separate 'logs/<variant>_w<value>/' dir so sweeps "
                             "over this don't clobber each other.")
    parser.add_argument("--tag", type=str, default=None,
                        help="Log-dir suffix 'logs/<variant>_<tag>/'. Overrides the "
                             "--w-comfort suffix; use when the reward STRUCTURE differs "
                             "so the run can't collide with a historical _w<N> dir.")
    args = parser.parse_args()

    if args.smoke:
        smoke(variant=args.variant)
    elif args.eval:
        evaluate(variant=args.variant)
    else:
        train(
            variant=args.variant,
            reload=args.reload,
            w_comfort=args.w_comfort,
            tag=args.tag,
            total_timesteps=args.total_timesteps,
            checkpoint_freq=args.checkpoint_freq,
            eval_freq=args.eval_freq,
        )
