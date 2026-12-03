"""Air-loop (AHU) scenarios — the unmeasured ventilation assumptions.

Skoven has no AHU telemetry, so the ventilation rate, its schedule, the coil
capacity and the fan power are assumptions, not calibrated values. This module
turns a named scenario from `skoven.yaml: air_loop.scenarios` into the concrete
numbers the model build (`skoven_model.ahu_fcn`) and the supervisory gym
simulator (`use_case.skoven_RL_control`) need, so both always agree.

The reference scenario `ref_3ach_continuous` reproduces exactly the hard-coded
model the conference draft (2026-09-07) was built on: 3 ACH, 24/7, idealized
coil, 800 W fan.
"""
from __future__ import annotations

import datetime
import os
from dataclasses import dataclass, asdict
from typing import Optional

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
BUILDING_CONFIG_PATH = os.path.join(
    os.path.dirname(_HERE), "use_case", "building_configs", "skoven.yaml"
)

# The AHU_DEFAULTS flows/powers in skoven_model are sized for this rate.
REFERENCE_ACH = 3.0
CP_AIR = 1005.0  # J/(kg K) — same constant CoilTorchSystem uses (constants.CP_AIR)


@dataclass(frozen=True)
class AirLoopScenario:
    name: str
    ventilation_ach: float
    schedule: str                       # "continuous" | "occupied"
    setback_ach: float
    coil_capacity_frac: Optional[float]  # None = unlimited (idealized coil)
    fan_power_scale: float
    occupied_weekdays: tuple
    occupied_start: datetime.time
    occupied_end: datetime.time
    design_outdoor_temp_C: float

    # --- scaling relative to the 3-ACH reference AHU ------------------------
    @property
    def flow_scale(self) -> float:
        """Design-flow ratio vs the reference AHU (fan / heat-recovery sizing)."""
        return self.ventilation_ach / REFERENCE_ACH

    def is_occupied(self, dt: datetime.datetime) -> bool:
        """True while the AHU runs at its design rate. `dt` is converted to
        local Copenhagen wall-clock time by the caller (or is naive local)."""
        if self.schedule == "continuous":
            return True
        if dt.weekday() not in self.occupied_weekdays:
            return False
        t = dt.time()
        return self.occupied_start <= t < self.occupied_end

    def ach_at(self, dt: datetime.datetime) -> float:
        return self.ventilation_ach if self.is_occupied(dt) else self.setback_ach

    def coil_capacity_W(self, total_design_flow_kgs: float, hr_effectiveness: float,
                        supply_air_C: float = 21.0) -> Optional[float]:
        """Coil heating capacity [W], or None for the idealized unlimited coil.

        Design load = design mass flow · cp · (supply_air − T_after_HR) at the
        design outdoor temperature, with T_after_HR = T_out + eps·(21 − T_out)."""
        if self.coil_capacity_frac is None:
            return None
        T_out = self.design_outdoor_temp_C
        T_after_hr = T_out + hr_effectiveness * (21.0 - T_out)
        design_W = total_design_flow_kgs * CP_AIR * max(0.0, supply_air_C - T_after_hr)
        return float(self.coil_capacity_frac) * design_W

    def to_dict(self) -> dict:
        d = asdict(self)
        d["occupied_start"] = self.occupied_start.strftime("%H:%M")
        d["occupied_end"] = self.occupied_end.strftime("%H:%M")
        d["occupied_weekdays"] = list(self.occupied_weekdays)
        return d


def _load_cfg() -> dict:
    with open(BUILDING_CONFIG_PATH) as f:
        return yaml.safe_load(f)["air_loop"]


def list_scenarios() -> list:
    return sorted(_load_cfg()["scenarios"])


def default_scenario_name() -> str:
    return _load_cfg()["default_scenario"]


def load_air_scenario(name: Optional[str] = None) -> AirLoopScenario:
    """Resolve a named scenario (None → the configured default/reference)."""
    cfg = _load_cfg()
    name = name or cfg["default_scenario"]
    if name not in cfg["scenarios"]:
        raise ValueError(f"unknown air-loop scenario {name!r}; "
                         f"expected one of {sorted(cfg['scenarios'])}")
    s = cfg["scenarios"][name]
    if s["schedule"] not in ("continuous", "occupied"):
        raise ValueError(f"scenario {name!r}: schedule must be continuous|occupied")
    oh = cfg["occupied_hours"]
    return AirLoopScenario(
        name=name,
        ventilation_ach=float(s["ventilation_ach"]),
        schedule=s["schedule"],
        setback_ach=float(s.get("setback_ach", 0.0)),
        coil_capacity_frac=(None if s.get("coil_capacity_frac") is None
                            else float(s["coil_capacity_frac"])),
        fan_power_scale=float(s.get("fan_power_scale", 1.0)),
        occupied_weekdays=tuple(int(d) for d in oh["weekdays"]),
        occupied_start=datetime.time.fromisoformat(oh["start"]),
        occupied_end=datetime.time.fromisoformat(oh["end"]),
        design_outdoor_temp_C=float(cfg.get("design_outdoor_temp_C", -12.0)),
    )
