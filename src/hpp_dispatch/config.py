"""Illustrative plant cases.

Parameters are rounded teaching values for the synthetic examples.
They are not the design sheet of any operating station.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PlantConfig:
    plant_id: str
    case_label: str
    p_max_mw: float
    turbine_mwh_per_m3s: float
    area_m2: float
    h_min_m: float
    h_max_m: float
    q_env_m3s: float
    ramp_frac: float
    spill_penalty: float
    upstream_lag_h: int

    @property
    def q_max_m3s(self) -> float:
        return self.p_max_mw / self.turbine_mwh_per_m3s

    @property
    def level_coeff(self) -> float:
        """Metres of storage change per (m3/s) sustained for one hour."""
        return 3600.0 / self.area_m2


PLANT_A = PlantConfig(
    plant_id="Plant_A",
    case_label="Run-of-River HPP (Case A)",
    p_max_mw=8.0,
    turbine_mwh_per_m3s=0.50,
    area_m2=90_000.0,
    h_min_m=40.0,
    h_max_m=41.6,
    q_env_m3s=1.0,
    ramp_frac=0.50,
    spill_penalty=1.0,
    upstream_lag_h=0,
)

PLANT_B = PlantConfig(
    plant_id="Plant_B",
    case_label="Cascade Regulated HPP (Case B)",
    p_max_mw=12.0,
    turbine_mwh_per_m3s=0.65,
    area_m2=450_000.0,
    h_min_m=100.0,
    h_max_m=104.0,
    q_env_m3s=1.2,
    ramp_frac=0.45,
    spill_penalty=1.0,
    upstream_lag_h=3,
)

PLANTS = {
    "plant_a": PLANT_A,
    "plant_b": PLANT_B,
}


def get_plant(name: str) -> PlantConfig:
    key = name.strip().lower().replace("-", "_")
    if key not in PLANTS:
        known = ", ".join(sorted(PLANTS))
        raise KeyError(f"Unknown plant '{name}'. Choose one of: {known}")
    return PLANTS[key]
