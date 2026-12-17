"""Deterministic synthetic hourly series for the two public case studies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hpp_dispatch.config import PLANT_A, PLANT_B, PlantConfig

SAMPLE_COLUMNS = [
    "timestamp",
    "inflow_m3s",
    "generation_mwh",
    "level_m",
    "price_dam",
    "price_imb",
    "rain_mm",
    "temp_c",
]


def generate_hourly(plant: PlantConfig, days: int = 21, seed: int = 42) -> pd.DataFrame:
    """Build a small hourly frame with inflow, storage, generation, and prices.

    Case A is a short-reservoir run-of-river shape: local inflow reaches the
    turbines with almost no lag. Case B adds a lagged upstream release, which
    stands in for cascade travel time. Neither series is a measured record.
    """
    rng = np.random.default_rng(seed if plant.plant_id == "Plant_A" else seed + 7)
    n = int(days) * 24
    hour = np.arange(n) % 24
    clock = pd.date_range("2024-01-01", periods=n, freq="h")

    upstream = 9.0 + 3.2 * np.sin(2 * np.pi * (hour - 7) / 24.0)
    upstream += rng.normal(0.0, 0.35, n)
    upstream = np.clip(upstream, 2.0, None)

    lag = int(plant.upstream_lag_h)
    lagged = np.roll(upstream, lag)
    if lag > 0:
        lagged[:lag] = upstream[:lag]

    local = 5.0 + 1.4 * np.sin(2 * np.pi * (hour - 4) / 24.0)
    local += 0.8 * np.sin(2 * np.pi * np.arange(n) / (24.0 * 7.0))
    local += rng.normal(0.0, 0.25, n)

    rain = np.zeros(n)
    for start in range(36, n - 8, 78):
        width = int(rng.integers(4, 8))
        rain[start : start + width] = rng.uniform(0.8, 3.5, width)
    kernel = np.array([0.15, 0.35, 0.7, 0.45, 0.2])
    rain_effect = np.convolve(rain, kernel, mode="full")[:n]

    if plant.upstream_lag_h <= 0:
        inflow = 0.85 * local + 0.55 * upstream + 0.45 * rain_effect
    else:
        inflow = 0.40 * local + 0.70 * lagged + 0.40 * rain_effect
    inflow = np.clip(inflow, 0.4, None)

    price = 58.0 + 24.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    price += 6.0 * np.sin(2 * np.pi * np.arange(n) / (24.0 * 7.0))
    price += rng.normal(0.0, 1.8, n)
    price = np.clip(price, 12.0, None)
    price_imb = np.clip(price * (1.0 + rng.normal(0.0, 0.04, n)), 8.0, None)
    temp = 11.0 + 7.0 * np.sin(2 * np.pi * (hour - 15) / 24.0) + rng.normal(0.0, 0.4, n)

    q_turb, level = _simulate_storage(plant, inflow, price)
    generation = q_turb * plant.turbine_mwh_per_m3s

    frame = pd.DataFrame(
        {
            "timestamp": clock,
            "inflow_m3s": np.round(inflow, 4),
            "generation_mwh": np.round(generation, 4),
            "level_m": np.round(level, 4),
            "price_dam": np.round(price, 4),
            "price_imb": np.round(price_imb, 4),
            "rain_mm": np.round(rain, 4),
            "temp_c": np.round(temp, 4),
        }
    )
    return frame.loc[:, SAMPLE_COLUMNS]


def _simulate_storage(plant: PlantConfig, inflow: np.ndarray, price: np.ndarray):
    """Release more water on high-price hours, then clip the pool to its band."""
    qmax = plant.q_max_m3s
    threshold = np.median(price)
    desired = np.where(price >= threshold, 0.82 * qmax, plant.q_env_m3s)
    ramp = plant.ramp_frac * qmax
    q = np.zeros(len(inflow))
    level = np.zeros(len(inflow))
    h = 0.55 * plant.h_min_m + 0.45 * plant.h_max_m
    prev = plant.q_env_m3s
    c = plant.level_coeff
    for t, (qin, want) in enumerate(zip(inflow, desired)):
        qt = float(np.clip(want, prev - ramp, prev + ramp))
        room_up = (plant.h_max_m - h) / c
        room_down = (h - plant.h_min_m) / c
        qt = min(qt, qin + room_down, qmax)
        qt = max(qt, max(0.0, qin - room_up))
        qt = float(np.clip(qt, 0.0, qmax))
        h = h + c * (qin - qt)
        h = float(np.clip(h, plant.h_min_m, plant.h_max_m))
        q[t] = qt
        level[t] = h
        prev = qt
    return q, level


def export_samples(directory: Path, days: int = 21) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for plant, name in ((PLANT_A, "plant_a_hourly.csv"), (PLANT_B, "plant_b_hourly.csv")):
        path = directory / name
        generate_hourly(plant, days=days).to_csv(path, index=False)
        written.append(path)
    return written
