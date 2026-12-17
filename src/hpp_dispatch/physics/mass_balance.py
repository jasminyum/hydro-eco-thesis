"""Mean-reverting hourly storage update.

The open water balance is

    H(t+1) = H(t) + (3600 / A) * (Qin(t) - Qturb(t))

A damping step pulls the level toward a causal reference as the horizon grows:

    H <- H - a * (H - Href),   a = 1 - exp(-1 / tau)

`tau = inf` leaves the balance undamped. Tau is chosen on the training slice only.
"""

from __future__ import annotations

import numpy as np

from hpp_dispatch.config import PlantConfig

TAU_GRID = (12.0, 24.0, 48.0, 96.0, np.inf)


def damping_alpha(tau_hours: float) -> float:
    if not np.isfinite(tau_hours):
        return 0.0
    return float(1.0 - np.exp(-1.0 / float(tau_hours)))


def causal_level_reference(level: np.ndarray, window: int = 24) -> np.ndarray:
    """Trailing mean of already observed levels. Index t uses levels before t."""
    ref = np.empty(len(level), dtype=float)
    csum = np.cumsum(level)
    for t in range(len(level)):
        lo = max(0, t - window)
        if t == lo:
            ref[t] = level[0]
            continue
        total = csum[t - 1] - (csum[lo - 1] if lo else 0.0)
        ref[t] = total / (t - lo)
    return ref


def simulate_level(
    plant: PlantConfig,
    h0: float,
    inflow: np.ndarray,
    turbine: np.ndarray,
    tau_hours: float = np.inf,
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """Return the level at the end of each hour in `inflow`."""
    inflow = np.asarray(inflow, dtype=float)
    turbine = np.asarray(turbine, dtype=float)
    alpha = damping_alpha(tau_hours)
    if reference is None:
        reference = np.full(len(inflow), h0, dtype=float)
    h = float(h0)
    out = np.empty(len(inflow), dtype=float)
    c = plant.level_coeff
    for t, (qin, qt) in enumerate(zip(inflow, turbine)):
        h = h + c * (float(qin) - float(qt))
        h = h - alpha * (h - float(reference[t]))
        h = float(np.clip(h, plant.h_min_m, plant.h_max_m))
        out[t] = h
    return out


def select_tau(
    plant: PlantConfig,
    h0: float,
    inflow: np.ndarray,
    turbine: np.ndarray,
    observed: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Pick the damping constant that minimises level MAE on `mask`."""
    best_tau = np.inf
    best_mae = np.inf
    for tau in TAU_GRID:
        pred = simulate_level(plant, h0, inflow, turbine, tau, reference)
        mae = float(np.mean(np.abs(pred[mask] - observed[mask])))
        if mae < best_mae - 1e-9:
            best_mae = mae
            best_tau = tau
    return float(best_tau)
