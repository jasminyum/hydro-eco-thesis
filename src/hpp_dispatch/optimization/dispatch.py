"""HiGHS dispatch, a peak-price rule, and an ex-post settlement.

The planner sees forecast inflow and the published day-ahead price.
The realised inflow is applied only when the plan is scored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from hpp_dispatch.config import PlantConfig


@dataclass
class DispatchResult:
    name: str
    q_plan: np.ndarray
    q_real: np.ndarray
    level: np.ndarray
    net_revenue: float
    imbalance_cost: float
    spill_m3: float
    solver: str


def _bounds_matrices(plant: PlantConfig, h0: float, inflow: np.ndarray, tighten_end: bool, use_ramp: bool):
    t_count = len(inflow)
    c = plant.level_coeff
    qmax = plant.q_max_m3s
    lower = np.tril(np.ones((t_count, t_count)))
    cumulative = np.cumsum(inflow)
    a_hi = np.hstack([-lower, -lower])
    b_hi = (plant.h_max_m - h0) / c - cumulative
    a_lo = np.hstack([lower, lower])
    b_lo = (h0 - plant.h_min_m) / c + cumulative
    if tighten_end:
        h_end = min(plant.h_max_m - 0.02, max(plant.h_min_m, h0 - 0.1))
        b_lo = b_lo.copy()
        b_lo[-1] = (h0 - h_end) / c + cumulative[-1]
    a_env = np.hstack([-np.eye(t_count), -np.eye(t_count)])
    b_env = np.full(t_count, -plant.q_env_m3s)
    budget = max(float(np.sum(inflow)), t_count * plant.q_env_m3s)
    a_budget = np.hstack([np.ones((1, t_count)), np.zeros((1, t_count))])
    blocks = [a_hi, a_lo, a_env, a_budget]
    rhs = [b_hi, b_lo, b_env, np.array([budget])]
    if use_ramp and t_count > 1:
        ramp = plant.ramp_frac * qmax
        diff = np.zeros((t_count - 1, 2 * t_count))
        for t in range(1, t_count):
            diff[t - 1, t] = 1.0
            diff[t - 1, t - 1] = -1.0
        blocks.extend([diff, -diff])
        rhs.extend([np.full(t_count - 1, ramp), np.full(t_count - 1, ramp)])
    bounds = [(0.0, qmax)] * t_count + [(0.0, None)] * t_count
    return np.vstack(blocks), np.concatenate(rhs), bounds


def solve_lp(plant: PlantConfig, h0: float, inflow: np.ndarray, price: np.ndarray):
    """Maximise day-ahead revenue of turbined water and penalise spill."""
    inflow = np.asarray(inflow, dtype=float)
    price = np.where(np.isfinite(price), price, np.nanmean(price))
    obj = np.concatenate(
        [-price * plant.turbine_mwh_per_m3s, np.full(len(inflow), plant.spill_penalty)]
    )
    for tighten, ramp, label in (
        (True, True, "highs"),
        (True, False, "highs-no-ramp"),
        (False, False, "highs-relaxed"),
    ):
        a_ub, b_ub, bounds = _bounds_matrices(plant, h0, inflow, tighten, ramp)
        result = linprog(obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if result.success:
            return result.x[: len(inflow)], label
    return None, "failed"


def flat_plan(plant: PlantConfig, inflow: np.ndarray) -> np.ndarray:
    q = float(np.mean(inflow))
    return np.full(len(inflow), np.clip(q, plant.q_env_m3s, plant.q_max_m3s))


def peak_rule_plan(plant: PlantConfig, h0: float, inflow: np.ndarray, price: np.ndarray) -> np.ndarray:
    """Fill the pool off-peak and release on hours above the median price."""
    t_count = len(inflow)
    qmax = plant.q_max_m3s
    desired = np.full(t_count, plant.q_env_m3s)
    remaining = max(float(np.sum(inflow)) - t_count * plant.q_env_m3s, 0.0)
    peak = price >= np.median(price)
    for t in np.argsort(-price):
        if not peak[t] or remaining <= 1e-9:
            break
        extra = min(qmax - plant.q_env_m3s, remaining)
        desired[t] += extra
        remaining -= extra
    return _repair(plant, h0, inflow, desired)


def _repair(plant: PlantConfig, h0: float, inflow: np.ndarray, desired: np.ndarray) -> np.ndarray:
    ramp = plant.ramp_frac * plant.q_max_m3s
    c = plant.level_coeff
    q = np.zeros(len(inflow))
    h = float(h0)
    prev = None
    for t, (qin, want) in enumerate(zip(inflow, desired)):
        qt = float(want if prev is None else np.clip(want, prev - ramp, prev + ramp))
        qt = min(qt, qin + max(0.0, (h - plant.h_min_m) / c), plant.q_max_m3s)
        minimum = max(0.0, qin - max(0.0, (plant.h_max_m - h) / c))
        qt = max(qt, min(minimum, plant.q_max_m3s))
        qt = float(np.clip(qt, 0.0, plant.q_max_m3s))
        h = float(np.clip(h + c * (qin - qt), plant.h_min_m, plant.h_max_m))
        q[t] = qt
        prev = qt
    return q


def execute_plan(plant: PlantConfig, h0: float, inflow_actual: np.ndarray, q_plan: np.ndarray):
    """Apply a plan to realised inflow. Turbine flow is cut at the lower pool."""
    c = plant.level_coeff
    q_real = np.zeros(len(q_plan))
    level = np.zeros(len(q_plan))
    spill = np.zeros(len(q_plan))
    h = float(h0)
    for t, (qin, qp) in enumerate(zip(inflow_actual, q_plan)):
        available = max(0.0, float(qin) + (h - plant.h_min_m) / c)
        qt = min(float(qp), available, plant.q_max_m3s)
        h = h + c * (float(qin) - qt)
        if h > plant.h_max_m:
            spill[t] = (h - plant.h_max_m) * plant.area_m2
            h = plant.h_max_m
        h = max(h, plant.h_min_m)
        q_real[t] = qt
        level[t] = h
    return q_real, level, float(spill.sum())


def settle(plant: PlantConfig, q_plan, q_real, price_dam, price_imb, tol: float = 0.03, coef: float = 0.03):
    """Day-ahead settlement with a tolerance band around the planned energy.

    Energy inside the band clears at the day-ahead price. Surplus outside the
    band clears at the cheaper of the two prices, scaled down. Shortage outside
    the band is charged at the dearer price, scaled up.
    """
    planned = np.asarray(q_plan, float) * plant.turbine_mwh_per_m3s
    realised = np.asarray(q_real, float) * plant.turbine_mwh_per_m3s
    deviation = realised - planned
    band = tol * np.maximum(planned, 0.0)
    inside = np.clip(deviation, -band, band)
    excess = deviation - inside
    surplus = np.maximum(excess, 0.0)
    shortage = np.maximum(-excess, 0.0)
    cheap = np.minimum(price_dam, price_imb) * (1.0 - coef)
    dear = np.maximum(price_dam, price_imb) * (1.0 + coef)
    net = planned * price_dam + inside * price_dam + surplus * cheap - shortage * dear
    gross = realised * price_dam
    return float(net.sum()), float((gross - net).sum())


def score_plan(plant, name, q_plan, h0, inflow_actual, price_dam, price_imb, solver: str) -> DispatchResult:
    q_real, level, spill = execute_plan(plant, h0, inflow_actual, q_plan)
    net, penalty = settle(plant, q_plan, q_real, price_dam, price_imb)
    return DispatchResult(name, q_plan, q_real, level, net, penalty, spill, solver)
