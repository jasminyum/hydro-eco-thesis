"""End-to-end demo on one synthetic plant case.

Stages
1. Causal windows of inflow, weather, level, and published price.
2. BiLSTM + temporal attention one-step inflow forecast.
3. Gradient-boosted residual (XGBoost or LightGBM) on that forecast.
4. Damped mass balance for storage level, with tau fit on the training slice.
5. A second tree corrects the physical level.
6. HiGHS schedules the last 24 hours from the forecast inflow and published prices.
   The score uses realised inflow only after the plan is fixed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hpp_dispatch.config import PlantConfig, get_plant
from hpp_dispatch.io import load_hourly_csv
from hpp_dispatch.models.bilstm_attention import fit_inflow_model
from hpp_dispatch.models.tree_residual import fit_residual, predict_residual
from hpp_dispatch.optimization.dispatch import flat_plan, peak_rule_plan, score_plan, solve_lp
from hpp_dispatch.physics.mass_balance import causal_level_reference, select_tau, simulate_level

ROOT = Path(__file__).resolve().parents[2]
SEQ_LEN = 24
HOLDOUT = 48


def sample_path(plant_id: str) -> Path:
    return ROOT / "data" / "sample" / f"{plant_id.lower()}_hourly.csv"


def feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    hour = frame["timestamp"].dt.hour.to_numpy()
    return np.column_stack(
        [
            frame["inflow_m3s"].to_numpy(float),
            frame["rain_mm"].to_numpy(float),
            frame["temp_c"].to_numpy(float),
            frame["level_m"].to_numpy(float),
            frame["price_dam"].to_numpy(float),
            np.sin(2 * np.pi * hour / 24.0),
            np.cos(2 * np.pi * hour / 24.0),
        ]
    ).astype(float)


def _windows(features: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.stack([features[i - SEQ_LEN : i] for i in indices]).astype(np.float32)


def _residual_rows(features: np.ndarray, base: np.ndarray, indices: np.ndarray) -> np.ndarray:
    rows = []
    for pos, i in enumerate(indices):
        hour_sin = features[i - 1, 5]
        hour_cos = features[i - 1, 6]
        rows.append(
            [
                base[pos],
                features[i - 1, 0],
                features[i - 1, 1],
                features[i - 1, 3],
                hour_sin,
                hour_cos,
            ]
        )
    return np.asarray(rows, dtype=float)


def _recursive_inflow(plant, model, residual, features, origin: int, horizon: int) -> np.ndarray:
    hist = features[:origin].copy()
    preds = []
    for step in range(horizon):
        t = origin + step
        window = hist[-SEQ_LEN:][None, ...].astype(np.float32)
        base = float(model.predict_windows(window)[0])
        row = _residual_rows(np.vstack([hist, np.zeros((1, hist.shape[1]))]), np.array([base]), np.array([len(hist)]))
        # The helper reads features[i - 1]; i == len(hist) is the row about to be written.
        corrected = max(0.0, base + float(predict_residual(residual, row)[0]))
        level = float(hist[-1, 3] + plant.level_coeff * (corrected - plant.q_env_m3s))
        level = float(np.clip(level, plant.h_min_m, plant.h_max_m))
        hour = int(t % 24)
        nxt = np.array(
            [
                corrected,
                hist[-1, 1],
                hist[-1, 2],
                level,
                features[t, 4],
                np.sin(2 * np.pi * hour / 24.0),
                np.cos(2 * np.pi * hour / 24.0),
            ]
        )
        hist = np.vstack([hist, nxt])
        preds.append(corrected)
    return np.asarray(preds, dtype=float)


def run_case(plant: PlantConfig, frame: pd.DataFrame) -> dict:
    features = feature_matrix(frame)
    inflow = frame["inflow_m3s"].to_numpy(float)
    level = frame["level_m"].to_numpy(float)
    generation = frame["generation_mwh"].to_numpy(float)
    n = len(frame)
    fit_end = n - HOLDOUT
    all_idx = np.arange(SEQ_LEN, n)
    train_idx = all_idx[all_idx < fit_end]
    if len(train_idx) < 64:
        raise ValueError("Sample is too short for the hold-out used by the demo")
    split = train_idx[int(len(train_idx) * 0.8)]
    lstm_idx = train_idx[train_idx < split]
    resid_idx = train_idx[train_idx >= split]
    test_idx = all_idx[all_idx >= fit_end]

    model = fit_inflow_model(_windows(features, lstm_idx), inflow[lstm_idx])
    base_resid = model.predict_windows(_windows(features, resid_idx))
    residual = fit_residual(_residual_rows(features, base_resid, resid_idx), inflow[resid_idx] - base_resid)
    base_test = model.predict_windows(_windows(features, test_idx))
    inflow_test = np.clip(
        base_test + predict_residual(residual, _residual_rows(features, base_test, test_idx)),
        0.0,
        None,
    )
    inflow_mae = float(np.mean(np.abs(inflow_test - inflow[test_idx])))
    persist_mae = float(np.mean(np.abs(inflow[test_idx - 1] - inflow[test_idx])))

    q_turb = np.r_[plant.q_env_m3s, generation[:-1] / plant.turbine_mwh_per_m3s]
    qin_hat = inflow.copy()
    base_train = model.predict_windows(_windows(features, train_idx))
    qin_hat[train_idx] = np.clip(
        base_train + predict_residual(residual, _residual_rows(features, base_train, train_idx)),
        0.0,
        None,
    )
    qin_hat[test_idx] = inflow_test
    reference = causal_level_reference(level)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[SEQ_LEN:fit_end] = True
    tau = select_tau(plant, float(level[0]), qin_hat, q_turb, level, reference, train_mask)
    physical = simulate_level(plant, float(level[0]), qin_hat, q_turb, tau, reference)
    level_rows = np.column_stack(
        [
            physical[train_idx],
            qin_hat[train_idx],
            features[train_idx, 1],
            features[train_idx, 5],
            features[train_idx, 6],
        ]
    )
    level_model = fit_residual(level_rows, level[train_idx] - physical[train_idx], seed=7)
    level_hat = physical[test_idx] + predict_residual(
        level_model,
        np.column_stack(
            [
                physical[test_idx],
                qin_hat[test_idx],
                features[test_idx, 1],
                features[test_idx, 5],
                features[test_idx, 6],
            ]
        ),
    )
    level_mae = float(np.mean(np.abs(level_hat - level[test_idx])))

    origin = n - 24
    q_forecast = _recursive_inflow(plant, model, residual, features, origin, 24)
    h0 = float(level[origin - 1])
    q_actual = inflow[origin:]
    price = frame["price_dam"].to_numpy(float)[origin:]
    price_imb = frame["price_imb"].to_numpy(float)[origin:]
    q_lp, solver = solve_lp(plant, h0, q_forecast, price)
    plans = [
        score_plan(plant, "flat", flat_plan(plant, q_forecast), h0, q_actual, price, price_imb, "analytic"),
        score_plan(
            plant,
            "peak-rule",
            peak_rule_plan(plant, h0, q_forecast, price),
            h0,
            q_actual,
            price,
            price_imb,
            "rule",
        ),
    ]
    if q_lp is not None:
        plans.append(score_plan(plant, "lp-highs", q_lp, h0, q_actual, price, price_imb, solver))
    q_perfect, perfect_solver = solve_lp(plant, h0, q_actual, price)
    if q_perfect is not None:
        plans.append(
            score_plan(plant, "perfect-info", q_perfect, h0, q_actual, price, price_imb, perfect_solver)
        )

    return {
        "plant_id": plant.plant_id,
        "case_label": plant.case_label,
        "hours": n,
        "inflow_mae": inflow_mae,
        "persistence_mae": persist_mae,
        "level_mae": level_mae,
        "tau_hours": None if not np.isfinite(tau) else tau,
        "tree_backend": getattr(residual, "_hpp_backend", "unknown"),
        "level_backend": getattr(level_model, "_hpp_backend", "unknown"),
        "forecast_inflow_m3s": q_forecast.tolist(),
        "plans": [
            {
                "name": plan.name,
                "solver": plan.solver,
                "net_revenue": plan.net_revenue,
                "imbalance_cost": plan.imbalance_cost,
                "spill_m3": plan.spill_m3,
            }
            for plan in plans
        ],
    }


def run_demo(plant_name: str = "plant_b") -> dict:
    plant = get_plant(plant_name)
    path = sample_path(plant.plant_id)
    frame = load_hourly_csv(path)
    report = run_case(plant, frame)
    report["sample"] = str(path.relative_to(ROOT))
    return report
