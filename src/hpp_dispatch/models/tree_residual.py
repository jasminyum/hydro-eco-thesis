"""Second-stage residual correction with XGBoost, LightGBM, or sklearn."""

from __future__ import annotations

import numpy as np


def fit_residual(features: np.ndarray, residual: np.ndarray, seed: int = 42):
    """Fit a shallow tree on `actual - base_prediction`.

    Preference order matches the study stack: XGBoost pseudo-Huber, then
    LightGBM, then sklearn gradient boosting when those libraries are absent.
    """
    try:
        import xgboost as xgb

        model = xgb.XGBRegressor(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=5.0,
            objective="reg:pseudohubererror",
            random_state=seed,
            n_jobs=1,
        )
        model.fit(features, residual)
        model._hpp_backend = "xgboost"
        return model
    except Exception:
        pass
    try:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            n_estimators=80,
            num_leaves=7,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=5.0,
            min_child_samples=8,
            verbosity=-1,
            random_state=seed,
            n_jobs=1,
        )
        model.fit(features, residual)
        model._hpp_backend = "lightgbm"
        return model
    except Exception:
        from sklearn.ensemble import GradientBoostingRegressor

        model = GradientBoostingRegressor(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            random_state=seed,
        )
        model.fit(features, residual)
        model._hpp_backend = "sklearn"
        return model


def predict_residual(model, features: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(features), dtype=float)
