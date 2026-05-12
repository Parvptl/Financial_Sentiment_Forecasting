"""Classical ML baselines: linear, RF, XGB, LightGBM."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

Task = Literal["regression", "classification"]


def fit_classical(
    name: str,
    task: Task,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    scale: bool = True,
) -> Tuple[Any, Optional[StandardScaler]]:
    scaler = StandardScaler() if scale else None
    Xtr = scaler.fit_transform(X_train) if scaler else X_train

    if name == "linear":
        m = LinearRegression() if task == "regression" else LogisticRegression(
            max_iter=2000, random_state=seed
        )
    elif name == "ridge":
        m = (
            Ridge(alpha=1.0)
            if task == "regression"
            else LogisticRegression(penalty="l2", max_iter=2000, random_state=seed)
        )
    elif name == "rf":
        m = (
            RandomForestRegressor(
                n_estimators=300, random_state=seed, n_jobs=-1, max_depth=12
            )
            if task == "regression"
            else RandomForestClassifier(
                n_estimators=300, random_state=seed, n_jobs=-1, max_depth=12
            )
        )
    elif name == "xgb":
        if task == "regression":
            import xgboost as xgb

            m = xgb.XGBRegressor(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                n_jobs=-1,
            )
        else:
            import xgboost as xgb

            m = xgb.XGBClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                n_jobs=-1,
            )
    elif name == "lgbm":
        if task == "regression":
            import lightgbm as lgb

            m = lgb.LGBMRegressor(
                n_estimators=400,
                max_depth=-1,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            import lightgbm as lgb

            m = lgb.LGBMClassifier(
                n_estimators=400,
                max_depth=-1,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
    elif name == "mlp_sklearn":
        m = (
            MLPRegressor(
                hidden_layer_sizes=(256, 128),
                max_iter=300,
                random_state=seed,
                early_stopping=True,
            )
            if task == "regression"
            else MLPClassifier(
                hidden_layer_sizes=(256, 128),
                max_iter=300,
                random_state=seed,
                early_stopping=True,
            )
        )
    else:
        raise ValueError(f"Unknown model {name}")

    m.fit(Xtr, y_train)
    return m, scaler


def predict_classical(
    model: Any,
    scaler: Optional[StandardScaler],
    X: np.ndarray,
    task: Task,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    Xv = scaler.transform(X) if scaler else X
    if task == "regression":
        pred = model.predict(Xv)
        return pred.astype(float), None
    pred = model.predict(Xv)
    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(Xv)[:, 1]
    return pred.astype(int), prob


def tree_feature_importance(model: Any, names: np.ndarray) -> Optional[np.ndarray]:
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_)
    if hasattr(model, "coef_"):
        c = model.coef_
        if c.ndim == 2:
            c = np.abs(c).mean(axis=0)
        return np.abs(np.ravel(c))
    return None
