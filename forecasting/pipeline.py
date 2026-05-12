"""
End-to-end experiment runner: temporal features, optional PCA on embeddings, train/eval, plots.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .ablation import build_feature_list
from .config import ForecastConfig
from .dataset_builder import assign_time_split
from .evaluation import classification_metrics, regression_metrics
from .models.classical import fit_classical, predict_classical, tree_feature_importance
from .models.mlp_torch import MLPConfig, TorchMLPWrapper
from .plots import (
    plot_corr_heatmap,
    plot_feature_importance,
    plot_pred_vs_actual,
    plot_residual_time,
)
from .temporal_aggregate import attach_temporal_sentiment_features


def _ensure_splits(df: pd.DataFrame, cfg: ForecastConfig) -> pd.DataFrame:
    out = df.copy()
    if "time_split" not in out.columns:
        out["time_split"] = assign_time_split(out["event_date"], cfg)
    return out


def _impute_median(train: np.ndarray, val: np.ndarray, test: np.ndarray):
    med = np.nanmedian(train, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def fill(x):
        x = x.copy()
        inds = np.where(~np.isfinite(x))
        if inds[0].size:
            x[inds] = np.take(med, inds[1])
        return x

    return fill(train), fill(val), fill(test)


def run_experiment_suite(
    df: pd.DataFrame,
    cfg: ForecastConfig,
    project_root: str,
    horizons: Optional[List[int]] = None,
    presets: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    project_root = os.path.abspath(project_root)

    horizons = horizons or list(cfg.labels.get("horizons_trading_days", [1, 2, 5]))
    presets = presets or [
        "sentiment_only",
        "sentiment_temporal",
        "sentiment_embeddings",
        "full",
    ]
    models = models or ["ridge", "rf", "xgb", "lgbm", "mlp_sklearn"]

    base = _ensure_splits(df, cfg)
    if "roll3_prob_pos_mean" not in base.columns:
        base = attach_temporal_sentiment_features(base)

    plots_dir = cfg.resolve_path("plots_dir", project_root)
    out_dir = cfg.resolve_path("outputs_dir", project_root)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    results: Dict[str, Any] = {}

    for preset in presets:
        work = base.copy()
        for c in list(work.columns):
            if str(c).startswith("pca_emb_"):
                work.drop(columns=[c], inplace=True)

        feat_cols = build_feature_list(preset, work.columns.tolist())
        emb_cols = sorted([c for c in work.columns if str(c).startswith("emb_p_")])
        use_pca = preset in ("sentiment_embeddings", "full") and bool(emb_cols)

        train_m = work["time_split"] == "train"
        val_m = work["time_split"] == "val"
        test_m = work["time_split"] == "test"

        if use_pca:
            X_train_e = work.loc[train_m, emb_cols].to_numpy(dtype=float)
            cap = int(cfg.features.get("embedding_dim_cap", 64))
            n_comp = min(cap, X_train_e.shape[1], max(1, int(train_m.sum()) - 1))
            pca = PCA(n_components=n_comp, random_state=cfg.random_seed)
            emb_tr = pca.fit_transform(np.nan_to_num(X_train_e, nan=0.0))
            emb_va = pca.transform(
                np.nan_to_num(work.loc[val_m, emb_cols].to_numpy(float), nan=0.0)
            )
            emb_te = pca.transform(
                np.nan_to_num(work.loc[test_m, emb_cols].to_numpy(float), nan=0.0)
            )
            for i in range(emb_tr.shape[1]):
                work.loc[train_m, f"pca_emb_{i}"] = emb_tr[:, i]
                work.loc[val_m, f"pca_emb_{i}"] = emb_va[:, i]
                work.loc[test_m, f"pca_emb_{i}"] = emb_te[:, i]
            feat_cols = [c for c in feat_cols if not str(c).startswith("emb_p_")]
            feat_cols += [f"pca_emb_{i}" for i in range(emb_tr.shape[1])]

        feat_cols = sorted(set([c for c in feat_cols if c in work.columns]))
        if not feat_cols:
            continue

        results[preset] = {}

        X_tr = work.loc[train_m, feat_cols].to_numpy(dtype=float)
        X_va = work.loc[val_m, feat_cols].to_numpy(dtype=float)
        X_te = work.loc[test_m, feat_cols].to_numpy(dtype=float)
        X_tr, X_va, X_te = _impute_median(X_tr, X_va, X_te)

        for h in horizons:
            y_col = f"future_return_{h}d"
            d_col = f"direction_{h}d"
            if y_col not in work.columns:
                continue

            y_tr = work.loc[train_m, y_col].to_numpy(float)
            y_va = work.loc[val_m, y_col].to_numpy(float)
            y_te = work.loc[test_m, y_col].to_numpy(float)
            m_tr = np.isfinite(y_tr)
            m_va = np.isfinite(y_va)
            m_te = np.isfinite(y_te)

            results[preset][f"h{h}"] = {"regression": {}, "classification": {}}

            for mname in models:
                reg_model, scaler = fit_classical(
                    mname, "regression", X_tr[m_tr], y_tr[m_tr], cfg.random_seed
                )
                pred_te, _ = predict_classical(reg_model, scaler, X_te[m_te], "regression")
                results[preset][f"h{h}"]["regression"][mname] = regression_metrics(
                    y_te[m_te], pred_te
                )
                plot_pred_vs_actual(
                    y_te[m_te],
                    pred_te,
                    title=f"{preset} {mname} h{h} reg",
                    path=os.path.join(
                        plots_dir, f"pred_vs_actual_{preset}_{mname}_h{h}.png"
                    ),
                )
                res = y_te[m_te] - pred_te
                plot_residual_time(
                    work.loc[test_m, "event_date"].values[m_te],
                    res,
                    path=os.path.join(
                        plots_dir, f"residual_time_{preset}_{mname}_h{h}.png"
                    ),
                )
                fi = tree_feature_importance(reg_model, np.array(feat_cols))
                if fi is not None and len(fi) == len(feat_cols):
                    plot_feature_importance(
                        feat_cols,
                        fi,
                        path=os.path.join(plots_dir, f"fi_{preset}_{mname}_h{h}.png"),
                    )

            mlp_cfg = MLPConfig(task="regression", epochs=30)
            mlp = TorchMLPWrapper(mlp_cfg, in_dim=X_tr.shape[1], out_dim=1)
            mlp.fit(X_tr[m_tr], y_tr[m_tr], X_va[m_va], y_va[m_va])
            pred_te_mlp = mlp.predict(X_te[m_te])
            results[preset][f"h{h}"]["regression"]["mlp_torch"] = regression_metrics(
                y_te[m_te], pred_te_mlp
            )

            if d_col in work.columns:
                yc_tr = work.loc[train_m, d_col].to_numpy(float)
                yc_te = work.loc[test_m, d_col].to_numpy(float)
                mt_tr = m_tr & np.isfinite(yc_tr)
                mt_te = m_te & np.isfinite(yc_te)

                clf, scl = fit_classical(
                    "linear",
                    "classification",
                    X_tr[mt_tr],
                    yc_tr[mt_tr].astype(int),
                    cfg.random_seed,
                )
                p_te, pr_te = predict_classical(clf, scl, X_te[mt_te], "classification")
                results[preset][f"h{h}"]["classification"]["logistic"] = (
                    classification_metrics(yc_te[mt_te].astype(int), p_te, pr_te)
                )

                for mname in ["rf", "xgb", "lgbm"]:
                    clf2, sc2 = fit_classical(
                        mname,
                        "classification",
                        X_tr[mt_tr],
                        yc_tr[mt_tr].astype(int),
                        cfg.random_seed,
                    )
                    p2, pr2 = predict_classical(clf2, sc2, X_te[mt_te], "classification")
                    results[preset][f"h{h}"]["classification"][mname] = (
                        classification_metrics(yc_te[mt_te].astype(int), p2, pr2)
                    )

        y0 = f"future_return_{horizons[0]}d"
        if y0 in work.columns:
            try:
                cols_h = feat_cols + [y0]
                plot_corr_heatmap(
                    work.loc[train_m, cols_h],
                    cols_h,
                    path=os.path.join(plots_dir, f"corr_{preset}.png"),
                )
            except Exception:
                pass

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=float)
    return results
