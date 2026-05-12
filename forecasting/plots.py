"""Publication-style figures under plots/."""

from __future__ import annotations

import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_pred_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    path: str,
):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    plt.figure(figsize=(6, 6))
    plt.hexbin(yt, yp, gridsize=40, cmap="Blues", mincnt=1)
    lims = [np.nanmin([yt.min(), yp.min()]), np.nanmax([yt.max(), yp.max()])]
    plt.plot(lims, lims, "r--", lw=1)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_residual_time(
    dates: pd.Series,
    residual: np.ndarray,
    path: str,
):
    plt.figure(figsize=(10, 3))
    plt.plot(pd.to_datetime(dates), residual, ".", alpha=0.3, ms=3)
    plt.axhline(0, color="k", lw=0.5)
    plt.ylabel("Residual")
    plt.title("Residuals over time")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_corr_heatmap(df: pd.DataFrame, cols: List[str], path: str):
    sub = df[cols].corr(numeric_only=True)
    plt.figure(
        figsize=(max(6, len(cols) * 0.35), max(5, len(cols) * 0.35))
    )
    sns.heatmap(sub, annot=False, cmap="RdBu_r", center=0)
    plt.title("Feature correlation")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(
    names: List[str],
    importances: np.ndarray,
    path: str,
    top_k: int = 25,
):
    order = np.argsort(np.abs(importances))[::-1][:top_k]
    plt.figure(figsize=(8, max(4, top_k * 0.2)))
    plt.barh(np.array(names)[order][::-1], importances[order][::-1])
    plt.title("Feature importance (top {})".format(top_k))
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
