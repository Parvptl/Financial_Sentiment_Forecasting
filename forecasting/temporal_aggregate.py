"""
Entity-level temporal sentiment aggregates (shift(1) = prior news only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def attach_temporal_sentiment_features(
    df: pd.DataFrame,
    windows_news: tuple[int, ...] = (3, 5),
    prior_cal_days: int = 5,
) -> pd.DataFrame:
    """
    Requires: entity_symbol, news_ts, prob_*, confidence, entropy, s2_score, pred_sentiment.
    """
    parts: list[pd.DataFrame] = []
    for _, sub in df.groupby("entity_symbol", sort=False):
        sub = sub.sort_values("news_ts").copy()
        for w in windows_news:
            sub[f"roll{w}_prob_pos_mean"] = (
                sub["prob_positive"].shift(1).rolling(w, min_periods=1).mean()
            )
            sub[f"roll{w}_confidence_mean"] = (
                sub["confidence"].shift(1).rolling(w, min_periods=1).mean()
            )
            sub[f"roll{w}_entropy_mean"] = (
                sub["entropy"].shift(1).rolling(w, min_periods=1).mean()
            )
            sub[f"roll{w}_s2_mean"] = (
                sub["s2_score"].shift(1).rolling(w, min_periods=1).mean()
            )
            sub[f"roll{w}_sent_momentum"] = (
                sub["s2_score"].shift(1).diff().rolling(max(2, w), min_periods=1).mean()
            )
            sub[f"roll{w}_s2_std"] = (
                sub["s2_score"].shift(1).rolling(w, min_periods=1).std()
            )

        ts = pd.to_datetime(sub["news_ts"], utc=False)
        counts: list[int] = []
        pos_rat: list[float] = []
        neg_rat: list[float] = []
        pred = sub["pred_sentiment"].astype(str).values
        for i in range(len(sub)):
            t0 = pd.Timestamp(ts.iloc[i])
            m = ((ts < t0) & (ts >= t0 - pd.Timedelta(days=prior_cal_days))).to_numpy()
            counts.append(int(m.sum()))
            if m.sum() == 0:
                pos_rat.append(np.nan)
                neg_rat.append(np.nan)
            else:
                pr = pred[m]
                pos_rat.append(float((pr == "positive").mean()))
                neg_rat.append(float((pr == "negative").mean()))
        sub["news_count_prior_5cal"] = counts
        sub["prior_5d_pos_ratio"] = pos_rat
        sub["prior_5d_neg_ratio"] = neg_rat
        parts.append(sub)
    out = pd.concat(parts, axis=0)
    return out.sort_index()
