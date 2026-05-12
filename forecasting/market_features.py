"""Per-event market microstructure features from Yahoo daily history (past-only)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def attach_market_features(
    panel: pd.DataFrame,
    histories: Dict[str, pd.DataFrame],
    lookback: int = 20,
) -> pd.DataFrame:
    """
    Requires columns: entity_symbol (key into histories), event_date.
    Adds: yf_logret_1d (close/close_prev-1 at event_date), roll_vol, roll_mean_ret, mom_10d.
    """
    out = panel.copy()
    yf_prev_ret = []
    vols = []
    mean_rets = []
    moms = []

    for _, r in out.iterrows():
        sym = r["entity_symbol"]
        d = pd.Timestamp(r["event_date"]).normalize()
        hist = histories.get(sym)
        if hist is None or hist.empty:
            yf_prev_ret.append(np.nan)
            vols.append(np.nan)
            mean_rets.append(np.nan)
            moms.append(np.nan)
            continue
        close = hist["Close"].sort_index()
        if d not in close.index:
            loc = close.index.searchsorted(d)
            if loc >= len(close.index):
                yf_prev_ret.append(np.nan)
                vols.append(np.nan)
                mean_rets.append(np.nan)
                moms.append(np.nan)
                continue
            d = close.index[loc]
        pos = close.index.get_loc(d)
        if isinstance(pos, slice):
            pos = pos.start
        elif isinstance(pos, np.ndarray):
            pos = int(pos.flat[0])
        else:
            pos = int(pos)
        if pos == 0:
            yf_prev_ret.append(np.nan)
        else:
            c0 = float(close.iloc[pos])
            c_1 = float(close.iloc[pos - 1])
            yf_prev_ret.append((c0 / c_1 - 1.0) if c_1 > 0 else np.nan)
        start = max(0, pos - lookback)
        window = close.iloc[start:pos + 1]
        if len(window) < 3:
            vols.append(np.nan)
            mean_rets.append(np.nan)
        else:
            lr = np.log(window / window.shift(1)).dropna()
            vols.append(float(lr.std(ddof=1)) if len(lr) > 1 else np.nan)
            mean_rets.append(float(lr.mean()) if len(lr) else np.nan)
        j10 = pos - 10
        if j10 >= 0:
            c10 = float(close.iloc[j10])
            moms.append((float(close.iloc[pos]) / c10 - 1.0) if c10 > 0 else np.nan)
        else:
            moms.append(np.nan)

    out["yf_prev_day_return"] = yf_prev_ret
    out[f"roll_vol_{lookback}d"] = vols
    out[f"roll_mean_logret_{lookback}d"] = mean_rets
    out["mom_10d"] = moms
    return out
