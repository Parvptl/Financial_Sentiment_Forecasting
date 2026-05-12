"""Trading-day alignment for Indian equities (NSE calendar when available)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

try:
    import pandas_market_calendars as mcal

    _XNSE = None

    def _get_nse():
        global _XNSE
        if _XNSE is None:
            for name in ("XNSE", "NSE", "BSE"):
                try:
                    _XNSE = mcal.get_calendar(name)
                    break
                except Exception:
                    continue
        return _XNSE

except Exception:  # pragma: no cover
    mcal = None  # type: ignore

    def _get_nse():
        return None


def nse_trading_days(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    cal = _get_nse()
    if cal is not None:
        sched = cal.schedule(start_date=start, end_date=end)
        return pd.DatetimeIndex(sched.index.normalize())
    # Weekdays only fallback (misses Indian holidays)
    b = pd.bdate_range(start=start.normalize(), end=end.normalize())
    return b


def next_trading_day(d: pd.Timestamp, trading_index: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
    """First trading day strictly after calendar date d."""
    d0 = pd.Timestamp(d).normalize()
    after = trading_index[trading_index > d0]
    if len(after) == 0:
        return None
    return after[0]


def align_news_to_trading_day(
    news_ts: pd.Timestamp, trading_days: pd.DatetimeIndex
) -> pd.Timestamp:
    """
    If headline falls on a non-trading day, use next session (news after close
    on Friday -> Monday).
    """
    d = news_ts.normalize()
    if d in trading_days:
        return d
    after = trading_days[trading_days >= d]
    if len(after) == 0:
        return d
    return after[0]


def close_on_or_before(
    date: pd.Timestamp, close_series: pd.Series
) -> Optional[pd.Timestamp]:
    """Last available index <= date."""
    ts = pd.Timestamp(date).normalize()
    avail = close_series.index[close_series.index <= ts]
    if len(avail) == 0:
        return None
    return avail.max()


def forward_close_k(
    anchor_date: pd.Timestamp,
    close_series: pd.Series,
    k_trading_days: int,
) -> tuple[Optional[pd.Timestamp], Optional[float]]:
    """
    k_trading_days after anchor_date's session close (anchor must be a date
    with a bar; we locate anchor in index then shift by k positions).
    """
    idx = close_series.index.sort_values()
    if anchor_date not in idx:
        loc = idx.searchsorted(anchor_date.normalize())
        if loc >= len(idx):
            return None, None
        anchor_date = idx[loc]
    pos = idx.get_loc(anchor_date)
    if isinstance(pos, slice):
        pos = pos.start
    elif isinstance(pos, np.ndarray):
        pos = int(pos.flat[0])
    else:
        pos = int(pos)
    j = int(pos) + k_trading_days
    if j >= len(idx):
        return None, None
    d2 = idx[j]
    return d2, float(close_series.loc[d2])
