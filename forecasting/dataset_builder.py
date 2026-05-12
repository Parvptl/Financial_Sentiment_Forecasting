"""
Parse scraped CSV, align to trading sessions, download yfinance paths, build leakage-safe labels.
"""

from __future__ import annotations

import ast
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

from sentiment.entity_db import EntityDatabase
from sentiment.preprocess import create_target_text

from .config import ForecastConfig
from .market_features import attach_market_features
from .trading_calendar import (
    align_news_to_trading_day,
    forward_close_k,
    nse_trading_days,
)

logger = logging.getLogger(__name__)


def _parse_dict_cell(raw: Any) -> Optional[dict]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip()
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def parse_scraped_csv(path: str, entity_db: EntityDatabase) -> pd.DataFrame:
    raw = pd.read_csv(path)
    records: List[dict] = []
    for _, row in raw.iterrows():
        ent_sent = _parse_dict_cell(row.get("entities_sentiments"))
        open_p = _parse_dict_cell(row.get("open_prices"))
        close_p = _parse_dict_cell(row.get("close_prices"))
        if not ent_sent or not open_p or not close_p:
            continue
        headline = str(row.get("headline", "")).strip()
        dt = pd.to_datetime(row.get("datetime"), errors="coerce")
        if pd.isna(dt):
            continue
        sno = row.get("sno", row.name)
        for sym, sentiment in ent_sent.items():
            sentiment = str(sentiment).strip().lower()
            o = open_p.get(sym)
            c = close_p.get(sym)
            sym_norm = entity_db.normalize(sym) or str(sym).strip().upper()
            rec = {
                "sno": sno,
                "headline": headline,
                "entity_raw": sym,
                "entity_symbol": sym_norm,
                "gold_sentiment": sentiment,
                "news_ts": dt,
                "csv_open": float(o) if o is not None and float(o) > 0 else np.nan,
                "csv_close": float(c) if c is not None and float(c) > 0 else np.nan,
            }
            if not np.isnan(rec["csv_open"]) and rec["csv_open"] > 0:
                rec["csv_same_day_return"] = (
                    rec["csv_close"] - rec["csv_open"]
                ) / rec["csv_open"]
            else:
                rec["csv_same_day_return"] = np.nan
            records.append(rec)
    return pd.DataFrame.from_records(records)


def build_forecast_panel(
    cfg: ForecastConfig,
    project_root: str,
    entity_list_path: Optional[str] = None,
) -> pd.DataFrame:
    project_root = os.path.abspath(project_root)
    raw_path = cfg.resolve_path("raw_scraped_csv", project_root)
    elist = entity_list_path or cfg.resolve_path("entity_list_csv", project_root)
    entity_db = EntityDatabase(elist)

    base = parse_scraped_csv(raw_path, entity_db)
    if base.empty:
        raise RuntimeError("No rows parsed from scraped CSV")

    min_d = base["news_ts"].min().normalize() - pd.Timedelta(
        days=int(cfg.yfinance.get("start_buffer_days", 400))
    )
    max_d = base["news_ts"].max().normalize() + pd.Timedelta(
        days=int(cfg.yfinance.get("end_buffer_days", 60))
    )

    uniq_syms = sorted(base["entity_symbol"].unique().tolist())
    histories: Dict[str, pd.DataFrame] = {}
    session = str(cfg.yfinance.get("session", "NS"))
    for sym in tqdm(uniq_syms, desc="tickers"):
        for suf in (
            (".NS", ".BO") if session.upper() == "NS" else (".BO", ".NS")
        ):
            ysym = f"{sym}{suf}"
            try:
                df = yf.download(
                    ysym,
                    start=min_d.date().isoformat(),
                    end=(max_d + pd.Timedelta(days=1)).date().isoformat(),
                    auto_adjust=bool(cfg.yfinance.get("auto_adjust", True)),
                    progress=False,
                )
                if df is not None and not df.empty:
                    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                    histories[sym] = df
                    break
            except Exception:
                continue

    base["yahoo_key"] = base["entity_symbol"].map(lambda s: s if s in histories else None)
    base = base[base["yahoo_key"].notna()].copy()

    trading_days = nse_trading_days(min_d, max_d)

    rows: List[dict] = []
    horizons: List[int] = list(cfg.labels.get("horizons_trading_days", [1, 2, 5]))

    for _, r in tqdm(base.iterrows(), total=len(base), desc="align rows"):
        sym = r["yahoo_key"]
        hist = histories[sym]
        close = hist["Close"].sort_index()
        news_ts = pd.Timestamp(r["news_ts"])
        tday = align_news_to_trading_day(news_ts, trading_days)
        if tday not in close.index:
            loc = close.index.searchsorted(tday.normalize())
            if loc >= len(close.index):
                continue
            tday = close.index[loc]
        try:
            c0 = float(close.loc[tday])
        except Exception:
            continue
        if c0 <= 0:
            continue

        rec = r.to_dict()
        rec["event_date"] = tday
        rec["anchor_close_yf"] = c0
        rec["processed_text"] = create_target_text(
            r["headline"], str(r["entity_raw"]), entity_db
        ).strip()

        for h in horizons:
            _, fc = forward_close_k(tday, close, h)
            if fc is None or fc <= 0:
                rec[f"future_close_{h}d"] = np.nan
                rec[f"future_return_{h}d"] = np.nan
            else:
                rec[f"future_close_{h}d"] = fc
                rec[f"future_return_{h}d"] = (fc - c0) / c0

        thr = float(cfg.labels.get("direction_threshold_bp", 0)) / 10000.0
        for h in horizons:
            fr = rec.get(f"future_return_{h}d")
            if fr is None or (isinstance(fr, float) and np.isnan(fr)):
                rec[f"direction_{h}d"] = np.nan
            else:
                rec[f"direction_{h}d"] = 1 if fr > thr else 0  # 1=UP, 0=DOWN

        rows.append(rec)

    panel = pd.DataFrame(rows)
    # Benchmark optional: ^NSEI
    bench = yf.download(
        "^NSEI",
        start=min_d.date().isoformat(),
        end=(max_d + pd.Timedelta(days=1)).date().isoformat(),
        auto_adjust=True,
        progress=False,
    )
    if not bench.empty:
        bench.index = pd.to_datetime(bench.index).tz_localize(None).normalize()
        bclose = bench["Close"].sort_index()
        bench_daily_ret = bclose.pct_change()
        panel["mkt_ret_same_day"] = bench_daily_ret.reindex(
            panel["event_date"]
        ).to_numpy()

    lookback = int(cfg.features.get("market_lookback_trading_days", 20))
    panel = attach_market_features(panel, histories, lookback=lookback)
    panel["time_split"] = assign_time_split(panel["event_date"], cfg)

    os.makedirs(
        os.path.dirname(cfg.resolve_path("processed_parquet", project_root)) or ".",
        exist_ok=True,
    )
    out_path = cfg.resolve_path("processed_parquet", project_root)
    panel.to_parquet(out_path, index=False)
    logger.info("Wrote panel %s rows -> %s", len(panel), out_path)
    return panel


def assign_time_split(event_dates: pd.Series, cfg: ForecastConfig) -> pd.Series:
    train_end = pd.Timestamp(cfg.splits["train_end"])
    val_end = pd.Timestamp(cfg.splits["val_end"])
    s = pd.Series(index=event_dates.index, dtype=object)
    ed = pd.to_datetime(event_dates).dt.normalize()
    s[ed <= train_end] = "train"
    s[(ed > train_end) & (ed <= val_end)] = "val"
    s[ed > val_end] = "test"
    return s
