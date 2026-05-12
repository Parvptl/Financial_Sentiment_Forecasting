"""
Map scraped symbols (e.g. PFOCUS, AXISBANK) to Yahoo tickers (.NS / .BO).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import pandas as pd


@dataclass
class TickerResolver:
    """Resolve symbol -> yahoo_ticker with NSE primary, BSE fallback."""

    session: str = "NS"  # 'NS' or 'BO'

    def candidates(self, symbol: str) -> list[str]:
        s = str(symbol).strip().upper()
        if s.endswith(".NS") or s.endswith(".BO"):
            return [s]
        if self.session.upper() == "BO":
            return [f"{s}.BO", f"{s}.NS"]
        return [f"{s}.NS", f"{s}.BO"]

    def resolve_with_price_check(
        self, symbol: str, test_history: Dict[str, pd.DataFrame]
    ) -> Optional[str]:
        for yf_sym in self.candidates(symbol):
            if yf_sym in test_history and not test_history[yf_sym].empty:
                return yf_sym
        return None


def build_symbol_to_yahoo(
    symbols: list[str],
    histories: Dict[str, pd.DataFrame],
    session: str = "NS",
) -> Dict[str, str]:
    resolver = TickerResolver(session=session)
    out: Dict[str, str] = {}
    for sym in symbols:
        y = resolver.resolve_with_price_check(sym, histories)
        if y:
            out[sym] = y
    return out
