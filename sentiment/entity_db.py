"""Entity normalization from comprehensive entity list (same as SEntFiN pipeline)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import pandas as pd


class EntityDatabase:
    def __init__(self, path: str):
        self.symbol_to_names: Dict[str, List[str]] = {}
        self.name_to_symbol: Dict[str, str] = {}
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            symbol = str(row["Symbol"]).strip()
            variations = [v.strip() for v in str(row["Entity"]).split(",") if v.strip()]
            self.symbol_to_names[symbol] = variations
            for var in variations:
                self.name_to_symbol[var] = symbol
                self.name_to_symbol[var.lower()] = symbol

    def normalize(self, name: str) -> Optional[str]:
        return self.name_to_symbol.get(name) or self.name_to_symbol.get(name.lower())

    def find_span(self, text: str, entity: str) -> Optional[Tuple[int, int]]:
        idx = text.find(entity)
        if idx != -1:
            return (idx, idx + len(entity))
        match = re.search(re.escape(entity), text, re.IGNORECASE)
        return (match.start(), match.end()) if match else None
