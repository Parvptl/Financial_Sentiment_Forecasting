from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ForecastConfig:
    splits: Dict[str, str]
    paths: Dict[str, Any]
    yfinance: Dict[str, Any]
    labels: Dict[str, Any]
    features: Dict[str, Any]
    random_seed: int

    @staticmethod
    def load(path: str) -> "ForecastConfig":
        path = os.path.abspath(path)
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return ForecastConfig(
            splits=raw["splits"],
            paths=raw["paths"],
            yfinance=raw["yfinance"],
            labels=raw["labels"],
            features=raw["features"],
            random_seed=int(raw.get("random_seed", 42)),
        )

    def resolve_path(self, key: str, base_dir: Optional[str] = None) -> str:
        p = self.paths[key]
        if base_dir and not os.path.isabs(p):
            return os.path.normpath(os.path.join(base_dir, p))
        return p
