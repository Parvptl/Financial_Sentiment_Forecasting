"""
Build leakage-safe panel with Yahoo future closes + market features.
Run from repo root:  python scripts/build_dataset.py
"""

from __future__ import annotations

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_ROOT = os.path.dirname(_SCRIPT_DIR)
ROOT = os.path.abspath(os.environ.get("FORECAST_PROJECT_ROOT", _DEFAULT_ROOT))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from forecasting.config import ForecastConfig
from forecasting.dataset_builder import build_forecast_panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=os.path.join(ROOT, "configs", "forecast.yaml"),
        help="Path to forecast.yaml",
    )
    ap.add_argument(
        "--root",
        default=ROOT,
        help="Project root (CSV files live here by default)",
    )
    args = ap.parse_args()
    args.root = os.path.abspath(args.root)
    args.config = os.path.abspath(args.config)
    cfg = ForecastConfig.load(args.config)
    print(f"build_dataset: root={args.root} config={args.config}")
    build_forecast_panel(cfg, project_root=args.root)
    print("Done. Next: copy DeBERTa checkpoint to models/sentiment_best.pt then run extract_sentiment_features.py")


if __name__ == "__main__":
    main()
