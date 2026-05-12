"""
Train/eval forecasting models and write metrics + plots.
Run from repo root:  python scripts/run_forecast_experiments.py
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

import pandas as pd

from forecasting.config import ForecastConfig
from forecasting.pipeline import run_experiment_suite
from forecasting.research_report import write_research_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "forecast.yaml"))
    ap.add_argument("--root", default=ROOT)
    ap.add_argument(
        "--panel",
        default=None,
        help="Parquet with sentiment columns (default: processed/forecast_panel_with_sentiment.parquet)",
    )
    args = ap.parse_args()
    args.root = os.path.abspath(args.root)
    args.config = os.path.abspath(args.config)
    cfg = ForecastConfig.load(args.config)
    panel_path = args.panel or os.path.join(
        args.root, "processed", "forecast_panel_with_sentiment.parquet"
    )
    panel_path = os.path.abspath(panel_path)
    print(f"run_forecast_experiments: root={args.root} panel={panel_path}")
    df = pd.read_parquet(panel_path)
    run_experiment_suite(df, cfg, project_root=args.root)
    write_research_report(
        metrics_path=os.path.join(
            cfg.resolve_path("outputs_dir", args.root), "metrics.json"
        ),
        out_txt=os.path.join(
            cfg.resolve_path("outputs_dir", args.root), "research_report.txt"
        ),
    )
    print("Experiments complete. See outputs/metrics.json and outputs/research_report.txt")


if __name__ == "__main__":
    main()
