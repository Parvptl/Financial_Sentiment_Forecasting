"""
Statistical significance evaluation for the OELP forecasting pipeline.

Operates on existing outputs/metrics.json — no retraining.

Run from repo root:
    python scripts/run_significance_tests.py
    python scripts/run_significance_tests.py --plots
    python scripts/run_significance_tests.py --metrics outputs/metrics.json --n-boot 5000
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

from forecasting.significance import run_significance_analysis


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run statistical significance tests on forecasting outputs."
    )
    ap.add_argument(
        "--metrics",
        default=os.path.join(ROOT, "outputs", "metrics.json"),
        help="Path to metrics.json (default: outputs/metrics.json)",
    )
    ap.add_argument(
        "--out-dir",
        default=os.path.join(ROOT, "outputs"),
        help="Directory to write significance_table.txt / .tex (default: outputs/)",
    )
    ap.add_argument(
        "--n-boot",
        type=int,
        default=2000,
        help="Bootstrap resamples (default: 2000)",
    )
    ap.add_argument(
        "--plots",
        action="store_true",
        help="Also generate PNG significance strip plots into outputs/",
    )
    args = ap.parse_args()

    metrics_path = os.path.abspath(args.metrics)
    out_dir = os.path.abspath(args.out_dir)

    print(f"[significance] metrics  : {metrics_path}")
    print(f"[significance] output   : {out_dir}")
    print(f"[significance] n_boot   : {args.n_boot}")
    print(f"[significance] plots    : {args.plots}")
    print()

    output = run_significance_analysis(
        metrics_path=metrics_path,
        out_dir=out_dir,
        n_boot=args.n_boot,
        make_plots=args.plots,
    )

    # Print full console table and summary to stdout
    print(output["console_table"])
    print()
    print(output["summary_text"])
    print()
    print("[significance] Done.")


if __name__ == "__main__":
    main()
