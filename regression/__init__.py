"""
Regression-oriented entrypoints for the forecasting stack.

Primary implementation lives in `forecasting.pipeline.run_experiment_suite`.
"""

from forecasting.pipeline import run_experiment_suite

__all__ = ["run_experiment_suite"]
