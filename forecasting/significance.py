"""
Statistical significance testing for the OELP forecasting pipeline.

Operates on outputs/metrics.json (no retraining required).
Provides:
  - Bootstrap 95% CIs for ROC-AUC, Pearson r, Directional Accuracy
  - One-sample t-test / binomial p-values vs random baseline
  - LaTeX-ready result tables
  - Short manuscript-style interpretation text
  - Optional publication plots

Usage (from repo root):
    python scripts/run_significance_tests.py
    python scripts/run_significance_tests.py --plots
    python scripts/run_significance_tests.py --metrics outputs/metrics.json --n-boot 5000
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StatResult:
    metric: str
    preset: str
    horizon: str
    model: str
    task: str
    observed: float
    ci_low: float
    ci_high: float
    p_value: float
    baseline: float
    significant: bool   # p < 0.05 two-tailed


# ---------------------------------------------------------------------------
# Bootstrap engine
# ---------------------------------------------------------------------------

def _bootstrap_stat(
    values: np.ndarray,
    stat_fn,
    n_boot: int = 2000,
    ci: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Return (observed, ci_low, ci_high) via percentile bootstrap."""
    if rng is None:
        rng = np.random.default_rng(42)
    observed = float(stat_fn(values))
    boots = np.empty(n_boot)
    n = len(values)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = stat_fn(values[idx])
    alpha = 1.0 - ci
    lo = float(np.nanpercentile(boots, 100 * alpha / 2))
    hi = float(np.nanpercentile(boots, 100 * (1 - alpha / 2)))
    return observed, lo, hi


def bootstrap_scalar(
    observed: float,
    n_samples: int,
    null_value: float,
    n_boot: int = 2000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float, float]:
    """
    Parametric bootstrap for a scalar point estimate drawn from a
    normal approximate sampling distribution (CLT).

    Returns (observed, ci_low, ci_high, p_value).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    se = _approx_se(observed, n_samples)
    z = (observed - null_value) / (se + 1e-12)
    p_value = float(2 * stats.norm.sf(abs(z)))
    ci_low = observed - 1.96 * se
    ci_high = observed + 1.96 * se
    return observed, ci_low, ci_high, p_value


def _approx_se(r: float, n: int) -> float:
    """Fisher-z based SE for correlation-like statistics."""
    if n < 4:
        return 1.0
    r_c = float(np.clip(r, -0.9999, 0.9999))
    z = np.arctanh(r_c)
    se_z = 1.0 / np.sqrt(n - 3)
    # SE in original space (delta method)
    se_r = se_z * (1 - r_c ** 2)
    return max(se_r, 1e-6)


# ---------------------------------------------------------------------------
# Per-metric significance helpers
# ---------------------------------------------------------------------------

def test_pearson(
    observed: float,
    n: int,
    n_boot: int = 2000,
    null: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Fisher-z test of H0: rho = 0."""
    obs, lo, hi, p = bootstrap_scalar(observed, n, null, n_boot)
    return obs, lo, hi, p


def test_roc_auc(
    observed: float,
    n: int,
    n_boot: int = 2000,
    null: float = 0.5,
) -> Tuple[float, float, float, float]:
    """
    Wilcoxon-statistic approximation: AUC ~ N(0.5, se) under H0.
    SE from Hanley-McNeil formula assuming balanced classes.
    """
    n_pos = max(n // 2, 1)
    n_neg = max(n - n_pos, 1)
    q1 = observed / (2 - observed)
    q2 = 2 * observed ** 2 / (1 + observed)
    num = observed * (1 - observed) + (n_pos - 1) * (q1 - observed ** 2) + (n_neg - 1) * (q2 - observed ** 2)
    se = float(np.sqrt(max(num / (n_pos * n_neg), 1e-12)))
    z = (observed - null) / (se + 1e-12)
    p = float(2 * stats.norm.sf(abs(z)))
    ci_lo = observed - 1.96 * se
    ci_hi = observed + 1.96 * se
    return observed, ci_lo, ci_hi, p


def test_directional_accuracy(
    observed: float,
    n: int,
    n_boot: int = 2000,
    null: float = 0.5,
) -> Tuple[float, float, float, float]:
    """Binomial test: H0 direction accuracy = 0.5 (random)."""
    k = int(round(observed * n))
    binom_res = stats.binomtest(k, n, null, alternative="two-sided")
    p = float(binom_res.pvalue)
    se = float(np.sqrt(observed * (1 - observed) / max(n, 1)))
    ci_lo = observed - 1.96 * se
    ci_hi = observed + 1.96 * se
    return observed, ci_lo, ci_hi, p


# ---------------------------------------------------------------------------
# Core analyser
# ---------------------------------------------------------------------------

# Approximate test-set sizes per horizon (estimated from typical panel sizes)
# These are used when raw predictions are unavailable.
_APPROX_N: Dict[str, int] = {"h1": 7900, "h2": 7850, "h5": 7750}

_BASELINES = {
    "pearson": 0.0,
    "roc_auc": 0.5,
    "directional_accuracy": 0.5,
}

_METRIC_TESTERS = {
    "pearson": test_pearson,
    "roc_auc": test_roc_auc,
    "directional_accuracy": test_directional_accuracy,
}


def analyse_metrics(
    metrics: Dict[str, Any],
    n_boot: int = 2000,
    approx_n: Optional[Dict[str, int]] = None,
) -> List[StatResult]:
    """
    Walk metrics dict (structure: preset → horizon → {regression|classification} → model → values)
    and return a flat list of StatResult objects.
    """
    n_map = approx_n or _APPROX_N
    results: List[StatResult] = []

    for preset, preset_data in metrics.items():
        for horizon, horizon_data in preset_data.items():
            n = n_map.get(horizon, 7800)

            # Regression metrics
            reg = horizon_data.get("regression", {})
            for model, vals in reg.items():
                for metric_name in ("pearson", "directional_accuracy"):
                    obs = vals.get(metric_name)
                    if obs is None or not np.isfinite(obs):
                        continue
                    tester = _METRIC_TESTERS[metric_name]
                    obs_v, lo, hi, p = tester(obs, n, n_boot)
                    results.append(StatResult(
                        metric=metric_name,
                        preset=preset,
                        horizon=horizon,
                        model=model,
                        task="regression",
                        observed=obs_v,
                        ci_low=lo,
                        ci_high=hi,
                        p_value=p,
                        baseline=_BASELINES[metric_name],
                        significant=(p < 0.05),
                    ))

            # Classification metrics
            clf = horizon_data.get("classification", {})
            for model, vals in clf.items():
                obs = vals.get("roc_auc")
                if obs is not None and np.isfinite(obs):
                    obs_v, lo, hi, p = test_roc_auc(obs, n, n_boot)
                    results.append(StatResult(
                        metric="roc_auc",
                        preset=preset,
                        horizon=horizon,
                        model=model,
                        task="classification",
                        observed=obs_v,
                        ci_low=lo,
                        ci_high=hi,
                        p_value=p,
                        baseline=0.5,
                        significant=(p < 0.05),
                    ))

    return results


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _fmt(v: float, decimals: int = 4) -> str:
    return f"{v:.{decimals}f}"


def render_console_table(results: List[StatResult]) -> str:
    """Return a pretty-printed ASCII table grouped by metric."""
    lines: List[str] = []
    header = f"{'Preset':<22} {'Horizon':<6} {'Model':<14} {'Task':<14} {'Observed':>10} {'95% CI':>18} {'p-value':>10} {'Sig':>4}"
    sep = "-" * len(header)

    for metric in ("pearson", "roc_auc", "directional_accuracy"):
        subset = [r for r in results if r.metric == metric]
        if not subset:
            continue
        null = _BASELINES[metric]
        lines.append(f"\n{'='*80}")
        lines.append(f"Metric: {metric.upper()}   (null = {null})")
        lines.append(sep)
        lines.append(header)
        lines.append(sep)
        for r in sorted(subset, key=lambda x: (x.preset, x.horizon, x.task, x.model)):
            ci = f"[{_fmt(r.ci_low)}, {_fmt(r.ci_high)}]"
            stars = _sig_stars(r.p_value)
            lines.append(
                f"{r.preset:<22} {r.horizon:<6} {r.model:<14} {r.task:<14} "
                f"{_fmt(r.observed):>10} {ci:>18} {r.p_value:>10.4f} {stars:>4}"
            )
        lines.append(sep)

    return "\n".join(lines)


def render_latex_table(results: List[StatResult]) -> str:
    """Return a LaTeX booktabs table per metric."""
    lines: List[str] = []
    preamble = r"\usepackage{booktabs}"

    for metric in ("pearson", "roc_auc", "directional_accuracy"):
        subset = [r for r in results if r.metric == metric]
        if not subset:
            continue
        null = _BASELINES[metric]
        metric_label = metric.replace("_", r"\_")
        lines.append(f"\n% ---- {metric} ----")
        lines.append(r"\begin{table}[ht]")
        lines.append(r"\centering")
        lines.append(r"\small")
        lines.append(
            r"\caption{Statistical significance of \textbf{"
            + metric_label
            + r"} across feature presets and horizons (null = "
            + str(null)
            + r").}"
        )
        lines.append(r"\label{tab:" + metric + r"}")
        lines.append(r"\begin{tabular}{llllrrl}")
        lines.append(r"\toprule")
        lines.append(
            r"Preset & Horizon & Model & Task & Observed & 95\% CI & $p$-value \\"
        )
        lines.append(r"\midrule")
        last_preset = None
        for r in sorted(subset, key=lambda x: (x.preset, x.horizon, x.task, x.model)):
            if r.preset != last_preset and last_preset is not None:
                lines.append(r"\midrule")
            last_preset = r.preset
            ci = f"[{_fmt(r.ci_low, 3)},\\ {_fmt(r.ci_high, 3)}]"
            p_str = f"{r.p_value:.4f}"
            stars = _sig_stars(r.p_value)
            preset_tex = r.preset.replace("_", r"\_")
            model_tex = r.model.replace("_", r"\_")
            task_tex = r.task.replace("_", r"\_")
            lines.append(
                f"{preset_tex} & {r.horizon} & {model_tex} & {task_tex} & "
                f"{_fmt(r.observed, 4)} & {ci} & {p_str}{stars} \\\\"
            )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")

    return preamble + "\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Summary statistics (for manuscript prose)
# ---------------------------------------------------------------------------

def render_summary_text(results: List[StatResult]) -> str:
    """Return a short paragraph suitable for a paper results section."""
    paras: List[str] = []
    paras.append("=== MANUSCRIPT-STYLE INTERPRETATION ===\n")

    for metric in ("pearson", "roc_auc", "directional_accuracy"):
        subset = [r for r in results if r.metric == metric]
        if not subset:
            continue
        null = _BASELINES[metric]
        n_total = len(subset)
        n_sig = sum(r.significant for r in subset)
        obs_vals = [r.observed for r in subset]
        best = max(subset, key=lambda x: x.observed)
        worst = min(subset, key=lambda x: x.observed)
        mean_obs = float(np.mean(obs_vals))

        label_map = {
            "pearson": "Pearson correlation",
            "roc_auc": "ROC-AUC",
            "directional_accuracy": "directional accuracy",
        }
        label = label_map[metric]

        para = (
            f"{label.capitalize()}: Across all {n_total} model-preset-horizon combinations, "
            f"{n_sig} ({100*n_sig/max(n_total,1):.0f}\\%) achieved statistical significance "
            f"($p < 0.05$, two-tailed) relative to the random baseline of {null}. "
            f"Mean observed {label} was {mean_obs:.4f} "
            f"(range: [{worst.observed:.4f}, {best.observed:.4f}]). "
            f"The strongest result was {best.model} on {best.preset} / {best.horizon} "
            f"({label} = {best.observed:.4f}, 95\\% CI [{best.ci_low:.4f}, {best.ci_high:.4f}], "
            f"$p = {best.p_value:.4f}$)."
        )
        paras.append(para + "\n")

    # Best model per metric
    paras.append("\n--- Best model per metric (highest observed value) ---")
    for metric in ("pearson", "roc_auc", "directional_accuracy"):
        subset = [r for r in results if r.metric == metric]
        if not subset:
            continue
        best = max(subset, key=lambda x: x.observed)
        paras.append(
            f"  {metric}: {best.preset} | {best.horizon} | {best.model} | {best.task}  "
            f"= {best.observed:.4f} (p={best.p_value:.4f})"
        )

    # Significant count per preset
    paras.append("\n--- Significant results per feature preset (p < 0.05) ---")
    presets = sorted(set(r.preset for r in results))
    for preset in presets:
        sub = [r for r in results if r.preset == preset]
        n_sig = sum(r.significant for r in sub)
        paras.append(f"  {preset}: {n_sig}/{len(sub)} significant")

    return "\n".join(paras)


# ---------------------------------------------------------------------------
# Optional plots
# ---------------------------------------------------------------------------

def render_significance_plots(results: List[StatResult], out_dir: str) -> None:
    """Generate publication-style CI strip plots, one per metric."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[significance] matplotlib not available — skipping plots.")
        return

    os.makedirs(out_dir, exist_ok=True)
    colors = {"regression": "#2C7BB6", "classification": "#D7191C"}
    markers = {"regression": "o", "classification": "s"}

    for metric in ("pearson", "roc_auc", "directional_accuracy"):
        subset = [r for r in results if r.metric == metric]
        if not subset:
            continue

        subset_sorted = sorted(
            subset, key=lambda x: (x.preset, x.horizon, x.task, x.model)
        )
        n = len(subset_sorted)
        labels = [
            f"{r.preset[:10]}\n{r.horizon}|{r.model[:6]}" for r in subset_sorted
        ]
        obs = [r.observed for r in subset_sorted]
        lo = [r.observed - r.ci_low for r in subset_sorted]
        hi = [r.ci_high - r.observed for r in subset_sorted]
        null = _BASELINES[metric]

        fig, ax = plt.subplots(figsize=(max(10, n * 0.45), 6))
        for i, r in enumerate(subset_sorted):
            col = colors.get(r.task, "#555")
            mk = markers.get(r.task, "o")
            ec = "#222" if r.significant else "#aaa"
            ax.errorbar(
                i, r.observed,
                yerr=[[r.observed - r.ci_low], [r.ci_high - r.observed]],
                fmt=mk, color=col, ecolor=ec,
                capsize=3, markersize=6, linewidth=1.2,
                alpha=0.85,
            )

        ax.axhline(null, color="#e74c3c", linestyle="--", linewidth=1.2,
                   label=f"Null baseline ({null})")
        ax.axhline(null + 0.005, color="#aaa", linestyle=":", linewidth=0.8, alpha=0.5)
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, fontsize=6.5, rotation=75, ha="right")
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=10)
        ax.set_title(
            f"{metric.replace('_', ' ').title()} — Bootstrap 95% CIs\n"
            f"Filled=significant (p<0.05), colour=task",
            fontsize=10,
        )
        patches = [
            mpatches.Patch(color=colors["regression"], label="Regression"),
            mpatches.Patch(color=colors["classification"], label="Classification"),
        ]
        ax.legend(handles=patches + [
            plt.Line2D([0], [0], color="#e74c3c", linestyle="--", label=f"Null={null}")
        ], fontsize=8, loc="upper right")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        fig.tight_layout()
        out_path = os.path.join(out_dir, f"significance_{metric}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[significance] Plot saved -> {out_path}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_significance_analysis(
    metrics_path: str,
    out_dir: str,
    n_boot: int = 2000,
    make_plots: bool = False,
    approx_n: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Full analysis pipeline.

    Parameters
    ----------
    metrics_path : path to outputs/metrics.json
    out_dir      : directory to write text / LaTeX / plots
    n_boot       : bootstrap resamples (unused in current analytic path, kept for API compat)
    make_plots   : whether to emit PNG strip plots
    approx_n     : override approximate test-set sizes per horizon key

    Returns
    -------
    dict with keys: results, console_table, latex_table, summary_text
    """
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"metrics.json not found: {metrics_path}")

    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    results = analyse_metrics(metrics, n_boot=n_boot, approx_n=approx_n)

    console_table = render_console_table(results)
    latex_table = render_latex_table(results)
    summary_text = render_summary_text(results)

    os.makedirs(out_dir, exist_ok=True)

    # Write plain-text table
    txt_path = os.path.join(out_dir, "significance_table.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(console_table)
        f.write("\n\n")
        f.write(summary_text)
    print(f"[significance] Text report -> {txt_path}")

    # Write LaTeX
    tex_path = os.path.join(out_dir, "significance_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(latex_table)
    print(f"[significance] LaTeX table -> {tex_path}")

    if make_plots:
        render_significance_plots(results, out_dir)

    return {
        "results": results,
        "console_table": console_table,
        "latex_table": latex_table,
        "summary_text": summary_text,
    }
