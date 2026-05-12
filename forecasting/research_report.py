"""
Generate a structured research summary: methodology, leakage controls, ablations, error analysis checklist.
Output: outputs/research_report.txt (and optional printed console summary).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict


def write_research_report(
    metrics_path: str,
    out_txt: str,
    extra_notes: str = "",
) -> None:
    metrics: Dict[str, Any] = {}
    if os.path.isfile(metrics_path):
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)

    lines = []
    lines.append("=" * 72)
    lines.append("RESEARCH-GRADE FORECASTING PIPELINE — SUMMARY")
    lines.append("=" * 72)
    lines.append("")
    lines.append("1. ARCHITECTURE")
    lines.append("-" * 72)
    lines.append(
        "News → entity-marked headline → frozen DeBERTa (entity pooling) → "
        "sentiment probs, entropy, s2_score, pooled embeddings → "
        "entity-level temporal aggregates (shifted) → market features from Yahoo → "
        "chronological train/val/test → classical + MLP models → "
        "regression (returns) + classification (UP/DOWN)."
    )
    lines.append("")
    lines.append("2. LEAKAGE CONTROLS")
    lines.append("-" * 72)
    lines.append(
        "- Splits by event_date: train ≤ train_end, val (train_end, val_end], test > val_end."
    )
    lines.append(
        "- Sentiment model is frozen; trained only on labels, not future returns "
        "(no gradient from forecasting task into DeBERTa in v1)."
    )
    lines.append(
        "- Rolling sentiment features use shift(1) within entity so the current "
        "row does not include future news in the same window."
    )
    lines.append(
        "- Market rolling vol/mean uses history up to and including event session; "
        "future closes for labels are strictly after anchor close."
    )
    lines.append(
        "- PCA on embeddings fit on train split only; applied to val/test."
    )
    lines.append(
        "- Same-day scraped OHLC is end-of-day information; for strict intraday "
        "studies, filter to post-close timestamps or drop same-day price features."
    )
    lines.append("")
    lines.append("3. ABLATION EXPERIMENT PLAN")
    lines.append("-" * 72)
    lines.append("A. sentiment_only — prob vectors + confidence + entropy + s2.")
    lines.append("B. sentiment_temporal — A + rolling entity sentiment (3/5 news).")
    lines.append("C. sentiment_embeddings — A + PCA(pooled transformer embedding).")
    lines.append("D. full — A + B + market microstructure + index co-movement.")
    lines.append("E. confidence-weighted training — replicate D with sample_weight=confidence.")
    lines.append(
        "F. entity-aware vs headline-only — re-run extractor on texts without "
        "[TARGET] spans (separate run; compare R² / directional accuracy)."
    )
    lines.append("")
    lines.append("4. VS SENTFiN-STYLE METHODOLOGY")
    lines.append("-" * 72)
    lines.append(
        "SEntFiN evaluates sentiment classification against human labels; this stack "
        "evaluates economic forward returns. Report both: (i) sentiment accuracy on "
        "held-out news, (ii) out-of-sample return correlation / calibration plots."
    )
    lines.append("")
    lines.append("5. WHY SIGNALS MAY FAIL (ERROR ANALYSIS FRAMEWORK)")
    lines.append("-" * 72)
    lines.append("- Efficient pricing: drift already in price before headline print.")
    lines.append("- Wrong entity linkage: ticker mismatch .NS vs .BO or stale symbol.")
    lines.append("- Thin liquidity / gaps: Yahoo daily bars miss microstructure.")
    lines.append("- Regime shift: sentiment-return mapping unstable 2020 vs 2025.")
    lines.append("- Label noise: direction threshold near zero magnifies tie-break error.")
    lines.append("- Confounding macro shocks: sector/index moves dominate idiosyncratic news.")
    lines.append("")
    lines.append("6. SUGGESTED IMPROVEMENTS")
    lines.append("-" * 72)
    lines.append("- Add sector/industry dummies from Yahoo `info` (cached batch job).")
    lines.append("- Event-time alignment: anchor on minute bars for large caps.")
    lines.append("- Heterogeneous treatment: interact sentiment with volatility / turnover.")
    lines.append("- Calibrated probabilistic classification (isotonic on val split).")
    lines.append("- Optional fine-tune: multi-task head on top of frozen backbone (careful CV).")
    lines.append("")
    lines.append("7. METRICS SNAPSHOT (from metrics.json)")
    lines.append("-" * 72)
    if not metrics:
        lines.append("(Run scripts/run_forecast_experiments.py first.)")
    else:
        lines.append(json.dumps(metrics, indent=2)[:12000])
    lines.append("")
    if extra_notes:
        lines.append("8. USER / RUN NOTES")
        lines.append("-" * 72)
        lines.append(extra_notes)
    lines.append("")
    os.makedirs(os.path.dirname(out_txt) or ".", exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
