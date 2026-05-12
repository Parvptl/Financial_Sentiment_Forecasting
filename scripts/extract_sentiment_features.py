"""
Frozen sentiment encoder + embeddings → enrich processed panel parquet.
Run from repo root:  python scripts/extract_sentiment_features.py
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_ROOT = os.path.dirname(_SCRIPT_DIR)
ROOT = os.path.abspath(os.environ.get("FORECAST_PROJECT_ROOT", _DEFAULT_ROOT))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from forecasting.config import ForecastConfig
from sentiment.feature_extractor import SentimentFeatureExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "forecast.yaml"))
    ap.add_argument("--root", default=ROOT)
    ap.add_argument(
        "--output",
        default=None,
        help="Output parquet path (default: processed/forecast_panel_with_sentiment.parquet)",
    )
    args = ap.parse_args()
    args.root = os.path.abspath(args.root)
    args.config = os.path.abspath(args.config)
    cfg = ForecastConfig.load(args.config)
    in_path = cfg.resolve_path("processed_parquet", args.root)
    ckpt = cfg.resolve_path("sentiment_checkpoint", args.root)
    out_path = args.output or os.path.join(
        args.root, "processed", "forecast_panel_with_sentiment.parquet"
    )

    df = pd.read_parquet(in_path)
    texts = df["processed_text"].astype(str).tolist()

    raw_tok = cfg.paths.get("tokenizer_dir")
    tok_dir = cfg.resolve_path("tokenizer_dir", args.root) if raw_tok else None
    if tok_dir and not os.path.isdir(tok_dir):
        tok_dir = None

    ex = SentimentFeatureExtractor(
        model_id=str(cfg.paths.get("deberta_model_id", "microsoft/deberta-v3-base")),
        checkpoint_path=ckpt if os.path.isfile(ckpt) else None,
        tokenizer_dir=tok_dir,
        batch_size=32,
    )
    print(f"extract_sentiment_features: device={ex.device} root={args.root}")
    feats = ex.extract_from_texts(texts)
    for k in (
        "pred_sentiment",
        "prob_positive",
        "prob_negative",
        "prob_neutral",
        "confidence",
        "entropy",
        "s2_score",
    ):
        df[k] = feats[k]

    emb = feats["embedding_pooled"]
    for j in range(emb.shape[1]):
        df[f"emb_p_{j}"] = emb[:, j]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Wrote {len(df)} rows -> {out_path}")
    if not os.path.isfile(ckpt):
        print(
            f"WARNING: checkpoint missing at {ckpt} — model ran with random head weights. "
            "Copy your trained weights from model.py training output."
        )


if __name__ == "__main__":
    main()
