"""Named feature groups for ablations (research experiments)."""

from __future__ import annotations

from typing import Dict, List


def sentiment_core_cols() -> List[str]:
    return [
        "prob_positive",
        "prob_negative",
        "prob_neutral",
        "confidence",
        "entropy",
        "s2_score",
    ]


def market_cols_static() -> List[str]:
    return [
        "csv_same_day_return",
        "yf_prev_day_return",
        "mkt_ret_same_day",
        "mom_10d",
    ]


def market_cols_dynamic(all_columns: List[str]) -> List[str]:
    ac = [str(x) for x in all_columns]
    out = [c for c in ac if c.startswith("roll_vol_")]
    out += [c for c in ac if c.startswith("roll_mean_logret_")]
    return sorted(set(out))


def temporal_cols_from_df(columns: List[str]) -> List[str]:
    c = [str(x) for x in columns]
    out = [
        x
        for x in c
        if x.startswith("roll3_")
        or x.startswith("roll5_")
        or x.startswith("prior_5d")
        or x.startswith("news_count_prior")
    ]
    return sorted(set(out))


def embedding_cols_from_df(columns: List[str], prefix: str = "emb_p_") -> List[str]:
    return sorted([x for x in columns if str(x).startswith(prefix)])


ABLATION_PRESETS: Dict[str, str] = {
    "sentiment_only": "probs + confidence + entropy + s2",
    "sentiment_confidence": "same features; use confidence sample weights in train",
    "sentiment_embeddings": "core + PCA embeddings",
    "sentiment_temporal": "core + rolling entity aggregates",
    "full": "core + market + temporal + embeddings",
}


def build_feature_list(preset: str, df_columns: List[str]) -> List[str]:
    cols = set(str(x) for x in df_columns)
    core = [c for c in sentiment_core_cols() if c in cols]
    mkt = [c for c in market_cols_static() if c in cols]
    mkt += market_cols_dynamic(list(cols))
    temp = temporal_cols_from_df(list(cols))
    emb = embedding_cols_from_df(list(cols))

    if preset == "sentiment_only":
        return core
    if preset == "sentiment_confidence":
        return core
    if preset == "sentiment_embeddings":
        return core + emb
    if preset == "sentiment_temporal":
        return core + temp
    if preset == "full":
        return core + mkt + temp + emb
    raise ValueError(f"Unknown preset {preset}")
