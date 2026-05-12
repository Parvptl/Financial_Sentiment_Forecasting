"""
Frozen DeBERTa sentiment module: probabilities, confidence, entropy, s2_score, embeddings.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from forecasting.runtime_env import dataloader_kwargs, safe_load_state_dict

from .constants import ID2LABEL, LABEL2ID
from .model_def import EntitySentimentModel


def entropy_from_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy (nats) per row; high = uncertain."""
    p = np.clip(probs, eps, 1.0)
    return -(p * np.log(p)).sum(axis=1)


class SentimentFeatureExtractor:
    def __init__(
        self,
        model_id: str,
        checkpoint_path: Optional[str],
        tokenizer_dir: Optional[str],
        device: Optional[torch.device] = None,
        max_length: int = 64,
        batch_size: int = 32,
        num_workers: int = 0,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.max_length = max_length
        self.batch_size = batch_size
        self.num_workers = num_workers

        tok_src = tokenizer_dir or model_id
        _local_only = os.environ.get("TRANSFORMERS_OFFLINE", "") == "1"
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_src, local_files_only=_local_only
        )
        if "[TARGET]" not in (self.tokenizer.special_tokens_map.get("additional_special_tokens") or []):
            self.tokenizer.add_special_tokens(
                {"additional_special_tokens": ["[TARGET]", "[/TARGET]"]}
            )

        self.model = EntitySentimentModel(
            model_id, num_labels=3, dropout=0.1, entity_pool=True
        )
        self.model.resize_token_embeddings(len(self.tokenizer))
        if checkpoint_path:
            state = safe_load_state_dict(checkpoint_path)
            self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.model.float()
        self.model.eval()

    @torch.no_grad()
    def extract_from_texts(self, texts: List[str]) -> Dict[str, np.ndarray]:
        from .dataset import MarkedHeadlineDataset

        ds = MarkedHeadlineDataset(texts, self.tokenizer, self.max_length)
        loader = DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            **dataloader_kwargs(num_workers=self.num_workers),
        )

        all_logits, all_emb, all_cls = [], [], []
        for batch in tqdm(loader, desc="Sentiment encode"):
            ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            emask = batch["entity_mask"].to(self.device)
            out = self.model(
                ids, mask, emask, return_embedding=True
            )
            all_logits.append(out["logits"].float().cpu().numpy())
            all_emb.append(out["embedding"].float().cpu().numpy())
            all_cls.append(out["cls"].float().cpu().numpy())

        logits = np.concatenate(all_logits, axis=0)
        probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()
        pred = probs.argmax(axis=1)
        pos_i = LABEL2ID["positive"]
        neg_i = LABEL2ID["negative"]
        neu_i = LABEL2ID["neutral"]

        return {
            "pred_sentiment_id": pred,
            "pred_sentiment": np.array([ID2LABEL[int(i)] for i in pred]),
            "prob_positive": probs[:, pos_i],
            "prob_negative": probs[:, neg_i],
            "prob_neutral": probs[:, neu_i],
            "confidence": probs.max(axis=1),
            "entropy": entropy_from_probs(probs),
            "s2_score": probs[:, pos_i] - probs[:, neg_i],
            "embedding_pooled": np.concatenate(all_emb, axis=0),
            "embedding_cls": np.concatenate(all_cls, axis=0),
        }
