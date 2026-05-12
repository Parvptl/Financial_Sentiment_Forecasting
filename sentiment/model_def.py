"""Entity-aware DeBERTa sentiment backbone (frozen feature extractor for forecasting)."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class EntityAwarePooling(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.Tanh(), nn.Dropout(dropout)
        )

    def forward(self, h: torch.Tensor, emask: torch.Tensor) -> torch.Tensor:
        cls = h[:, 0, :]
        em = emask.unsqueeze(-1)
        ent = (h * em).sum(1) / em.sum(1).clamp(min=1.0)
        return self.proj(torch.cat([cls, ent], dim=-1))


class EntitySentimentModel(nn.Module):
    """Same architecture as model.py — load state_dict from your trained checkpoint."""

    def __init__(
        self,
        model_path: str,
        num_labels: int = 3,
        dropout: float = 0.1,
        entity_pool: bool = True,
    ):
        super().__init__()
        self.entity_pool = entity_pool
        _local = os.environ.get("TRANSFORMERS_OFFLINE", "") == "1"
        self.config = AutoConfig.from_pretrained(
            model_path, local_files_only=_local
        )
        self.transformer = AutoModel.from_pretrained(
            model_path, local_files_only=_local
        )
        h = self.config.hidden_size
        if entity_pool:
            self.pooler = EntityAwarePooling(h, dropout)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(h, h // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(h // 2, num_labels),
        )
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def resize_token_embeddings(self, n: int) -> None:
        self.transformer.resize_token_embeddings(n)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        entity_mask: torch.Tensor | None = None,
        return_embedding: bool = False,
    ) -> dict:
        h = self.transformer(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        if self.entity_pool and entity_mask is not None:
            pooled = self.pooler(h, entity_mask)
        else:
            pooled = h[:, 0, :]
        logits = self.classifier(pooled)
        out: dict = {"logits": logits}
        if return_embedding:
            out["embedding"] = pooled
            out["cls"] = h[:, 0, :]
        return out
