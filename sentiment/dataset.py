"""Torch Dataset for marked headlines (entity-aware or plain headline ablation)."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


class MarkedHeadlineDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 64,
    ):
        self.texts = texts
        self.tok = tokenizer
        self.max_len = max_length
        special = tokenizer.special_tokens_map.get("additional_special_tokens", []) or []
        ids = tokenizer.convert_tokens_to_ids(special) if special else []
        self.start_id = self.end_id = None
        for t, tid in zip(special, ids):
            if t == "[TARGET]":
                self.start_id = tid
            elif t == "[/TARGET]":
                self.end_id = tid

    def __len__(self) -> int:
        return len(self.texts)

    def _entity_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(len(input_ids), dtype=torch.float)
        if self.start_id is None or self.end_id is None:
            mask[0] = 1.0
            return mask
        in_ent = False
        for i, tid in enumerate(input_ids.tolist()):
            if tid == self.start_id:
                in_ent = True
                continue
            if tid == self.end_id:
                in_ent = False
                continue
            if in_ent:
                mask[i] = 1.0
        if mask.sum() == 0:
            mask[0] = 1.0
        return mask

    def __getitem__(self, idx: int) -> dict:
        enc = self.tok(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attn = enc["attention_mask"].squeeze(0)
        return {
            "input_ids": input_ids,
            "attention_mask": attn,
            "entity_mask": self._entity_mask(input_ids),
        }
