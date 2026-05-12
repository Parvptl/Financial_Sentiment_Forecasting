"""Small MLP on tabular features (+ optional frozen embedding concat)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from forecasting.runtime_env import dataloader_kwargs


@dataclass
class MLPConfig:
    hidden: Tuple[int, ...] = (512, 256)
    dropout: float = 0.2
    lr: float = 1e-3
    epochs: int = 40
    batch_size: int = 256
    weight_decay: float = 1e-4
    task: str = "regression"  # or classification


class _MLP(nn.Module):
    def __init__(self, dim: int, hidden: Tuple[int, ...], out: int, dropout: float):
        super().__init__()
        layers = []
        d = dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchMLPWrapper:
    def __init__(self, cfg: MLPConfig, in_dim: int, out_dim: int = 1):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _MLP(in_dim, cfg.hidden, out_dim, cfg.dropout).to(self.device)
        self.model.float()
        self.out_dim = out_dim

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        cfg = self.cfg
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        y_t = torch.from_numpy(y.astype(np.float32)).to(self.device)
        if cfg.task == "classification" and y_t.ndim == 1:
            y_t = y_t.long()
        Xv_t = torch.from_numpy(X_val.astype(np.float32)).to(self.device)
        yv_t = torch.from_numpy(y_val.astype(np.float32)).to(self.device)
        if cfg.task == "classification" and yv_t.ndim == 1:
            yv_t = yv_t.long()

        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            **dataloader_kwargs(),
        )
        opt = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

        best_state = None
        best = float("inf")
        for _ in range(cfg.epochs):
            self.model.train()
            for xb, yb in loader:
                opt.zero_grad()
                out = self.model(xb)
                if cfg.task == "regression":
                    loss = nn.functional.mse_loss(out.squeeze(-1), yb)
                else:
                    loss = nn.functional.cross_entropy(out, yb)
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                vo = self.model(Xv_t)
                if cfg.task == "regression":
                    vloss = nn.functional.mse_loss(
                        vo.squeeze(-1), yv_t.float()
                    ).item()
                else:
                    vloss = nn.functional.cross_entropy(vo, yv_t.long()).item()
            if vloss < best:
                best = vloss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state:
            self.model.load_state_dict(best_state)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(X.astype(np.float32)).to(self.device)
            o = self.model(xt)
            if self.cfg.task == "regression":
                return o.squeeze(-1).cpu().numpy()
            return o.argmax(dim=-1).cpu().numpy()
