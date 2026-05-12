"""
HPC/SLURM runtime helpers only — no research logic.
Centralizes DataLoader safety, safe checkpoint load, and optional env toggles.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch


def dataloader_kwargs(
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Default: num_workers=0, pin_memory=False (avoids shared-FS worker/pin_memory issues on clusters).
    Override with env FORECAST_DATALOADER_NUM_WORKERS and FORECAST_PIN_MEMORY=1|0.
    """
    if num_workers is None:
        n = os.environ.get("FORECAST_DATALOADER_NUM_WORKERS", "0")
        try:
            num_workers = int(n)
        except ValueError:
            num_workers = 0
    if pin_memory is None:
        pin = os.environ.get("FORECAST_PIN_MEMORY", "0").lower() in ("1", "true", "yes")
        pin_memory = pin and torch.cuda.is_available()
    out: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        out["persistent_workers"] = False
    return out


def safe_load_state_dict(path: str) -> Any:
    """
    Load on CPU first, then caller moves to device — stable on multi-GPU / SLURM.
    PyTorch 2.6+ may require weights_only for some files; state_dicts work with try/fallback.
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)
