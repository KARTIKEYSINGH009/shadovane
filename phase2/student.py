from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

BODY_STYLES: tuple[str, ...] = ("estateback", "fastback", "notchback")
WHEEL_TYPES: tuple[str, ...] = ("WW", "WWC", "WWS")

_BODY_TO_IDX = {b: i for i, b in enumerate(BODY_STYLES)}
_WHEEL_TO_IDX = {w: i for i, w in enumerate(WHEEL_TYPES)}


def encode_categoricals(
    body_styles: str | Sequence[str],
    wheel_types: str | Sequence[str],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one-hot tensors of shape (N, 3) for body_style and wheel_type."""
    single = isinstance(body_styles, str)
    if single:
        body_list = [body_styles]
        wheel_list = [wheel_types] if isinstance(wheel_types, str) else list(wheel_types)
    else:
        body_list = list(body_styles)
        wheel_list = list(wheel_types)

    if len(body_list) != len(wheel_list):
        raise ValueError(f"Length mismatch: {len(body_list)} body_styles vs {len(wheel_list)} wheel_types")

    n = len(body_list)
    body_oh = torch.zeros((n, len(BODY_STYLES)), dtype=dtype, device=device)
    wheel_oh = torch.zeros((n, len(WHEEL_TYPES)), dtype=dtype, device=device)

    for i, (b, w) in enumerate(zip(body_list, wheel_list)):
        if b not in _BODY_TO_IDX:
            raise ValueError(f"Unknown body_style '{b}'. Expected one of {BODY_STYLES}")
        if w not in _WHEEL_TO_IDX:
            raise ValueError(f"Unknown wheel_type '{w}'. Expected one of {WHEEL_TYPES}")
        body_oh[i, _BODY_TO_IDX[b]] = 1.0
        wheel_oh[i, _WHEEL_TO_IDX[w]] = 1.0

    if single:
        return body_oh.squeeze(0), wheel_oh.squeeze(0)
    return body_oh, wheel_oh


class StudentSurrogate(nn.Module):
    """Smooth, differentiable MLP surrogate distilled from the AeroSurrogate ensemble."""

    def __init__(self, in_dim: int = 29, hidden_dim: int = 128, tail_dim: int = 64) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.tail_dim = tail_dim

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.act = nn.SiLU()
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, tail_dim),
            nn.SiLU(),
            nn.Linear(tail_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.res_block(h))
        return self.head(h).squeeze(-1)

    def predict_cd(
        self,
        norm23: torch.Tensor,
        body_onehot: torch.Tensor,
        wheel_onehot: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([norm23, body_onehot, wheel_onehot], dim=-1)
        return self.forward(x)

    def freeze(self) -> "StudentSurrogate":
        """Freeze parameters and set eval mode for use inside cVAE loss."""
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self


def save_student(
    path: str | Path,
    model: StudentSurrogate,
    mins: np.ndarray | Sequence[float],
    maxs: np.ndarray | Sequence[float],
    cd_min: float,
    cd_max: float,
    metrics: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "arch": {
            "in_dim": model.in_dim,
            "hidden_dim": model.hidden_dim,
            "tail_dim": model.tail_dim,
        },
        "body_styles": list(BODY_STYLES),
        "wheel_types": list(WHEEL_TYPES),
        "normalization": {
            "mins": np.asarray(mins, dtype=np.float32).tolist(),
            "maxs": np.asarray(maxs, dtype=np.float32).tolist(),
            "cd_min": float(cd_min),
            "cd_max": float(cd_max),
        },
        "metrics": metrics,
    }
    torch.save(checkpoint, path)


def load_student(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    freeze: bool = True,
) -> tuple[StudentSurrogate, dict[str, Any]]:
    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    arch = checkpoint["arch"]
    model = StudentSurrogate(
        in_dim=arch["in_dim"],
        hidden_dim=arch["hidden_dim"],
        tail_dim=arch["tail_dim"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    if freeze:
        model.freeze()
    else:
        model.eval()
    return model, checkpoint
