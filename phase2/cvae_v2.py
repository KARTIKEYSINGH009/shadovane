from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def assemble_full_23(hardpoints_norm, aero_norm, hardpoint_idx, aero_idx):
    batch_size = aero_norm.shape[0]
    full = torch.zeros((batch_size, 23), dtype=aero_norm.dtype, device=aero_norm.device)
    hp_idx = torch.as_tensor(hardpoint_idx, dtype=torch.long, device=aero_norm.device)
    ae_idx = torch.as_tensor(aero_idx, dtype=torch.long, device=aero_norm.device)
    full = full.index_copy(1, hp_idx, hardpoints_norm)
    full = full.index_copy(1, ae_idx, aero_norm)
    return full


def normalize_cd(cd, cd_min: float, cd_max: float):
    span = max(cd_max - cd_min, 1e-8)
    return 2.0 * (cd - cd_min) / span - 1.0


def kl_beta_schedule(epoch: int, warmup_epochs: int = 40, beta_max: float = 0.05) -> float:
    if warmup_epochs <= 0:
        return beta_max
    return beta_max * min(1.0, float(epoch) / float(warmup_epochs))


class ConditionalVAEv2(nn.Module):
    """Conditional VAE generating 15 normalized aero params in [-1, 1].
    Collapse fixes: hidden 96 latent 6 (less memorization), dropout 0.15,
    beta warmup 0 -> 0.05 over 40 epochs, free bits 0.25 nats/dim."""

    def __init__(self, aero_dim=15, cond_dim=15, latent_dim=6, hidden_dim=96, dropout=0.15):
        super().__init__()
        self.aero_dim = aero_dim
        self.cond_dim = cond_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.encoder = nn.Sequential(
            nn.Linear(aero_dim + cond_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, aero_dim), nn.Tanh(),
        )

    def encode(self, x_aero, cond):
        h = self.encoder(torch.cat([x_aero, cond], dim=-1))
        return self.fc_mu(h), torch.clamp(self.fc_logvar(h), min=-6.0, max=2.0)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z, cond):
        return self.decoder(torch.cat([z, cond], dim=-1))

    def forward(self, x_aero, cond):
        mu, logvar = self.encode(x_aero, cond)
        return self.decode(self.reparameterize(mu, logvar), cond), mu, logvar

    @torch.no_grad()
    def sample(self, cond, n_samples, generator=None):
        self.eval()
        if cond.ndim == 1:
            cond = cond.unsqueeze(0)
        cond_rep = cond.expand(n_samples, -1)
        z = torch.randn((n_samples, self.latent_dim), dtype=cond.dtype, device=cond.device, generator=generator)
        return self.decode(z, cond_rep)


def cvae_v2_loss(x_aero, x_recon, mu, logvar, student_cd, target_cd, beta, lambda_aero=500.0, free_bits=0.25):
    recon = F.mse_loss(x_recon, x_aero)
    kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean(dim=0)
    kl_raw = kl_per_dim.sum()
    kl_penalized = torch.clamp(kl_per_dim, min=free_bits).sum()
    aero = F.mse_loss(student_cd, target_cd)
    total = recon + beta * kl_penalized + lambda_aero * aero
    return {"total": total, "recon": recon, "kl_raw": kl_raw, "kl_penalized": kl_penalized, "aero": aero}


def save_cvae(path, model, train_hp_mean_norm, normalization, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "state_dict": model.state_dict(),
        "arch": {"aero_dim": model.aero_dim, "cond_dim": model.cond_dim, "latent_dim": model.latent_dim,
                 "hidden_dim": model.hidden_dim, "dropout": model.dropout},
        "train_hp_mean_norm": np.asarray(train_hp_mean_norm, dtype=np.float32).tolist(),
        "normalization": normalization, "metrics": metrics,
    }
    torch.save(ckpt, path)


def load_cvae(path, map_location="cpu"):
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    arch = ckpt["arch"]
    model = ConditionalVAEv2(aero_dim=arch["aero_dim"], cond_dim=arch["cond_dim"], latent_dim=arch["latent_dim"],
                             hidden_dim=arch["hidden_dim"], dropout=arch["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
