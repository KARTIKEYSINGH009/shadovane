"""Conditional VAE for Shadovane (Phase 1: tabular only, no 3D meshes).

The generator does NOT produce raw 3D meshes. It produces the 15 free aero
parameters (in [-1, 1] normalized space) conditioned on:

    c = [target Cd, hardpoints (8)]      (conditioning vector, dim 9)

Encoder:  q(z | a, c)   a = 15 aero params, z = 8-dim latent
Decoder:  p(a_hat | z, c)

Both are 3-layer MLPs with hidden dim 256 (per the Gemini blueprint).

Physics-guided loss (the key idea of the blueprint):
    L = ||a_hat - a||^2                      reconstruction
      + beta * KL(q(z|a,c) || N(0, I))       latent regularizer
      + lambda_aero * ||f_surrogate(a_hat, h) - Cd_target||^2
                                               differentiable AeroSurrogate
                                               term: the frozen surrogate
                                               judges the generated body,
                                               and gradients flow back
                                               through it into the decoder.

The surrogate term needs the FULL 23-param vector, so the decoder output
(15 aero params) is combined with the fixed hardpoints (8) into the
23-dim raw vector (in config.RAW_GEOMETRY_COLUMNS order) before being
passed to the frozen surrogate. Everything is torch ops, so the loss is
differentiable end to end.
"""

from __future__ import annotations

import torch
from torch import nn

import config


def _mlp(in_dim: int, hidden_dim: int, n_layers: int, out_dim: int, final_tanh: bool = False) -> nn.Sequential:
    """Plain ReLU MLP: Linear -> ReLU repeated, then a final Linear."""
    layers: list[nn.Module] = []
    dim = in_dim
    for _ in range(n_layers):
        layers.append(nn.Linear(dim, hidden_dim))
        layers.append(nn.ReLU())
        dim = hidden_dim
    layers.append(nn.Linear(dim, out_dim))
    if final_tanh:
        layers.append(nn.Tanh())  # keep generated params inside [-1, 1]
    return nn.Sequential(*layers)


class ConditionalVAE(nn.Module):
    """cVAE over the 15 free aero parameters, conditioned on Cd + hardpoints."""

    def __init__(
        self,
        n_aero: int = config.N_AERO,            # 15
        n_hardpoints: int = config.N_HARDPOINTS,  # 8
        latent_dim: int = config.LATENT_DIM,    # 8
        hidden_dim: int = config.HIDDEN_DIM,    # 256
        n_layers: int = config.N_LAYERS,        # 3
    ) -> None:
        super().__init__()
        self.n_aero = n_aero
        self.n_hardpoints = n_hardpoints
        self.latent_dim = latent_dim
        # Conditioning vector: [target Cd (1, normalized), hardpoints (8, normalized)]
        self.cond_dim = 1 + n_hardpoints  # 9

        self.encoder = _mlp(n_aero + self.cond_dim, hidden_dim, n_layers, 2 * latent_dim)
        self.decoder = _mlp(latent_dim + self.cond_dim, hidden_dim, n_layers, n_aero, final_tanh=True)

    # -- core ops ---------------------------------------------------------- #
    def encode(self, aero: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, logvar) of q(z | a, c)."""
        hidden = self.encoder(torch.cat([aero, cond], dim=-1))
        mu, logvar = hidden.chunk(2, dim=-1)
        return mu, logvar

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z ~ q(z|a,c) with the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Return generated aero params in [-1, 1] (tanh output)."""
        return self.decoder(torch.cat([z, cond], dim=-1))

    def forward(
        self, aero: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full pass: encode, sample, decode. Returns (a_hat, mu, logvar)."""
        mu, logvar = self.encode(aero, cond)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, cond), mu, logvar

    def sample(self, cond: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """Draw aero params from the prior: z ~ N(0, I), decode with cond."""
        batch = cond.shape[0]
        z = torch.randn(batch, n_samples, self.latent_dim, device=cond.device)
        cond_expanded = cond.unsqueeze(1).expand(-1, n_samples, -1)
        return self.decode(z.reshape(-1, self.latent_dim), cond_expanded.reshape(-1, self.cond_dim)).reshape(
            batch, n_samples, self.n_aero
        )


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def cvae_loss(
    aero: torch.Tensor,
    cond: torch.Tensor,
    hardpoints_norm: torch.Tensor,
    target_cd: torch.Tensor,
    model: ConditionalVAE,
    surrogate,
    param_mins_t: torch.Tensor,
    param_maxs_t: torch.Tensor,
    cd_min: float,
    cd_max: float,
    beta_kl: float = config.BETA_KL,
    lambda_aero: float = config.LAMBDA_AERO,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Physics-guided cVAE loss. Returns (total_loss, component dict).

    Args:
        aero: (B, 15) true aero params, normalized to [-1, 1].
        cond: (B, 9) conditioning vector [Cd_target_norm, hardpoints_norm].
        hardpoints_norm: (B, 8) hardpoints, normalized to [-1, 1].
        target_cd: (B,) target Cd in physical units.
        model: the cVAE.
        surrogate: frozen AeroSurrogate (differentiable).
        param_mins_t / param_maxs_t: (23,) train min/max tensors, for
            denormalizing generated params back to raw units.
        cd_min / cd_max: train Cd range, for un-normalizing the target Cd.
    """
    aero_hat, mu, logvar = model(aero, cond)

    # 1. Reconstruction: generated aero params must match the real ones.
    recon = torch.mean((aero_hat - aero) ** 2)

    # 2. KL to the standard-normal prior.
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

    # 3. Aero term: assemble the full 23-param vector (hardpoints + generated
    #    aero), denormalize to raw units, and ask the frozen surrogate for Cd.
    full_norm = torch.empty(aero.shape[0], config.N_PARAMS, device=aero.device, dtype=aero.dtype)
    full_norm[:, list(config.HARDPOINT_IDX)] = hardpoints_norm
    full_norm[:, list(config.AERO_IDX)] = aero_hat
    raw23 = config.denormalize_params_torch(full_norm, param_mins_t, param_maxs_t)
    pred_cd = surrogate.predict_cd(raw23)
    aero_term = torch.mean((pred_cd - target_cd) ** 2)

    total = recon + beta_kl * kl + lambda_aero * aero_term
    parts = {
        "recon": float(recon.detach()),
        "kl": float(kl.detach()),
        "aero": float(aero_term.detach()),
        "total": float(total.detach()),
    }
    return total, parts
