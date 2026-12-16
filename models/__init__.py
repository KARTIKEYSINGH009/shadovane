"""Shadovane models: conditional VAE + frozen AeroSurrogate wrapper."""

from models.cvae import ConditionalVAE, cvae_loss
from models.surrogate import FrozenSurrogate, MultiTargetResidualMLP, load_frozen_surrogate

__all__ = [
    "ConditionalVAE",
    "cvae_loss",
    "FrozenSurrogate",
    "MultiTargetResidualMLP",
    "load_frozen_surrogate",
]
