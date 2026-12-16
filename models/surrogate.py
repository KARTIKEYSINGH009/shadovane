"""Frozen AeroSurrogate wrapper for Shadovane.

Loads the *trained* AeroSurrogate joint MLP (Cd, Cl, frontal area) as a
differentiable PyTorch module. The weights are copied verbatim from the
deployed ONNX model (see ``extract_onnx_weights.py``) — the surrogate is
NEVER retrained here; it is loaded frozen and used only as a judge inside
the cVAE loss.

Why a PyTorch copy is needed
----------------------------
The deployed surrogate is an ONNX file, and ONNX Runtime cannot
backpropagate. The cVAE's physics-guided loss needs gradients to flow from
the predicted Cd back into the generator, so the exact same trained weights
are re-hosted in the original PyTorch architecture
(``MultiTargetResidualMLP`` from AeroSurrogate's ``export_onnx.py``).

Input contract
--------------
``forward`` takes the **23 raw geometry parameters in raw units**, in the
canonical order of ``config.RAW_GEOMETRY_COLUMNS``. The 12 engineered
features the surrogate was trained on are recomputed here in torch (exact
re-implementation of AeroSurrogate's ``build_features.add_engineered_features``,
same baseline constants), so the whole path raw params -> Cd is
differentiable end to end. Standardization uses the deployed
``scalers.npz`` (35 features, 3 targets).

Verified: PyTorch predictions match ONNX Runtime predictions to ~1e-5 on
validation rows (see ``verify()`` / the smoke-test output).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

import config

# Baseline dimensions (mm) from AeroSurrogate's build_features.py. The 23
# parameters are morphing deltas added to these baselines.
BASE_LENGTH_MM = 4610.0
BASE_WIDTH_MM = 1800.0
BASE_HEIGHT_MM = 1440.0
BASE_WINDSCREEN_MM = 850.0
BASE_REAR_WINDOW_MM = 700.0
BASE_FRONT_BUMPER_MM = 800.0
BASE_TRUNKLID_MM = 450.0
BASE_PILLAR_THICKNESS_MM = 70.0
BASE_MIRROR_AREA_MM2 = 200.0 * 120.0  # 24,000 mm^2

# Column positions inside the 23-dim raw vector (config order).
_I = {name: i for i, name in enumerate(config.RAW_GEOMETRY_COLUMNS)}
LENGTH = _I["a_car_length"]
WIDTH = _I["a_car_width"]
ROOF_H = _I["a_car_roof_height"]
GREENHOUSE = _I["a_car_green_house_angle"]
RAMP = _I["b_ramp_angle"]
DIFFUSOR = _I["b_diffusor_angle"]
TRUNKLID_ANGLE = _I["b_trunklid_angle"]
MIRROR_ROT = _I["c_side_mirrors_rotation"]
REAR_WIN_INC = _I["d_rear_window_inclination"]
WINSCREEN_INC = _I["d_winscreen_inclination"]
WINSCREEN_LEN = _I["d_winscreen_length"]
REAR_WIN_LEN = _I["d_rear_window_length"]
PILLAR = _I["e_a_b_c_pillar_thickness"]
TRUNKLID_CURV = _I["g_trunklid_curvature"]
TRUNKLID_LEN = _I["g_trunklid_length"]
BUMPER_CURV = _I["h_front_bumper_curvature"]
BUMPER_LEN = _I["h_front_bumper_length"]
FENDER = _I["e_fenders_arch_offset"]


# --------------------------------------------------------------------------- #
# Architecture: exact copies of AeroSurrogate's train_baselines.ResidualBlock
# and export_onnx.MultiTargetResidualMLP (parameter names must match the
# ONNX initializers for the state-dict load to work).
# --------------------------------------------------------------------------- #
class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block (SiLU activation)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.norm(x)
        out = self.drop(self.act(self.linear1(out)))
        out = self.linear2(out)
        return residual + out


class MultiTargetResidualMLP(nn.Module):
    """Joint residual MLP predicting [Cd, Cl, frontal_area] in one pass."""

    def __init__(self, in_dim: int = 35, hidden_dim: int = 128, n_blocks: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 3)  # [Cd, Cl, frontal_area]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.blocks(h)
        h = self.out_norm(h)
        return self.head(h)


# --------------------------------------------------------------------------- #
# Engineered features, re-implemented in torch.
# Exact port of AeroSurrogate's build_features.add_engineered_features.
# All operations are differentiable w.r.t. the raw parameters (the only
# non-smooth op is |cos| in the mirror term, and mirror rotation stays in
# [-20, 20] deg where cos > 0, so it is smooth in the data range).
# --------------------------------------------------------------------------- #
def engineered_features(raw23: torch.Tensor) -> torch.Tensor:
    """Compute the 12 engineered features from the 23 raw params.

    Args:
        raw23: (..., 23) tensor of raw geometry params in raw units,
            ordered as config.RAW_GEOMETRY_COLUMNS.
    Returns:
        (..., 12) tensor in ENGINEERED_FEATURE_NAMES order.
    """
    length = raw23[..., LENGTH]
    width = raw23[..., WIDTH]
    roof_h = raw23[..., ROOF_H]
    pillar = raw23[..., PILLAR]
    ws_len = raw23[..., WINSCREEN_LEN]
    rw_len = raw23[..., REAR_WIN_LEN]
    bumper_len = raw23[..., BUMPER_LEN]
    trunk_len = raw23[..., TRUNKLID_LEN]
    fender = raw23[..., FENDER]
    mirror_rot = raw23[..., MIRROR_ROT]
    ramp = raw23[..., RAMP]
    diffusor = raw23[..., DIFFUSOR]
    rw_inc = raw23[..., REAR_WIN_INC]
    trunk_angle = raw23[..., TRUNKLID_ANGLE]

    abs_length = BASE_LENGTH_MM + length
    abs_width = BASE_WIDTH_MM + width
    abs_height = BASE_HEIGHT_MM + roof_h

    slenderness = abs_length / abs_height
    width_to_height = abs_width / abs_height
    frontal_box = (abs_width * abs_height) / 1e6
    effective_frontal = (
        abs_width * abs_height * (1.0 + (pillar / BASE_PILLAR_THICKNESS_MM) * 0.03)
    ) / (BASE_WIDTH_MM * BASE_HEIGHT_MM)
    glazing = ((BASE_WINDSCREEN_MM + ws_len) + (BASE_REAR_WINDOW_MM + rw_len)) / abs_length
    bumper_ratio = (BASE_FRONT_BUMPER_MM + bumper_len) / abs_length
    trunk_ratio = (BASE_TRUNKLID_MM + trunk_len) / abs_length
    wheel_to_body = fender / (abs_width * 0.5)
    wheel_arch_to_height = fender / abs_height
    mirror_area = (
        2.0 * BASE_MIRROR_AREA_MM2 * torch.abs(torch.cos(torch.deg2rad(mirror_rot)))
    ) / (abs_width * abs_height)
    underbody = torch.tan(torch.deg2rad(ramp)) + torch.tan(torch.deg2rad(diffusor))
    boat_tailing = rw_inc + trunk_angle

    return torch.stack(
        [
            slenderness,
            width_to_height,
            frontal_box,
            effective_frontal,
            glazing,
            bumper_ratio,
            trunk_ratio,
            wheel_to_body,
            wheel_arch_to_height,
            mirror_area,
            underbody,
            boat_tailing,
        ],
        dim=-1,
    )


# --------------------------------------------------------------------------- #
# Frozen surrogate
# --------------------------------------------------------------------------- #
class FrozenSurrogate(nn.Module):
    """The trained AeroSurrogate joint MLP, frozen, differentiable.

    Usage:
        surrogate = FrozenSurrogate()          # loads weights + scalers
        cd = surrogate.predict_cd(raw23)       # raw23: (B, 23) raw units
        # gradients flow from cd back into raw23 (and into any generator
        # that produced it) because every op above is a torch op.
    """

    def __init__(
        self,
        weights_path: Path = config.SURROGATE_WEIGHTS_PATH,
        scalers_path: Path = config.SCALERS_PATH,
    ) -> None:
        super().__init__()
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Surrogate weights not found: {weights_path}. "
                "Run: python -m models.extract_onnx_weights"
            )
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        self.network = MultiTargetResidualMLP(in_dim=35, hidden_dim=128, n_blocks=2, dropout=0.0)
        self.network.load_state_dict(state)
        self.network.eval()
        for param in self.network.parameters():
            param.requires_grad_(False)

        scalers = np.load(str(scalers_path))
        self.register_buffer("x_mean", torch.from_numpy(scalers["x_mean"].astype(np.float32)))
        self.register_buffer("x_scale", torch.from_numpy(scalers["x_scale"].astype(np.float32)))
        self.register_buffer("y_mean", torch.from_numpy(scalers["y_mean"].astype(np.float32)))
        self.register_buffer("y_scale", torch.from_numpy(scalers["y_scale"].astype(np.float32)))

    def forward(self, raw23: torch.Tensor) -> torch.Tensor:
        """Predict [Cd, Cl, frontal_area] for raw 23-param designs.

        Args:
            raw23: (B, 23) raw geometry params in raw units.
        Returns:
            (B, 3) predictions in physical units.
        """
        engineered = engineered_features(raw23)
        features35 = torch.cat([raw23, engineered], dim=-1)
        standardized = (features35 - self.x_mean) / self.x_scale
        out_standardized = self.network(standardized)
        return out_standardized * self.y_scale + self.y_mean

    def predict_cd(self, raw23: torch.Tensor) -> torch.Tensor:
        """Predict Cd only. Differentiable w.r.t. raw23."""
        return self.forward(raw23)[:, 0]

    def predict_cd_from_normalized(
        self, norm23: torch.Tensor, mins: torch.Tensor, maxs: torch.Tensor
    ) -> torch.Tensor:
        """Predict Cd from [-1, 1]-normalized params (cVAE space)."""
        raw23 = config.denormalize_params_torch(norm23, mins, maxs)
        return self.predict_cd(raw23)


def load_frozen_surrogate() -> FrozenSurrogate:
    """Build the frozen surrogate (weights extracted from the ONNX model)."""
    return FrozenSurrogate()


def verify(n_rows: int = 20) -> dict[str, float]:
    """Check the PyTorch copy against ONNX Runtime on validation rows.

    Returns {'max_abs_diff', 'mean_abs_diff'} for Cd. Raises if they
    disagree by more than 1e-4.
    """
    import onnxruntime as ort
    import pandas as pd
    import sys

    sys.path.insert(0, str(config.AEROSURROGATE_ROOT))
    from src.features.build_features import add_engineered_features, get_feature_columns

    df = pd.read_parquet(config.DATA_PATH)
    val = df[df["split"] == "val"].reset_index(drop=True).iloc[:n_rows]
    raw = val[list(config.RAW_GEOMETRY_COLUMNS)].to_numpy(dtype=np.float32)
    feat = add_engineered_features(val)
    x35 = feat[list(get_feature_columns())].to_numpy(dtype=np.float32)

    session = ort.InferenceSession(str(config.ONNX_PATH), providers=["CPUExecutionProvider"])
    # NOTE: the ONNX graph expects STANDARDIZED 35 features as input and
    # outputs STANDARDIZED predictions; the caller standardizes in and
    # un-standardizes out (see AeroSurrogate's src/optimize/inverse.py).
    # Compare like for like.
    scalers = np.load(str(config.SCALERS_PATH))
    x35_scaled = ((x35 - scalers["x_mean"]) / scalers["x_scale"]).astype(np.float32)
    onnx_pred = session.run(None, {"geometry_features": x35_scaled})[0][:, 0]
    onnx_pred = onnx_pred * scalers["y_scale"][0] + scalers["y_mean"][0]

    surrogate = load_frozen_surrogate()
    with torch.no_grad():
        torch_pred = surrogate.predict_cd(torch.from_numpy(raw)).numpy()

    diff = np.abs(torch_pred - onnx_pred)
    print(f"Rows checked: {len(val)}")
    print(f"ONNX Cd (first 5):  {np.round(onnx_pred[:5], 5)}")
    print(f"torch Cd (first 5): {np.round(torch_pred[:5], 5)}")
    print(f"max |torch - onnx| Cd: {diff.max():.2e}")
    print(f"mean |torch - onnx| Cd: {diff.mean():.2e}")
    assert diff.max() < 1e-4, f"PyTorch copy disagrees with ONNX: max diff {diff.max()}"
    print("PASS: PyTorch surrogate matches the deployed ONNX model.")
    return {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}


if __name__ == "__main__":
    verify()
