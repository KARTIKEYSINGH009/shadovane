"""Shadovane configuration.

Project: Shadovane, an inverse generative aero-body designer.
The user supplies fixed hardpoints (platform dimensions) + a target Cd, and
the cVAE generates the aero-skin parameters that hit that Cd.

CRITICAL CORRECTION (verified on the real DrivAerNet++ data, overrides the
original blueprint, which said 26): the dataset has **23 geometric
parameters, not 26**, and the usable merged set is **4,051 designs with Cd
only (no Cl)**. So the split is **8 hardpoints + 15 free aero params = 23**,
not 8 + 18 = 26. Every number in this project uses 23.

A second honest correction: the 23 parameters are body-shape morphing
deltas around the baseline DrivAer model. The dataset has NO explicit
wheelbase, track-width, or ride-height column (the baseline model fixes
wheelbase at 2785 mm, see BASE_WHEELBASE_MM in AeroSurrogate's
``build_features.py``). The 8 hardpoints below are therefore the closest
available package dimensions: overall length/width, roof height, greenhouse
angle, windscreen/rear-window length (cabin envelope), and front/rear
bumper + trunklid length (front/rear overhang proxies). They are the
dimensions a platform/chassis would fix; everything else is aero skin.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
AEROSURROGATE_ROOT = PROJECT_ROOT.parent / "aerosurrogate"

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
DATA_PATH = AEROSURROGATE_ROOT / "data" / "processed" / "drivaer_merged.parquet"
ONNX_PATH = AEROSURROGATE_ROOT / "models" / "aerosurrogate_joint_mlp.onnx"
SCALERS_PATH = AEROSURROGATE_ROOT / "models" / "scalers.npz"
SURROGATE_WEIGHTS_PATH = PROJECT_ROOT / "models" / "surrogate_mlp.pt"
NORMALIZATION_PATH = PROJECT_ROOT / "models" / "normalization.json"
CVAE_PATH = PROJECT_ROOT / "models" / "cvae.pt"

# --------------------------------------------------------------------------- #
# The 23 raw geometry parameters, in the canonical order used by
# AeroSurrogate's build_features.RAW_GEOMETRY_COLUMNS. The frozen surrogate
# expects its 23 raw inputs in exactly this order.
# --------------------------------------------------------------------------- #
RAW_GEOMETRY_COLUMNS: tuple[str, ...] = (
    "b_ramp_angle",
    "b_diffusor_angle",
    "b_trunklid_angle",
    "c_side_mirrors_rotation",
    "d_rear_window_inclination",
    "d_winscreen_inclination",
    "c_side_mirrors_translate_x",
    "c_side_mirrors_translate_z",
    "d_winscreen_length",
    "d_rear_window_length",
    "e_a_b_c_pillar_thickness",
    "g_trunklid_curvature",
    "g_trunklid_length",
    "h_front_bumper_curvature",
    "h_front_bumper_length",
    "f_door_handles_thickness",
    "f_door_handles_z_position",
    "e_fenders_arch_offset",
    "a_car_length",
    "f_door_handles_x_position",
    "a_car_width",
    "a_car_roof_height",
    "a_car_green_house_angle",
)
N_PARAMS = len(RAW_GEOMETRY_COLUMNS)  # 23

# --------------------------------------------------------------------------- #
# Hardpoint / aero split: 8 + 15 = 23
# --------------------------------------------------------------------------- #
# Hardpoints: package dimensions the platform fixes. The cVAE never changes
# these; the user supplies them and the generator must work around them.
HARDPOINT_COLUMNS: tuple[str, ...] = (
    "a_car_length",              # overall length (platform scale; wheelbase is
                                 # fixed at 2785 mm in the baseline model)
    "a_car_width",               # overall width (track envelope)
    "a_car_roof_height",         # roof height (cabin height)
    "a_car_green_house_angle",   # greenhouse angle (cabin envelope)
    "d_winscreen_length",        # windscreen length (cabin/glazing envelope)
    "d_rear_window_length",      # rear window length (cabin envelope)
    "h_front_bumper_length",     # front bumper length (front overhang proxy)
    "g_trunklid_length",         # trunklid length (rear overhang proxy)
)
N_HARDPOINTS = len(HARDPOINT_COLUMNS)  # 8

# Aero skin: the free variables the cVAE controls.
AERO_COLUMNS: tuple[str, ...] = (
    "b_ramp_angle",              # underbody ramp angle
    "b_diffusor_angle",          # diffuser angle (strongest single Cd signal, r=+0.40)
    "b_trunklid_angle",          # trunklid / deck angle
    "c_side_mirrors_rotation",   # mirror rotation
    "d_rear_window_inclination", # rear window inclination (fastback slope)
    "d_winscreen_inclination",   # windscreen inclination (rake)
    "c_side_mirrors_translate_x",
    "c_side_mirrors_translate_z",
    "e_a_b_c_pillar_thickness",  # A/B/C pillar thickness
    "g_trunklid_curvature",      # trunklid curvature
    "h_front_bumper_curvature",  # front bumper curvature
    "f_door_handles_thickness",
    "f_door_handles_z_position",
    "e_fenders_arch_offset",     # fender arch offset (2nd strongest Cd signal, r=+0.42)
    "f_door_handles_x_position",
)
N_AERO = len(AERO_COLUMNS)  # 15

assert N_HARDPOINTS + N_AERO == N_PARAMS == 23
assert sorted(HARDPOINT_COLUMNS + AERO_COLUMNS) == sorted(RAW_GEOMETRY_COLUMNS)

# Positions of each group inside the 23-dim raw vector.
HARDPOINT_IDX = tuple(RAW_GEOMETRY_COLUMNS.index(c) for c in HARDPOINT_COLUMNS)
AERO_IDX = tuple(RAW_GEOMETRY_COLUMNS.index(c) for c in AERO_COLUMNS)

# --------------------------------------------------------------------------- #
# cVAE hyperparameters (from the Gemini blueprint, corrected to 23 params)
# --------------------------------------------------------------------------- #
LATENT_DIM = 8
HIDDEN_DIM = 256
N_LAYERS = 3               # encoder and decoder MLP depth
EPOCHS = 200               # full training budget (CPU, ~minutes)
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
BETA_KL = 1.0              # weight of the KL term
LAMBDA_AERO = 100.0        # weight of the differentiable-surrogate Cd term
# NOTE on LAMBDA_AERO: reconstruction loss lives on [-1, 1] params (typical
# MSE ~0.05-0.2), while the Cd term is (pred - target)^2 in Cd units (typical
# error ~0.01 -> 1e-4). LAMBDA_AERO=100 brings the two terms to the same
# order of magnitude so the generator is actually punished for missing Cd.
DEFAULT_TARGET_CD = 0.22   # Cd range in the data is 0.20-0.32
N_CANDIDATES = 500         # latent samples drawn per generate.py call
SEED = 42

# --------------------------------------------------------------------------- #
# Normalization helpers: params are scaled to [-1, 1] with the TRAIN-split
# min/max (computed in train_cvae.py, saved to models/normalization.json).
# Cd is scaled the same way for the conditioning vector.
# --------------------------------------------------------------------------- #
def normalize_params(values: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Scale raw parameter values to [-1, 1] using train-split min/max."""
    return 2.0 * (values - mins) / (maxs - mins) - 1.0


def denormalize_params(values: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Inverse of normalize_params: [-1, 1] back to raw units."""
    return (values + 1.0) / 2.0 * (maxs - mins) + mins


def normalize_params_torch(values: torch.Tensor, mins: torch.Tensor, maxs: torch.Tensor) -> torch.Tensor:
    """Torch version of normalize_params (differentiable)."""
    return 2.0 * (values - mins) / (maxs - mins) - 1.0


def denormalize_params_torch(values: torch.Tensor, mins: torch.Tensor, maxs: torch.Tensor) -> torch.Tensor:
    """Torch version of denormalize_params (differentiable)."""
    return (values + 1.0) / 2.0 * (maxs - mins) + mins


def save_normalization(mins: np.ndarray, maxs: np.ndarray, cd_min: float, cd_max: float) -> None:
    """Persist train-split normalization bounds for generate.py."""
    NORMALIZATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "param_min": {c: float(v) for c, v in zip(RAW_GEOMETRY_COLUMNS, mins)},
        "param_max": {c: float(v) for c, v in zip(RAW_GEOMETRY_COLUMNS, maxs)},
        "cd_min": float(cd_min),
        "cd_max": float(cd_max),
    }
    NORMALIZATION_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_normalization() -> tuple[np.ndarray, np.ndarray, float, float]:
    """Load train-split normalization bounds saved by train_cvae.py."""
    payload = json.loads(NORMALIZATION_PATH.read_text(encoding="utf-8"))
    mins = np.array([payload["param_min"][c] for c in RAW_GEOMETRY_COLUMNS], dtype=np.float64)
    maxs = np.array([payload["param_max"][c] for c in RAW_GEOMETRY_COLUMNS], dtype=np.float64)
    return mins, maxs, float(payload["cd_min"]), float(payload["cd_max"])
