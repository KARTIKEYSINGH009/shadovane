"""Dataset loader for real DrivAerNet++ CSV and calibrated offline synthetic surrogate mode.

Honesty rule:
- If a real DrivAerNet++ CSV is provided, runtime_mode is "REAL_DRIVAERNET_CSV".
- Otherwise, a deterministic 4,051-design calibrated synthetic dataset is generated so the full
  pipeline (ensemble, student, cVAE, DatumDual, MarginForge, ProofBound, STL, API) runs locally
  with zero external downloads, explicitly flagged as "CALIBRATED_SYNTHETIC_LOCAL".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import (
    AERO_PARAM_NAMES,
    AERO_PARAM_SPECS,
    BODY_STYLES,
    HARDPOINT_NAMES,
    HARDPOINT_SPECS,
    REAL_AERO_PARAM_NAMES,
    WHEEL_TYPES,
)


@dataclass
class DatasetBundle:
    runtime_mode: str  # "REAL_DRIVAERNET_CSV" or "CALIBRATED_SYNTHETIC_LOCAL"
    source_note: str
    X_train: np.ndarray  # (N_train, 29) = 8 hardpoints + 15 aero + 3 body one-hot + 3 wheel one-hot
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    param_means: np.ndarray  # (23,)
    param_stds: np.ndarray   # (23,)
    hardpoint_names: List[str]
    aero_names: List[str]
    param_mins: np.ndarray | None = None
    param_maxs: np.ndarray | None = None

    @property
    def param_names(self) -> List[str]:
        return list(self.hardpoint_names) + list(self.aero_names)


def encode_categoricals(body: str, wheel: str) -> np.ndarray:
    if body not in BODY_STYLES:
        raise ValueError(f"Unknown body style {body!r}; expected one of {BODY_STYLES}")
    if wheel not in WHEEL_TYPES:
        raise ValueError(f"Unknown wheel type {wheel!r}; expected one of {WHEEL_TYPES}")
    b = np.array([1.0 if body == s else 0.0 for s in BODY_STYLES], dtype=np.float64)
    w = np.array([1.0 if wheel == t else 0.0 for t in WHEEL_TYPES], dtype=np.float64)
    return np.concatenate([b, w])


def build_feature_vector(
    hardpoints_norm: np.ndarray,
    aero_norm: np.ndarray,
    body: str,
    wheel: str,
) -> np.ndarray:
    cat = encode_categoricals(body, wheel)
    return np.concatenate([hardpoints_norm, aero_norm, cat]).astype(np.float64)


def physical_to_norm(values: Dict[str, float], names: List[str], means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    arr = np.array([float(values[n]) for n in names], dtype=np.float64)
    return (arr - means) / np.maximum(stds, 1e-8)


def norm_to_physical(arr_norm: np.ndarray, names: List[str], means: np.ndarray, stds: np.ndarray) -> Dict[str, float]:
    vals = arr_norm * stds + means
    return {n: float(v) for n, v in zip(names, vals)}


_HARDPOINT_WEIGHTS = np.array(
    [
        -0.0044,  # a_car_length: longer fineness lowers drag
        +0.0072,  # a_car_width: wider frontal area increases drag
        +0.0098,  # a_car_roof_height: taller roof raises wake & frontal area
        -0.0038,  # a_car_green_house_angle: stronger tumblehome narrows wake
        -0.0025,  # d_winscreen_length: smoother raked glass lowers A-pillar drag
        -0.0054,  # d_rear_window_length: gentler fastback transition reduces base drag
        -0.0029,  # h_front_bumper_length: smoother nose pressure recovery
        -0.0021,  # g_trunklid_length: longer rear deck improves wake closure
    ],
    dtype=np.float64,
)

_AERO_LINEAR = np.array(
    [
        -0.0028,  # hood_slope
        -0.0035,  # windscreen_rake
        -0.0031,  # roof_camber
        -0.0064,  # rear_slant_angle
        -0.0048,  # rear_deck_drop
        -0.0056,  # diffuser_angle
        -0.0026,  # front_splitter_ext
        +0.0051,  # ride_height
        -0.0032,  # side_skirt_drop
        -0.0062,  # boat_tail_taper
        -0.0039,  # c_pillar_taper
        +0.0034,  # front_arch_gap
        +0.0031,  # rear_arch_gap
        +0.0058,  # cooling_aperture
        -0.0018,  # spoiler_lip
    ],
    dtype=np.float64,
)

_AERO_QUAD_CENTER = np.array(
    [0.8, 0.9, 0.7, 1.05, 0.85, 0.95, 0.75, -0.95, 0.8, 1.1, 0.85, -0.9, -0.85, -1.05, 0.45],
    dtype=np.float64,
)


def calibrated_cd_oracle(
    h_norm: np.ndarray,
    a_norm: np.ndarray,
    body_idx: np.ndarray,
    wheel_idx: np.ndarray,
) -> np.ndarray:
    """Deterministic smooth + nonlinear-cliff proxy calibrated so fastback WWC floor lands ~0.2055."""
    base = 0.2385
    body_add = np.array([0.0290, 0.0, 0.0112], dtype=np.float64)[body_idx]
    wheel_add = np.array([0.0106, 0.0, 0.0053], dtype=np.float64)[wheel_idx]

    h_term = h_norm @ _HARDPOINT_WEIGHTS + 0.0010 * (h_norm[:, 2] ** 2) + 0.0008 * (h_norm[:, 1] ** 2)

    diff = a_norm - _AERO_QUAD_CENTER
    aero_quad = 0.0033 * np.sum(diff ** 2, axis=1)
    zero_quad = 0.0033 * float(np.sum(_AERO_QUAD_CENTER ** 2))
    aero_term = (aero_quad - zero_quad) * 0.60 + 0.42 * (a_norm @ _AERO_LINEAR)

    # Nonlinear separation cliffs near extreme aero corners
    interaction = (
        0.0038 * np.maximum(0.0, a_norm[:, 3] - 1.08) ** 2  # rear slant separation cliff
        + 0.0040 * np.maximum(0.0, a_norm[:, 5] - 1.05) ** 2  # diffuser stall cliff
        + 0.0034 * np.maximum(0.0, -a_norm[:, 7] - 1.05) ** 2  # underbody ground-choke cliff
        + 0.0018 * h_norm[:, 2] * np.maximum(0.0, a_norm[:, 3])
        + 0.0014 * a_norm[:, 13] * np.maximum(0.0, a_norm[:, 6])
    )

    raw_cd = base + body_add + wheel_add + h_term + aero_term + interaction
    floor_soft = 0.2022 + 0.0055 * np.maximum(0.0, h_norm[:, 2]) + 0.0035 * np.maximum(0.0, h_norm[:, 1])
    cd = floor_soft + np.log1p(np.exp((raw_cd - floor_soft) / 0.0060)) * 0.0060
    return cd


def generate_calibrated_synthetic_dataset(
    n_samples: int = 4051,
    seed: int = 42,
) -> DatasetBundle:
    """Generates a deterministic 4,051-design 23-parameter dataset calibrated to DrivAerNet++ statistics."""
    rng = np.random.default_rng(seed)

    h_norm = np.clip(rng.normal(0.0, 1.0, size=(n_samples, 8)), -2.6, 2.6)
    a_norm = np.clip(rng.normal(0.0, 1.0, size=(n_samples, 15)), -2.6, 2.6)
    a_norm[:, 3] = np.clip(0.85 * a_norm[:, 3] - 0.30 * h_norm[:, 5], -2.6, 2.6)
    a_norm[:, 7] = np.clip(0.90 * a_norm[:, 7] + 0.20 * h_norm[:, 2], -2.6, 2.6)

    body_idx = rng.choice(3, size=n_samples, p=[0.28, 0.44, 0.28])
    wheel_idx = rng.choice(3, size=n_samples, p=[0.28, 0.44, 0.28])

    body_oh = np.eye(3, dtype=np.float64)[body_idx]
    wheel_oh = np.eye(3, dtype=np.float64)[wheel_idx]

    X = np.hstack([h_norm, a_norm, body_oh, wheel_oh])
    y_clean = calibrated_cd_oracle(h_norm, a_norm, body_idx, wheel_idx)
    y = y_clean + rng.normal(0.0, 0.0050, size=n_samples)

    perm = rng.permutation(n_samples)
    n_val = 555 if n_samples >= 4051 else max(60, int(0.14 * n_samples))
    n_test = 559 if n_samples >= 4051 else max(60, int(0.14 * n_samples))
    n_train = n_samples - n_val - n_test

    idx_tr = perm[:n_train]
    idx_va = perm[n_train : n_train + n_val]
    idx_te = perm[n_train + n_val :]

    param_means = np.array([s.mean for s in (*HARDPOINT_SPECS, *AERO_PARAM_SPECS)], dtype=np.float64)
    param_stds = np.array([s.std for s in (*HARDPOINT_SPECS, *AERO_PARAM_SPECS)], dtype=np.float64)

    return DatasetBundle(
        runtime_mode="CALIBRATED_SYNTHETIC_LOCAL",
        source_note=(
            "Calibrated 4,051-design synthetic 23-parameter dataset anchored to DrivAerNet++ "
            "dimensions and Phase 2 / trust-region calibration targets. Not real CFD data."
        ),
        X_train=X[idx_tr],
        y_train=y[idx_tr],
        X_val=X[idx_va],
        y_val=y[idx_va],
        X_test=X[idx_te],
        y_test=y[idx_te],
        param_means=param_means,
        param_stds=param_stds,
        hardpoint_names=list(HARDPOINT_NAMES),
        aero_names=list(AERO_PARAM_NAMES),
        param_mins=np.array([s.min_val for s in (*HARDPOINT_SPECS, *AERO_PARAM_SPECS)], dtype=np.float64),
        param_maxs=np.array([s.max_val for s in (*HARDPOINT_SPECS, *AERO_PARAM_SPECS)], dtype=np.float64),
    )


def load_real_drivaernet_csv(
    csv_path: str | Path,
    cd_col: str = "Cd",
    body_col: str = "body_style",
    wheel_col: str = "wheel_type",
    seed: int = 42,
) -> DatasetBundle:
    """Loads Kartikey's local DrivAerNet++ 23-parameter CSV (4,051 usable designs)."""
    df = pd.read_csv(csv_path).dropna().reset_index(drop=True)
    # Real Kartikey CSV schema adaptation (2026-12-29): average_cd, wheel in design_id,
    # frontal_area_m2 is metadata, split column is authoritative.
    if cd_col not in df.columns and "average_cd" in df.columns:
        cd_col = "average_cd"
    if wheel_col not in df.columns and "design_id" in df.columns:
        df[wheel_col] = df["design_id"].astype(str).str.split("_").str[2]
    missing_h = [c for c in HARDPOINT_NAMES if c not in df.columns]
    if missing_h:
        raise ValueError(f"CSV missing required hardpoint columns: {missing_h}")
    canonical_aero = list(REAL_AERO_PARAM_NAMES)
    if all(c in df.columns for c in canonical_aero):
        aero_cols = canonical_aero
    else:
        excluded = set(HARDPOINT_NAMES) | {cd_col, body_col, wheel_col, "design_id", "id", "Design", "split", "frontal_area_m2"}
        aero_cols = [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    if len(aero_cols) != 15:
        raise ValueError(f"Expected 15 numeric aero parameter columns, found {len(aero_cols)}: {aero_cols}")

    all_cols = list(HARDPOINT_NAMES) + aero_cols
    raw_num = df[all_cols].to_numpy(dtype=np.float64)
    y = df[cd_col].to_numpy(dtype=np.float64)

    if "split" in df.columns and set(df["split"].astype(str)) >= {"train", "val", "test"}:
        idx_tr = np.where(df["split"].to_numpy() == "train")[0]
        idx_va = np.where(df["split"].to_numpy() == "val")[0]
        idx_te = np.where(df["split"].to_numpy() == "test")[0]
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(df))
        n_val = int(round(len(df) * 0.137)); n_test = int(round(len(df) * 0.138)); n_train = len(df) - n_val - n_test
        idx_tr, idx_va, idx_te = perm[:n_train], perm[n_train:n_train+n_val], perm[n_train+n_val:]

    # Train-only normalization statistics: val/test must not leak into scaling.
    means = raw_num[idx_tr].mean(axis=0)
    stds = np.maximum(raw_num[idx_tr].std(axis=0), 1e-8)
    mins = raw_num[idx_tr].min(axis=0)
    maxs = raw_num[idx_tr].max(axis=0)
    num_norm = (raw_num - means) / stds

    body_oh = np.zeros((len(df), 3), dtype=np.float64)
    for i, b in enumerate(df[body_col].astype(str).str.lower()):
        for j, name in enumerate(BODY_STYLES):
            if name in b:
                body_oh[i, j] = 1.0
                break
        else:
            body_oh[i, 1] = 1.0

    wheel_oh = np.zeros((len(df), 3), dtype=np.float64)
    for i, w in enumerate(df[wheel_col].astype(str).str.upper()):
        if w in WHEEL_TYPES:
            wheel_oh[i, WHEEL_TYPES.index(w)] = 1.0
        else:
            wheel_oh[i, 1] = 1.0

    X = np.hstack([num_norm, body_oh, wheel_oh])
    return DatasetBundle(
        runtime_mode="REAL_DRIVAERNET_CSV",
        source_note=f"Loaded real DrivAerNet++ CSV ({len(df)} usable designs) from {csv_path}; average_cd target, wheel parsed from design_id, frontal_area excluded, provided split used, train-only normalization.",
        X_train=X[idx_tr], y_train=y[idx_tr],
        X_val=X[idx_va], y_val=y[idx_va],
        X_test=X[idx_te], y_test=y[idx_te],
        param_means=means,
        param_stds=stds,
        hardpoint_names=list(HARDPOINT_NAMES),
        aero_names=aero_cols,
        param_mins=mins,
        param_maxs=maxs,
    )
