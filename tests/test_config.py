"""Unit tests for Shadovane configuration and normalization.

Pins the verified data contract: 23 geometric parameters split into
8 hardpoints + 15 free aero params, and the [-1, 1] normalization
the cVAE trains and generates in. A silent change to either would
corrupt generated designs without raising an error, so both are
tested directly.

Run: python -m pytest tests/test_config.py
"""
import os
import sys
import types

import numpy as np

# config.py imports torch for its differentiable helpers. Torch is a
# project requirement, but the numpy contract below should still be
# testable on a machine without it, so stub the module if absent.
try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    sys.modules.setdefault("torch", types.ModuleType("torch"))
    HAS_TORCH = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config  # noqa: E402


def test_parameter_split_is_8_plus_15_equals_23():
    assert config.N_PARAMS == 23
    assert config.N_HARDPOINTS == 8
    assert config.N_AERO == 15
    assert len(config.RAW_GEOMETRY_COLUMNS) == 23
    assert len(set(config.RAW_GEOMETRY_COLUMNS)) == 23


def test_hardpoint_and_aero_columns_partition_all_params():
    combined = config.HARDPOINT_COLUMNS + config.AERO_COLUMNS
    assert sorted(combined) == sorted(config.RAW_GEOMETRY_COLUMNS)
    assert not set(config.HARDPOINT_COLUMNS) & set(config.AERO_COLUMNS)


def test_hardpoint_indices_point_at_hardpoint_columns():
    for idx, col in zip(config.HARDPOINT_IDX, config.HARDPOINT_COLUMNS):
        assert config.RAW_GEOMETRY_COLUMNS[idx] == col
    assert len(set(config.HARDPOINT_IDX)) == 8


def test_default_target_cd_inside_data_range():
    # Cd range in the merged DrivAerNet++ set is 0.20-0.32.
    assert 0.20 <= config.DEFAULT_TARGET_CD <= 0.32


def test_normalize_endpoints_and_midpoint():
    mins = np.array([0.0, -10.0, 100.0])
    maxs = np.array([10.0, 10.0, 200.0])
    assert np.allclose(config.normalize_params(mins, mins, maxs), -1.0)
    assert np.allclose(config.normalize_params(maxs, mins, maxs), 1.0)
    mid = (mins + maxs) / 2
    assert np.allclose(config.normalize_params(mid, mins, maxs), 0.0)


def test_normalize_denormalize_round_trip():
    rng = np.random.default_rng(0)
    mins = rng.normal(size=23) - 5
    maxs = mins + rng.uniform(1, 10, size=23)
    values = mins + rng.uniform(size=(50, 23)) * (maxs - mins)
    restored = config.denormalize_params(
        config.normalize_params(values, mins, maxs), mins, maxs)
    assert np.allclose(restored, values)


def test_normalize_does_not_clip_out_of_range():
    # Documented behaviour: values outside the train range map
    # outside [-1, 1]. Callers that need clipping must do it
    # explicitly; silently clipping here would hide extrapolation.
    mins = np.array([0.0])
    maxs = np.array([10.0])
    assert config.normalize_params(np.array([15.0]), mins, maxs)[0] > 1.0
    assert config.normalize_params(np.array([-5.0]), mins, maxs)[0] < -1.0


def test_torch_helpers_match_numpy():
    if not HAS_TORCH:
        return  # torch is a project requirement; nothing to check here
    import torch

    mins = np.array([0.0, -10.0])
    maxs = np.array([10.0, 10.0])
    values = np.array([[2.5, 0.0], [10.0, -10.0]])
    expected = config.normalize_params(values, mins, maxs)
    got = config.normalize_params_torch(
        torch.tensor(values), torch.tensor(mins), torch.tensor(maxs)
    ).numpy()
    assert np.allclose(got, expected)
    restored = config.denormalize_params_torch(
        torch.tensor(got), torch.tensor(mins), torch.tensor(maxs)
    ).numpy()
    assert np.allclose(restored, values)
