"""Unit tests for generate.py CLI validation.

Targets outside the training Cd range, or a non-positive candidate
count, must fail loudly instead of silently extrapolating. Targets
below the observed reachable floor warn but still run.

Run: python -m pytest tests/test_generate_validation.py
"""
import os
import sys
import types

# generate.py imports torch, pandas, and the model package at module
# level. Validation logic needs none of them, so stub whatever is
# missing on this machine before importing it.
for _name in ("torch", "pandas"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules.setdefault(_name, types.ModuleType(_name))

try:
    import torch

    if not hasattr(torch, "device"):
        torch.device = lambda *a, **k: "cpu"
except Exception:
    pass

_models = types.ModuleType("models")
_cvae = types.ModuleType("models.cvae")
_cvae.ConditionalVAE = object
_surrogate = types.ModuleType("models.surrogate")
_surrogate.load_frozen_surrogate = lambda *a, **k: None
sys.modules.setdefault("models", _models)
sys.modules.setdefault("models.cvae", _cvae)
sys.modules.setdefault("models.surrogate", _surrogate)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import generate  # noqa: E402


def _args(target_cd=0.22, n_candidates=100):
    return generate.parse_args(
        ["--target-cd", str(target_cd),
         "--n-candidates", str(n_candidates)])


def test_valid_target_has_no_warnings():
    assert generate.validate_args(_args(0.22)) == []


def test_target_below_data_range_rejected():
    try:
        generate.validate_args(_args(0.15))
    except ValueError as exc:
        assert "outside the training data range" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_target_above_data_range_rejected():
    try:
        generate.validate_args(_args(0.40))
    except ValueError as exc:
        assert "outside the training data range" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_target_below_reachable_floor_warns_but_runs():
    warnings = generate.validate_args(_args(0.20))
    assert len(warnings) == 1
    assert "reachable floor" in warnings[0]


def test_non_positive_candidates_rejected():
    try:
        generate.validate_args(_args(0.22, n_candidates=0))
    except ValueError as exc:
        assert "at least 1" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_range_edges_are_accepted():
    assert generate.validate_args(_args(0.32)) == []
    warnings = generate.validate_args(_args(0.20))
    assert warnings  # floor warning, not an error
