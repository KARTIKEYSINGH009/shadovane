"""Strict Pydantic v2 request schemas for the Shadovane Safe Territory API."""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from shadovane_territory.config import AERO_PARAM_NAMES, HARDPOINT_NAMES, REAL_AERO_PARAM_NAMES

_HARDPOINTS = frozenset(HARDPOINT_NAMES)
_AERO_SYNTHETIC = frozenset(AERO_PARAM_NAMES)
_AERO_REAL = frozenset(REAL_AERO_PARAM_NAMES)
_MAX_ABS_PARAM = 100_000.0


def _validate_param_map(value: Dict[str, float], *, allowed: frozenset[str], label: str) -> Dict[str, float]:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"Unknown {label} parameter(s): {', '.join(unknown)}")
    cleaned: Dict[str, float] = {}
    for key, raw in value.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{label} parameter {key!r} must be a number")
        number = float(raw)
        if not math.isfinite(number) or abs(number) > _MAX_ABS_PARAM:
            raise ValueError(f"{label} parameter {key!r} must be finite and within +/-100000")
        cleaned[key] = number
    return cleaned


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_cd: float = Field(default=0.22, ge=0.18, le=0.35, description="Target drag coefficient Cd")
    body: Literal["estateback", "fastback", "notchback"] = Field(default="fastback")
    wheel: Literal["WW", "WWC", "WWS"] = Field(default="WWC")
    hardpoints: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional override for any of the 8 physical DrivAerNet++ hardpoints",
    )
    n_samples: int = Field(default=400, ge=60, le=2000)
    top_k: int = Field(default=6, ge=1, le=12)
    compute_drag_tax: bool = Field(default=True)
    seed: int = Field(default=42, ge=0, le=100000)

    @field_validator("target_cd")
    @classmethod
    def _target_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("target_cd must be finite")
        return value

    @field_validator("hardpoints")
    @classmethod
    def _hardpoints_valid(cls, value: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
        if value is None:
            return None
        return _validate_param_map(value, allowed=_HARDPOINTS, label="hardpoint")

    @model_validator(mode="after")
    def _top_k_within_samples(self) -> "RunRequest":
        if self.top_k > self.n_samples:
            raise ValueError("top_k must not exceed n_samples")
        return self


class GeometryExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body: Literal["estateback", "fastback", "notchback"] = "fastback"
    wheel: Literal["WW", "WWC", "WWS"] = "WWC"
    hardpoints: Dict[str, float]
    aero_params: Dict[str, float]

    @field_validator("hardpoints")
    @classmethod
    def _hardpoints_exact(cls, value: Dict[str, float]) -> Dict[str, float]:
        cleaned = _validate_param_map(value, allowed=_HARDPOINTS, label="hardpoint")
        if set(cleaned) != _HARDPOINTS:
            missing = sorted(_HARDPOINTS - set(cleaned))
            raise ValueError(f"Missing hardpoint parameter(s): {', '.join(missing)}")
        return cleaned

    @field_validator("aero_params")
    @classmethod
    def _aero_exact(cls, value: Dict[str, float]) -> Dict[str, float]:
        keys = set(value)
        if keys == _AERO_SYNTHETIC:
            return _validate_param_map(value, allowed=_AERO_SYNTHETIC, label="aero")
        if keys == _AERO_REAL:
            return _validate_param_map(value, allowed=_AERO_REAL, label="aero")
        raise ValueError("aero_params must contain exactly the 15 synthetic or 15 real DrivAer aero parameters")
