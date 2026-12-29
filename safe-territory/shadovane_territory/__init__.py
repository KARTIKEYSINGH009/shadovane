"""Shadovane Safe Territory — Target-first inverse automotive aerodynamics with trust-region routing."""

from .config import (
    HARDPOINT_SPECS,
    AERO_PARAM_SPECS,
    HARDPOINT_NAMES,
    AERO_PARAM_NAMES,
    ALL_PARAM_NAMES,
    BODY_STYLES,
    WHEEL_TYPES,
    KNOWN_REFERENCE_FLOOR_CD,
    MEASURED_BENCHMARKS,
    PROJECT_LINKS,
)
from .engine import SafeTerritoryEngine

__all__ = [
    "HARDPOINT_SPECS",
    "AERO_PARAM_SPECS",
    "HARDPOINT_NAMES",
    "AERO_PARAM_NAMES",
    "ALL_PARAM_NAMES",
    "BODY_STYLES",
    "WHEEL_TYPES",
    "KNOWN_REFERENCE_FLOOR_CD",
    "MEASURED_BENCHMARKS",
    "PROJECT_LINKS",
    "SafeTerritoryEngine",
]
