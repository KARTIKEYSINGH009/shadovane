"""Shared lightweight engine fixture for fast unit tests.

If SHADOVANE_CSV_PATH is set, the fixture builds the engine on that real
CSV (runtime_mode REAL_DRIVAERNET_CSV) so a test run with the env var is a
genuine real-data run, never synthetic data under a real-data label. A set
but missing path is an error. Without the env var, a small calibrated
synthetic engine keeps unit tests fast.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shadovane_territory.engine import SafeTerritoryEngine


@lru_cache(maxsize=1)
def get_test_engine() -> SafeTerritoryEngine:
    csv_env = os.environ.get("SHADOVANE_CSV_PATH") or None
    csv_path = None
    if csv_env is not None:
        csv_path = Path(csv_env).expanduser()
        if not csv_path.exists():
            raise FileNotFoundError(f"SHADOVANE_CSV_PATH not found: {csv_path}")
    return SafeTerritoryEngine(
        csv_path=csv_path,
        seed=42,
        n_synthetic=900,
        student_epochs=45,
        vae_epochs=40,
    )
