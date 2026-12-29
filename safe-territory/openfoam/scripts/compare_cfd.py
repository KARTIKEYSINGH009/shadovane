"""Parses real OpenFOAM forceCoeffs coefficient.dat outputs and compares Target Cd vs Predicted Cd vs CFD Cd.

Honesty rule:
- If postProcessing/forceCoeffs1/0/coefficient.dat does not exist, status is "PENDING_CFD" (never fabricated).
- Averages the final tail_fraction (default 20%) of iterations to measure converged steady RANS Cd.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def parse_force_coeffs_dat(dat_path: str | Path, tail_fraction: float = 0.20) -> Dict[str, float | int]:
    """Parses OpenFOAM forceCoeffs coefficient.dat (columns: Time Cd Cs Cl CmRoll CmPitch CmYaw ...)."""
    rows: List[List[float]] = []
    cols = None
    for line in Path(dat_path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("#") and "Cd" in s and "Cl" in s:
            cols = s.lstrip("#").split()
            continue
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 4:
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                continue
            if cols and "Cd" in cols and "Cl" in cols:
                rows.append([vals[0], vals[cols.index("Cd")], 0.0, vals[cols.index("Cl")]])
            else:  # legacy v1912: Time Cd Cs Cl ...
                rows.append([vals[0], vals[1], vals[2], vals[3]])

    if not rows:
        raise ValueError(f"No numeric forceCoeffs rows found in {dat_path}")

    arr = np.asarray(rows, dtype=np.float64)
    n_tail = max(1, int(round(len(arr) * tail_fraction)))
    tail = arr[-n_tail:]
    return {
        "n_iterations": int(len(arr)),
        "tail_window": int(n_tail),
        "cfd_cd_mean": float(np.mean(tail[:, 1])),
        "cfd_cd_std": float(np.std(tail[:, 1])),
        "cfd_cl_mean": float(np.mean(tail[:, 3])),
        "final_time": float(arr[-1, 0]),
    }


def evaluate_case_dir(case_dir: str | Path) -> Dict[str, object]:
    cdir = Path(case_dir)
    manifest_path = cdir / "case_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    dat_candidates = (
        list(cdir.glob("postProcessing/forceCoeffs*/0/coefficient.dat"))
        + list(cdir.glob("postProcessing/forceCoeffs*/*/coefficient.dat"))
        + list(cdir.glob("postProcessing/forceCoeffs*/*/forceCoeffs.dat"))
    )
    if not dat_candidates:
        return {
            "case_dir": str(cdir),
            "case_label": manifest.get("case_label", cdir.name),
            "status": "PENDING_CFD",
            "target_cd": manifest.get("target_cd"),
            "predicted_cd": manifest.get("predicted_cd"),
            "cfd_cd": None,
            "cfd_verified": False,
        }

    stats = parse_force_coeffs_dat(dat_candidates[0])
    cfd_cd = float(stats["cfd_cd_mean"])
    target_cd: Optional[float] = manifest.get("target_cd")
    predicted_cd: Optional[float] = manifest.get("predicted_cd")
    c90 = manifest.get("conformal_90")

    within_c90 = bool(c90[0] <= cfd_cd <= c90[1]) if (c90 and len(c90) == 2) else None
    return {
        "case_dir": str(cdir),
        "case_label": manifest.get("case_label", cdir.name),
        "status": "CFD_COMPLETED",
        "target_cd": target_cd,
        "predicted_cd": predicted_cd,
        "cfd_cd": cfd_cd,
        "cfd_cd_std": stats["cfd_cd_std"],
        "cfd_cl": stats["cfd_cl_mean"],
        "error_vs_target": (cfd_cd - target_cd) if target_cd is not None else None,
        "error_vs_surrogate": (cfd_cd - predicted_cd) if predicted_cd is not None else None,
        "within_conformal_90": within_c90,
        "cfd_verified": True,
        "yaw_deg": manifest.get("yaw_deg", 0.0),
        "ride_delta_mm": manifest.get("ride_delta_mm", 0.0),
    }


def compare_sweep(sweep_root: str | Path) -> Dict[str, object]:
    root = Path(sweep_root)
    case_dirs = sorted(p.parent for p in root.glob("*/case_manifest.json"))
    results = [evaluate_case_dir(cd) for cd in case_dirs]
    completed = [r for r in results if r["status"] == "CFD_COMPLETED"]
    return {
        "sweep_root": str(root),
        "total_cases": len(results),
        "completed_cases": len(completed),
        "pending_cases": len(results) - len(completed),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Target Cd, Predicted Cd, and real OpenFOAM CFD Cd.")
    parser.add_argument("--path", required=True, help="Single OpenFOAM case dir or sweep root dir")
    args = parser.parse_args()
    p = Path(args.path)
    if (p / "case_manifest.json").exists():
        print(json.dumps(evaluate_case_dir(p), indent=2))
    else:
        print(json.dumps(compare_sweep(p), indent=2))
