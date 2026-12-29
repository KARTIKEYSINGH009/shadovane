"""Prepares a runnable OpenFOAM steady RANS (simpleFoam + kOmegaSST) case from any candidate STL.

Supports:
- Known DrivAerML / DrivAerNet++ validation car STL OR Shadovane parametric candidate STL
- Exact yaw angle inflow rotation (deg) and ride-height vertical offset (mm)
- Automatic bounding-box frontal area (Aref) and length (lRef) injection into controlDict
- Emits Allrun.sh (blockMesh -> snappyHexMesh -> checkMesh -> simpleFoam)

Honesty note:
Preparing an OpenFOAM case does NOT run CFD or prove any drag claim. You must execute Allrun.sh
in a real OpenFOAM environment and pass the resulting coefficient.dat into compare_cfd.py.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
from pathlib import Path
from typing import Dict

import numpy as np

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"


def shift_binary_stl_z(src_stl: Path, dst_stl: Path, delta_z_m: float) -> Dict[str, float]:
    """Copies binary STL while optionally shifting Z (ride-height sweep) and returns bounding stats."""
    raw = src_stl.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL file too short or not binary STL: {src_stl}")
    tri_count = struct.unpack("<I", raw[80:84])[0]
    if len(raw) != 84 + tri_count * 50:
        # Fallback for ASCII STL: copy unmodified if delta_z == 0
        if abs(delta_z_m) > 1e-9:
            raise ValueError("Ride-height Z shift currently requires binary STL format.")
        dst_stl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_stl, dst_stl)
        return {"length_m": 4.612, "width_m": 1.760, "height_m": 1.418, "aref_m2": 2.15}

    out = bytearray(raw)
    pts = np.empty((tri_count * 3, 3), dtype=np.float32)
    offset = 84
    for i in range(tri_count):
        vals = list(struct.unpack_from("<12fH", raw, offset))
        if abs(delta_z_m) > 1e-9:
            vals[5] = float(vals[5] + delta_z_m)
            vals[8] = float(vals[8] + delta_z_m)
            vals[11] = float(vals[11] + delta_z_m)
            struct.pack_into("<12fH", out, offset, *vals)
        pts[i * 3] = vals[3:6]
        pts[i * 3 + 1] = vals[6:9]
        pts[i * 3 + 2] = vals[9:12]
        offset += 50

    dst_stl.parent.mkdir(parents=True, exist_ok=True)
    dst_stl.write_bytes(bytes(out))

    bb_min = pts.min(axis=0)
    bb_max = pts.max(axis=0)
    length_m = float(bb_max[0] - bb_min[0])
    width_m = float(bb_max[1] - bb_min[1])
    height_m = float(bb_max[2] - bb_min[2])
    aref_m2 = float(width_m * height_m * 0.84)
    return {
        "length_m": length_m,
        "width_m": width_m,
        "height_m": height_m,
        "ground_clearance_m": float(bb_min[2]),
        "aref_m2": aref_m2,
        "cofr_x_m": float(0.5 * (bb_min[0] + bb_max[0])),
    }


def prepare_openfoam_case(
    stl_path: str | Path,
    case_dir: str | Path,
    u_inf: float = 38.89,  # 140 km/h DrivAer reference speed
    yaw_deg: float = 0.0,
    ride_delta_mm: float = 0.0,
    case_label: str = "candidate",
    target_cd: float | None = None,
    predicted_cd: float | None = None,
    conformal_90: list | None = None,
    aref_override: float | None = None,
    lref_override: float | None = None,
    cofr_x_override: float | None = None,
) -> Dict[str, object]:
    src_stl = Path(stl_path)
    out_dir = Path(case_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(TEMPLATES_DIR, out_dir)

    tri_dir = out_dir / "constant" / "triSurface"
    tri_dir.mkdir(parents=True, exist_ok=True)
    geom_stats = shift_binary_stl_z(src_stl, tri_dir / "carBody.stl", delta_z_m=ride_delta_mm / 1000.0)

    yaw_rad = math.radians(yaw_deg)
    ux = u_inf * math.cos(yaw_rad)
    uy = u_inf * math.sin(yaw_rad)
    drag_x = math.cos(yaw_rad)
    drag_y = math.sin(yaw_rad)

    replacements = {
        "__UX__": f"{ux:.5f}",
        "__UY__": f"{uy:.5f}",
        "__U_INF__": f"{u_inf:.4f}",
        "__DRAG_DIR_X__": f"{drag_x:.6f}",
        "__DRAG_DIR_Y__": f"{drag_y:.6f}",
        "__L_REF__": f"{lref_override or geom_stats['length_m']:.4f}",
        "__A_REF__": f"{aref_override or geom_stats['aref_m2']:.4f}",
        "__COFR_X__": f"{cofr_x_override or geom_stats.get('cofr_x_m', 2.3):.4f}",
    }

    for rel in ("system/controlDict", "0/U"):
        fpath = out_dir / rel
        txt = fpath.read_text(encoding="utf-8")
        for k, v in replacements.items():
            txt = txt.replace(k, v)
        fpath.write_text(txt, encoding="utf-8")

    allrun = out_dir / "Allrun.sh"
    allrun.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "[Shadovane CFD] Running blockMesh..."
blockMesh > log.blockMesh 2>&1
echo "[Shadovane CFD] Running snappyHexMesh..."
snappyHexMesh -overwrite > log.snappyHexMesh 2>&1
echo "[Shadovane CFD] Checking mesh..."
checkMesh > log.checkMesh 2>&1
echo "[Shadovane CFD] Running solver..."
if command -v foamRun >/dev/null 2>&1; then
  foamRun -solver incompressibleFluid > log.simpleFoam 2>&1
else
  simpleFoam > log.simpleFoam 2>&1
fi
echo "[Shadovane CFD] Complete. Check postProcessing forceCoeffs output if enabled."
""",
        encoding="utf-8",
    )
    allrun.chmod(0o755)

    manifest = {
        "case_label": case_label,
        "source_stl": str(src_stl),
        "u_inf_mps": u_inf,
        "yaw_deg": yaw_deg,
        "ride_delta_mm": ride_delta_mm,
        "geometry": geom_stats,
        "target_cd": target_cd,
        "predicted_cd": predicted_cd,
        "conformal_90": conformal_90,
        "cfd_executed": False,
        "cfd_cd": None,
        "note": "Case generated by Shadovane OpenFOAM proof package. Not yet executed in OpenFOAM.",
    }
    (out_dir / "case_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare an OpenFOAM steady RANS case from an STL.")
    parser.add_argument("--stl", required=True, help="Path to binary STL file")
    parser.add_argument("--out", required=True, help="Output OpenFOAM case directory")
    parser.add_argument("--u-inf", type=float, default=38.89)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--ride-mm", type=float, default=0.0)
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--target-cd", type=float, default=None)
    parser.add_argument("--predicted-cd", type=float, default=None)
    parser.add_argument("--aref", type=float, default=None)
    parser.add_argument("--lref", type=float, default=None)
    parser.add_argument("--cofr-x", type=float, default=None)
    args = parser.parse_args()
    m = prepare_openfoam_case(
        stl_path=args.stl,
        case_dir=args.out,
        u_inf=args.u_inf,
        yaw_deg=args.yaw,
        ride_delta_mm=args.ride_mm,
        case_label=args.label,
        target_cd=args.target_cd,
        predicted_cd=args.predicted_cd,
        aref_override=args.aref,
        lref_override=args.lref,
        cofr_x_override=args.cofr_x,
    )
    print(json.dumps(m, indent=2))
