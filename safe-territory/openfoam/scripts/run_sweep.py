"""Generates a Phasefold yaw x ride-height OpenFOAM sweep suite for candidate comparison.

Default sweep matrix:
- Yaw angles: 0 deg, 5 deg, 10 deg
- Ride-height shifts: -20 mm, 0 mm, +20 mm
Produces a master run_all_cases.sh plus sweep_manifest.json. Never fabricates CFD outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence

from prepare_case import prepare_openfoam_case


def build_sweep_suite(
    stl_path: str | Path,
    sweep_root: str | Path,
    yaw_angles: Sequence[float] = (0.0, 5.0, 10.0),
    ride_deltas_mm: Sequence[float] = (-20.0, 0.0, 20.0),
    u_inf: float = 38.89,
    label: str = "safe_candidate",
    target_cd: float | None = None,
    predicted_cd: float | None = None,
) -> dict:
    root = Path(sweep_root)
    root.mkdir(parents=True, exist_ok=True)

    cases: List[dict] = []
    run_lines = ["#!/usr/bin/env bash", "set -euo pipefail", 'ROOT="$(cd "$(dirname "$0")" && pwd)"']

    for yaw in yaw_angles:
        for ride in ride_deltas_mm:
            cname = f"{label}_yaw{yaw:+.1f}_ride{ride:+.0f}mm".replace("+", "p").replace("-", "m").replace(".", "d")
            cdir = root / cname
            manifest = prepare_openfoam_case(
                stl_path=stl_path,
                case_dir=cdir,
                u_inf=u_inf,
                yaw_deg=float(yaw),
                ride_delta_mm=float(ride),
                case_label=cname,
                target_cd=target_cd,
                predicted_cd=predicted_cd,
            )
            cases.append({"case_dir": cname, **manifest})
            run_lines.append(f'echo "=== Running {cname} ==="')
            run_lines.append(f'"$ROOT/{cname}/Allrun.sh"')

    master_sh = root / "run_all_cases.sh"
    master_sh.write_text("\n".join(run_lines) + "\n", encoding="utf-8")
    master_sh.chmod(0o755)

    summary = {
        "sweep_label": label,
        "source_stl": str(stl_path),
        "n_cases": len(cases),
        "yaw_angles_deg": list(yaw_angles),
        "ride_deltas_mm": list(ride_deltas_mm),
        "cfd_executed": False,
        "cases": cases,
    }
    (root / "sweep_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build yaw x ride-height OpenFOAM sweep cases.")
    parser.add_argument("--stl", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default="safe_candidate")
    parser.add_argument("--target-cd", type=float, default=0.22)
    parser.add_argument("--predicted-cd", type=float, default=None)
    args = parser.parse_args()
    res = build_sweep_suite(
        stl_path=args.stl,
        sweep_root=args.out,
        label=args.label,
        target_cd=args.target_cd,
        predicted_cd=args.predicted_cd,
    )
    print(f"Prepared {res['n_cases']} OpenFOAM sweep cases in {args.out}")
