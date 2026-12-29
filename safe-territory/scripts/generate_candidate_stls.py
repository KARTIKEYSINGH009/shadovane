#!/usr/bin/env python3
"""Generate real candidate STL shells for the workbench Demo Desk.

Source of truth: web/demo-report.json (embedded real benchmark run
sv-20261229-193225-8aa81c, REAL_DRIVAERNET_CSV). Each shown candidate's
23 parameters (report hardpoints_physical + candidate aero_physical) are
fed to shadovane_territory.geometry.build_parametric_car_shell, the same
builder the backend STL download uses. Generated dimensions are asserted
against the geometry_checks already recorded in the report, so the demo
geometry can never silently drift from the measured benchmark.

Train-split normalisation stats below come from the provided train split
of drivaer_merged_for_gemini.csv (DrivAerNet++ usable set, 4,051 designs),
the same stats the benchmark run used. They are embedded so this script
reproduces the exact STLs without the private CSV.

Outputs:
  web/assets/candidates/candidate-{rank}.stl   binary STL per candidate
  web/stl-assets.js                            same STLs base64-embedded
                                               (static host + GitHub text
                                               push cannot carry binaries)

Honest scope: parametric watertight shell, not Class-A CAD, not a
DrivAer mesh morph, no wheels. Streamlines in the viewer are illustrative
overlay only, never CFD.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shadovane_territory.geometry import (  # noqa: E402
    build_parametric_car_shell,
    export_stl_bytes,
    parse_binary_stl_stats,
)

PARAM_NAMES = [
    "a_car_length", "a_car_width", "a_car_roof_height",
    "a_car_green_house_angle", "d_winscreen_length", "d_rear_window_length",
    "h_front_bumper_length", "g_trunklid_length", "b_ramp_angle",
    "b_diffusor_angle", "b_trunklid_angle", "c_side_mirrors_rotation",
    "d_rear_window_inclination", "d_winscreen_inclination",
    "c_side_mirrors_translate_x", "c_side_mirrors_translate_z",
    "e_a_b_c_pillar_thickness", "g_trunklid_curvature",
    "h_front_bumper_curvature", "f_door_handles_thickness",
    "f_door_handles_z_position", "e_fenders_arch_offset",
    "f_door_handles_x_position",
]
# Train-split means/stds of drivaer_merged_for_gemini.csv, benchmark run stats.
TRAIN_MEANS = [
    35.32773386632612, 43.64102094143692, 14.591553729826385,
    -23.493832575076592, 0.08643175188968333, 26.539315789240778,
    17.249230401430033, -0.025731400435819177, 3.4470519635342276,
    3.4204027979094285, 5.885894327000318, -0.044817391998638025,
    0.32902621722846503, 0.32827715355805287, 4.907202766360223,
    2.566380561341504, -5.05384212429348, 0.19615253660197526,
    0.29543752128021744, 4.878799893258424, 0.2795123862104192,
    14.52061253343549, 0.6447590585972075,
]
TRAIN_STDS = [
    54.953587030680374, 60.185128702240206, 43.699309166928764,
    102.0327224185589, 28.898909327032445, 70.63174609925663,
    24.494103896280325, 20.674771973677426, 6.582793262943413,
    6.686489740022191, 8.030856125029755, 11.58103186463648,
    1.2361572656782107, 1.2427195241055478, 8.604906946755422,
    4.328164831179576, 5.780808698625926, 0.3492910879204438,
    0.40640884848015585, 14.420423930802357, 17.190030445004112,
    22.957557552882754, 29.209234746294516,
]

SHOWN_CANDIDATES = 5


def main() -> int:
    import numpy as np

    report = json.loads((ROOT / "web" / "demo-report.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "web" / "assets" / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = {}
    for cand in report["top_candidates"][:SHOWN_CANDIDATES]:
        params = {**report["hardpoints_physical"], **cand["aero_physical"]}
        assert len(params) == 23, f"candidate {cand['rank']}: expected 23 params"
        mesh = build_parametric_car_shell(
            params,
            body=report["body"],
            wheel=report["wheel"],
            param_names=PARAM_NAMES,
            param_means=np.array(TRAIN_MEANS),
            param_stds=np.array(TRAIN_STDS),
        )
        quality = mesh.quality.to_dict()
        recorded = cand["geometry_checks"]
        assert quality["dimensions_m"] == recorded["dimensions_m"], (
            f"candidate {cand['rank']} dimensions drifted from benchmark: "
            f"{quality['dimensions_m']} vs {recorded['dimensions_m']}"
        )
        assert quality["all_checks_pass"], f"candidate {cand['rank']} mesh checks failed"
        stl = export_stl_bytes(mesh, binary=True)
        stats = parse_binary_stl_stats(stl)
        path = out_dir / f"candidate-{cand['rank']}.stl"
        path.write_bytes(stl)
        assets[str(cand["rank"])] = {
            "rank": cand["rank"],
            "ensemble_cd": cand["ensemble_cd"],
            "gate": cand["gate"],
            "triangle_count": stats["triangle_count"],
            "byte_size": stats["byte_size"],
            "sha256": hashlib.sha256(stl).hexdigest(),
            "dimensions_m": quality["dimensions_m"],
            "stl_base64": base64.b64encode(stl).decode("ascii"),
        }
        print(
            f"candidate {cand['rank']}: {path.relative_to(ROOT)} "
            f"{len(stl)} bytes, {stats['triangle_count']} triangles, "
            f"dims {quality['dimensions_m']}, sha256 {assets[str(cand['rank'])]['sha256'][:16]}"
        )

    payload = {
        "source_run_id": report["meta"]["run_id"],
        "runtime_mode": report["meta"]["runtime_mode"],
        "body": report["body"],
        "wheel": report["wheel"],
        "target_cd": report["target_cd"],
        "note": (
            "Real parametric STL shells generated from the embedded real "
            "benchmark candidate parameters with the backend geometry "
            "builder. Not Class-A CAD, not a DrivAer morph, no wheels. "
            "Viewer streamlines are illustrative overlay, not CFD."
        ),
        "candidates": assets,
    }
    js = (
        "/* Generated by scripts/generate_candidate_stls.py. Do not hand-edit.\n"
        "   Real candidate STL shells (binary STL, base64) from the embedded\n"
        "   real benchmark parameters. Parametric shell, not Class-A CAD. */\n"
        "window.SHADOVANE_STL_ASSETS = "
        + json.dumps(payload)
        + ";\n"
    )
    (ROOT / "web" / "stl-assets.js").write_text(js, encoding="utf-8")
    print(f"web/stl-assets.js written ({len(js)} bytes, {len(assets)} candidates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
