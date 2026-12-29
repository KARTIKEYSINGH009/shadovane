"""Canonical parameter definitions, honest measured benchmarks, and project links for Shadovane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    unit: str
    mean: float
    std: float
    min_val: float
    max_val: float
    step_for_tax: float  # physical step size used for DatumDual drag-tax reporting


PROJECT_LINKS: Dict[str, str] = {
    "shadovane_repo": "https://github.com/KARTIKEYSINGH009/shadovane",
    "aerosurrogate_repo": "https://github.com/KARTIKEYSINGH009/aerosurrogate",
    "solveto_repo": "https://github.com/KARTIKEYSINGH009/solveto",
    "shadovane_live": "https://shadovane.vercel.app",
    "aerosurrogate_live": "https://aerosurrogate.vercel.app",
    "solveto_live": "https://solveto-aero.vercel.app",
}

BODY_STYLES: Tuple[str, ...] = ("estateback", "fastback", "notchback")
WHEEL_TYPES: Tuple[str, ...] = ("WW", "WWC", "WWS")

# Known generation floor at mean hardpoints (fastback WWC, Shadovane Phase 2).
# A trust-region floor below this reference (e.g. the measured fastback
# 0.20217) is CFD-verify-worthy, not certified: ProofBound/DatumDual must
# label it VERIFY_CFD (never ACCEPT) with certification_status="not_certified"
# until real CFD verifies it. See proofbound.apply_known_reference_floor_rule.
KNOWN_REFERENCE_FLOOR_CD: float = 0.2055

# Exact 8 hardpoints from DrivAerNet++ (23 parameters total: 8 hardpoints + 15 aero params)
HARDPOINT_SPECS: Tuple[ParamSpec, ...] = (
    ParamSpec("a_car_length", "Car Length", "mm", 4612.0, 140.0, 4250.0, 4980.0, 20.0),
    ParamSpec("a_car_width", "Car Width", "mm", 1760.0, 55.0, 1640.0, 1900.0, 10.0),
    ParamSpec("a_car_roof_height", "Roof Height", "mm", 1418.0, 45.0, 1300.0, 1550.0, 10.0),
    ParamSpec("a_car_green_house_angle", "Greenhouse Angle", "deg", 18.5, 3.2, 10.0, 28.0, 1.0),
    ParamSpec("d_winscreen_length", "Windscreen Length", "mm", 1120.0, 68.0, 920.0, 1320.0, 15.0),
    ParamSpec("d_rear_window_length", "Rear Window Length", "mm", 920.0, 82.0, 680.0, 1180.0, 15.0),
    ParamSpec("h_front_bumper_length", "Front Bumper Length", "mm", 885.0, 52.0, 740.0, 1040.0, 15.0),
    ParamSpec("g_trunklid_length", "Trunklid Length", "mm", 490.0, 72.0, 280.0, 720.0, 15.0),
)

# 15 aero parameters (standardized DrivAer-style shape controls; real CSV loader maps native columns)
AERO_PARAM_SPECS: Tuple[ParamSpec, ...] = (
    ParamSpec("aero_hood_slope", "Hood Slope", "deg", 9.5, 2.4, 3.0, 17.0, 1.0),
    ParamSpec("aero_windscreen_rake", "Windscreen Rake", "deg", 60.0, 3.8, 49.0, 70.0, 1.0),
    ParamSpec("aero_roof_camber", "Roof Camber", "mm", 28.0, 9.0, 4.0, 56.0, 2.0),
    ParamSpec("aero_rear_slant_angle", "Rear Slant Angle", "deg", 15.5, 3.5, 7.0, 27.0, 1.0),
    ParamSpec("aero_rear_deck_drop", "Rear Deck Drop", "mm", 52.0, 18.0, 5.0, 105.0, 5.0),
    ParamSpec("aero_diffuser_angle", "Diffuser Angle", "deg", 8.5, 2.6, 1.5, 16.5, 1.0),
    ParamSpec("aero_front_splitter_ext", "Front Splitter Extension", "mm", 24.0, 12.0, 0.0, 60.0, 5.0),
    ParamSpec("aero_ride_height", "Underbody Ride Height", "mm", 132.0, 15.0, 92.0, 178.0, 5.0),
    ParamSpec("aero_side_skirt_drop", "Side Skirt Drop", "mm", 18.0, 7.0, 0.0, 40.0, 2.0),
    ParamSpec("aero_boat_tail_taper", "Rear Boat-Tail Taper", "mm", 46.0, 16.0, 8.0, 95.0, 5.0),
    ParamSpec("aero_c_pillar_taper", "C-Pillar Tumblehome", "deg", 21.0, 3.4, 12.0, 32.0, 1.0),
    ParamSpec("aero_front_arch_gap", "Front Wheel-Arch Gap", "mm", 34.0, 8.0, 14.0, 58.0, 2.0),
    ParamSpec("aero_rear_arch_gap", "Rear Wheel-Arch Gap", "mm", 36.0, 8.0, 16.0, 60.0, 2.0),
    ParamSpec("aero_cooling_aperture", "Front Cooling Aperture", "pct", 22.0, 6.5, 8.0, 42.0, 2.0),
    ParamSpec("aero_spoiler_lip", "Rear Spoiler Lip", "mm", 14.0, 6.0, 0.0, 34.0, 2.0),
)

# Canonical real DrivAerNet++ aero columns, in Shadovane hardpoint+aero order.
REAL_AERO_PARAM_NAMES: Tuple[str, ...] = (
    "b_ramp_angle", "b_diffusor_angle", "b_trunklid_angle",
    "c_side_mirrors_rotation", "d_rear_window_inclination",
    "d_winscreen_inclination", "c_side_mirrors_translate_x",
    "c_side_mirrors_translate_z", "e_a_b_c_pillar_thickness",
    "g_trunklid_curvature", "h_front_bumper_curvature",
    "f_door_handles_thickness", "f_door_handles_z_position",
    "e_fenders_arch_offset", "f_door_handles_x_position",
)

HARDPOINT_NAMES: List[str] = [s.name for s in HARDPOINT_SPECS]
AERO_PARAM_NAMES: List[str] = [s.name for s in AERO_PARAM_SPECS]
ALL_PARAM_NAMES: List[str] = HARDPOINT_NAMES + AERO_PARAM_NAMES
assert len(HARDPOINT_NAMES) == 8
assert len(AERO_PARAM_NAMES) == 15
assert len(ALL_PARAM_NAMES) == 23

PARAM_SPEC_MAP: Dict[str, ParamSpec] = {
    s.name: s for s in (*HARDPOINT_SPECS, *AERO_PARAM_SPECS)
}

# Exact blend weights from AeroSurrogate / distill_student teacher recipe
TEACHER_BLEND_WEIGHTS: Tuple[float, float, float] = (
    0.4830872054313384,
    0.12780869450300383,
    0.38910410006565793,
)

# Exact measured benchmarks from DrivAerNet++ / AeroSurrogate / Shadovane Phase 2 / Trust-Region 2026-12-29
MEASURED_BENCHMARKS: Dict[str, object] = {
    "dataset_usable_designs": 4051,
    "dataset_target": "Cd only (DrivAerNet++ 23 parameters: 8 hardpoints + 15 aero)",
    "aerosurrogate_ensemble": {
        "val_r2": 0.9042,
        "test_r2": 0.9168,
        "test_mae": 0.00522,
        "conformal_90_half_width": 0.0107,
        "conformal_95_half_width": 0.0136,
        "latency_ms": 0.6,
        "group_kfold_r2": 0.8881,
        "group_kfold_bar": 0.895,
    },
    "shadovane_phase2": {
        "student_vs_teacher_val_mae": 0.00115,
        "student_vs_teacher_test_mae": 0.00112,
        "student_vs_true_test_r2": 0.9144,
        "student_vs_true_test_mae": 0.00528,
        "fastback_wwc_median_err_025": 0.00114,
        "fastback_wwc_median_err_022": 0.00108,
        "fastback_wwc_median_err_021": 0.00028,
        "fastback_wwc_median_err_020": 0.00549,
        "mean_hardpoints_floor_cd": KNOWN_REFERENCE_FLOOR_CD,
        "low_side_bias_at_022_025": 0.001,
        "cfd_proof_completed": False,
    },
    "trust_region_2026_12_29": {
        "teacher_backend": "HistGBDT",
        "teacher_val_r2": 0.9028,
        "teacher_val_mae": 0.00548,
        "teacher_test_r2": 0.9160,
        "teacher_test_mae": 0.00525,
        "conformal_90_half_width": 0.01136,
        "conformal_90_test_coverage": 0.916,
        "conformal_95_half_width": 0.01352,
        "conformal_95_test_coverage": 0.948,
        "generated_n": 2000,
        "generated_ensemble_median_abs_err": 0.00198,
        "generated_best_abs_err": 0.0000078,
        "generated_ensemble_mean_cd": 0.21821,
        "generated_gate_counts": {"ACCEPT": 35, "VERIFY_CFD": 1963, "REJECT": 2},
        "top_candidate_index": 892,
        "top_candidate_ensemble_cd": 0.220027,
        "top_candidate_disagreement": 0.000761,
        "top_candidate_ood": 1.744,
        "top_candidate_margin_survival": 1.00,
        "optimised_floor_student_cd": 0.19728,
        "optimised_floor_ensemble_cd": 0.20071,
        "optimised_floor_gate": "REJECT",
    },
    "honest_positioning": (
        "Target-first inverse design with safe territory and solver-verified routing. "
        "Not claimed better than PhysicsX or Neural Concept overall. "
        "ACCEPT means inside surrogate trust region only — never CFD-verified without real OpenFOAM runs."
    ),
}


def default_hardpoints() -> Dict[str, float]:
    return {s.name: s.mean for s in HARDPOINT_SPECS}


def default_aero_params() -> Dict[str, float]:
    return {s.name: s.mean for s in AERO_PARAM_SPECS}
