"""Parametric 23-parameter watertight car-shell mesh builder, geometric checks, and STL export.

Honest engineering scope:
- True DrivAerNet++ baseline CAD/mesh morphing requires external baseline DrivAer meshes not bundled here.
- This module generates a clean, topologically watertight, 2-manifold closed car-body shell directly
  from the 23 physical parameters (8 hardpoints + 15 aero params) and body style (fastback,
  estateback, notchback) in metric coordinates (meters), suitable for dimension audits and
  OpenFOAM snappyHexMesh pipeline validation.
- It does NOT claim to be Class-A production surfacing or a DrivAerNet++ baseline mesh morph.
"""

from __future__ import annotations

import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import BODY_STYLES, HARDPOINT_NAMES, PARAM_SPEC_MAP, REAL_AERO_PARAM_NAMES


@dataclass
class MeshQualityReport:
    vertex_count: int
    triangle_count: int
    edge_count: int
    boundary_edges: int
    non_manifold_edges: int
    winding_inconsistencies: int
    euler_characteristic: int
    is_watertight: bool
    is_manifold: bool
    signed_volume_m3: float
    self_intersection_pairs: int
    length_m: float
    width_m: float
    height_m: float
    ground_clearance_m: float
    frontal_area_est_m2: float
    target_length_m: float
    target_width_m: float
    target_height_m: float
    length_error_mm: float
    width_error_mm: float
    height_error_mm: float
    dimensions_pass: bool
    all_checks_pass: bool
    honest_geometry_note: str
    mapping_mode: str = "synthetic_absolute"
    params_used: List[str] = None
    clipped_params: List[str] = None
    mapped_dimensions: Dict[str, float] = None
    mapping_assumptions: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "edge_count": self.edge_count,
            "boundary_edges": self.boundary_edges,
            "non_manifold_edges": self.non_manifold_edges,
            "winding_inconsistencies": self.winding_inconsistencies,
            "euler_characteristic": self.euler_characteristic,
            "is_watertight": self.is_watertight,
            "is_manifold": self.is_manifold,
            "signed_volume_m3": round(self.signed_volume_m3, 5),
            "self_intersection_pairs": self.self_intersection_pairs,
            "dimensions_m": {
                "length": round(self.length_m, 4),
                "width": round(self.width_m, 4),
                "height": round(self.height_m, 4),
                "ground_clearance": round(self.ground_clearance_m, 4),
                "frontal_area_est_m2": round(self.frontal_area_est_m2, 4),
            },
            "hardpoint_errors_mm": {
                "length_error_mm": round(self.length_error_mm, 3),
                "width_error_mm": round(self.width_error_mm, 3),
                "height_error_mm": round(self.height_error_mm, 3),
            },
            "dimensions_pass": self.dimensions_pass,
            "all_checks_pass": self.all_checks_pass,
            "honest_geometry_note": self.honest_geometry_note,
            "mapping_mode": self.mapping_mode,
            "params_used": list(self.params_used or []),
            "clipped_params": list(self.clipped_params or []),
            "mapped_dimensions": dict(self.mapped_dimensions or {}),
            "mapping_assumptions": self.mapping_assumptions,
        }


@dataclass
class CarShellMesh:
    vertices: np.ndarray
    faces: np.ndarray
    params: Dict[str, float]
    body: str
    wheel: str
    quality: MeshQualityReport


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_parametric_car_shell(
    params_physical: Dict[str, float],
    body: str = "fastback",
    wheel: str = "WWC",
    n_longitudinal: int = 32,
    n_circumferential: int = 24,
    param_names: Optional[Sequence[str]] = None,
    param_means: Optional[np.ndarray] = None,
    param_stds: Optional[np.ndarray] = None,
) -> CarShellMesh:
    """Builds a closed, watertight, manifold car-shell loft directly from 23 physical parameters."""
    if body not in BODY_STYLES:
        raise ValueError(f"Unsupported body style: {body}")

    # No silent clipping and no invented defaults for real parameters.
    for _k, _v in params_physical.items():
        if not np.isfinite(float(_v)):
            raise ValueError(f"Non-finite geometry parameter {_k}={_v!r}")
    real_mode = all(n in params_physical for n in REAL_AERO_PARAM_NAMES)
    params_used: List[str] = []
    clipped_params: List[str] = []
    real_z: Dict[str, float] = {}
    if real_mode:
        if param_names is None or param_means is None or param_stds is None:
            raise ValueError(
                "Real DrivAer parameters require train param_names/means/stds "
                "for documented delta mapping; refusing invented defaults."
            )
        stats = {n: (float(param_means[i]), float(param_stds[i])) for i, n in enumerate(param_names)}
        missing = [n for n in (*HARDPOINT_NAMES, *REAL_AERO_PARAM_NAMES) if n not in params_physical or n not in stats]
        if missing:
            raise ValueError(f"Missing real geometry parameters/stats: {missing}")
        params_used = list(HARDPOINT_NAMES) + list(REAL_AERO_PARAM_NAMES)
        real_z = {
            n: (float(params_physical[n]) - stats[n][0]) / max(stats[n][1], 1e-8)
            for n in params_used
        }
        mapping_mode = "real_drivaer_delta"
        mapping_assumptions = (
            "Real values are DrivAer morphing deltas. Length/width/roof/windscreen/rear-window/"
            "bumper/trunklid deltas are added in mm to documented baseline dimensions "
            "(4612/1760/1418/1120/920/885/490 mm). Greenhouse and aero effects use "
            "train-standardized z-scores with documented mm/deg-per-std scales because raw "
            "greenhouse scale is not a plain degree value in the CSV. Every one of the 23 "
            "real parameters changes the shell; bounded tanh shape safeguards prevent invalid "
            "lofts at extremes but input values are never clipped. Parametric shell only, "
            "not a DrivAer mesh morph or Class-A CAD."
        )
        def raw(name: str) -> float:
            return float(params_physical[name])
        def z(name: str) -> float:
            return float(real_z[name])
        L = (4612.0 + raw("a_car_length")) / 1000.0
        W = (1760.0 + raw("a_car_width")) / 1000.0
        H = (1418.0 + raw("a_car_roof_height")) / 1000.0
        gh_angle_deg = 18.5 + 3.2 * z("a_car_green_house_angle")
        winscreen_len = (1120.0 + raw("d_winscreen_length")) / 1000.0
        rear_win_len = (920.0 + raw("d_rear_window_length")) / 1000.0
        front_bumper_len = (885.0 + raw("h_front_bumper_length")) / 1000.0
        trunklid_len = (490.0 + raw("g_trunklid_length")) / 1000.0

        hood_slope_deg = 9.5 + 2.4 * z("h_front_bumper_curvature")
        windscreen_rake_deg = 60.0 + 3.8 * z("d_winscreen_inclination")
        roof_camber_m = max(0.002, (28.0 + 9.0 * z("e_a_b_c_pillar_thickness")) / 1000.0)
        rear_slant_deg = 15.5 + 2.2 * z("b_trunklid_angle") + 1.8 * z("d_rear_window_inclination")
        rear_deck_drop_m = max(0.0, (52.0 + 12.0 * z("b_trunklid_angle") + 10.0 * z("g_trunklid_curvature")) / 1000.0)
        diffuser_angle_deg = 8.5 + 2.6 * z("b_diffusor_angle") + 1.2 * z("b_ramp_angle")
        splitter_ext_m = max(0.0, (24.0 + 8.0 * z("h_front_bumper_curvature")) / 1000.0)
        ride_height_m = 0.132  # documented baseline; ramp/diffusor change underbody slope below
        skirt_drop_m = max(0.0, (18.0 + 5.0 * z("e_fenders_arch_offset")) / 1000.0)
        boat_tail_m = max(0.0, (46.0 + 10.0 * z("g_trunklid_curvature") + 6.0 * z("b_trunklid_angle")) / 1000.0)
        c_pillar_deg = 21.0 + 3.4 * z("e_a_b_c_pillar_thickness")
        front_arch_m = max(0.004, (34.0 - 6.0 * z("e_fenders_arch_offset")) / 1000.0)
        rear_arch_m = max(0.004, (36.0 - 6.0 * z("e_fenders_arch_offset")) / 1000.0)
        cooling_pct = 22.0 + 6.5 * z("h_front_bumper_curvature")
        spoiler_lip_m = max(0.0, (14.0 + 7.0 * z("g_trunklid_curvature")) / 1000.0)
    else:
        mapping_mode = "synthetic_absolute"
        mapping_assumptions = (
            "Synthetic absolute mm/deg parameters used directly, without clipping. "
            "Parametric shell only, not a DrivAer mesh morph or Class-A CAD."
        )
        def p(name: str) -> float:
            if name not in params_physical:
                raise ValueError(f"Missing geometry parameter {name}; refusing invented default.")
            params_used.append(name)
            return float(params_physical[name])
        L = p("a_car_length") / 1000.0
        W = p("a_car_width") / 1000.0
        H = p("a_car_roof_height") / 1000.0
        gh_angle_deg = p("a_car_green_house_angle")
        winscreen_len = p("d_winscreen_length") / 1000.0
        rear_win_len = p("d_rear_window_length") / 1000.0
        front_bumper_len = p("h_front_bumper_length") / 1000.0
        trunklid_len = p("g_trunklid_length") / 1000.0
        hood_slope_deg = p("aero_hood_slope")
        windscreen_rake_deg = p("aero_windscreen_rake")
        roof_camber_m = p("aero_roof_camber") / 1000.0
        rear_slant_deg = p("aero_rear_slant_angle")
        rear_deck_drop_m = p("aero_rear_deck_drop") / 1000.0
        diffuser_angle_deg = p("aero_diffuser_angle")
        splitter_ext_m = p("aero_front_splitter_ext") / 1000.0
        ride_height_m = p("aero_ride_height") / 1000.0
        skirt_drop_m = p("aero_side_skirt_drop") / 1000.0
        boat_tail_m = p("aero_boat_tail_taper") / 1000.0
        c_pillar_deg = p("aero_c_pillar_taper")
        front_arch_m = p("aero_front_arch_gap") / 1000.0
        rear_arch_m = p("aero_rear_arch_gap") / 1000.0
        cooling_pct = p("aero_cooling_aperture")
        spoiler_lip_m = p("aero_spoiler_lip") / 1000.0
    if min(L, W, H, winscreen_len, rear_win_len, front_bumper_len, trunklid_len) <= 0:
        raise ValueError("Mapped car dimensions must be positive.")
    mapped_dimensions = {
        "length_m": float(L), "width_m": float(W), "height_m": float(H),
        "greenhouse_angle_deg": float(gh_angle_deg),
        "windscreen_length_m": float(winscreen_len),
        "rear_window_length_m": float(rear_win_len),
        "front_bumper_length_m": float(front_bumper_len),
        "trunklid_length_m": float(trunklid_len),
        "diffuser_angle_deg": float(diffuser_angle_deg),
        "rear_slant_deg": float(rear_slant_deg),
        "windscreen_rake_deg": float(windscreen_rake_deg),
    }

    s = np.linspace(0.0, 1.0, n_longitudinal + 2)
    u_rings = 0.5 * (1.0 - np.cos(np.pi * s[1:-1]))
    x_rings = u_rings * L

    u_hood_end = np.clip(front_bumper_len / L + 0.08, 0.18, 0.34)
    u_windscreen_end = np.clip(
        u_hood_end + (winscreen_len * np.cos(np.deg2rad(windscreen_rake_deg))) / L + 0.08,
        u_hood_end + 0.12,
        0.56,
    )
    u_roof_end = np.clip(1.0 - (rear_win_len * 0.72 + trunklid_len) / L, u_windscreen_end + 0.10, 0.84)
    if body == "estateback":
        u_roof_end = np.clip(u_roof_end + 0.11, u_windscreen_end + 0.16, 0.91)
    elif body == "notchback":
        u_roof_end = np.clip(u_roof_end - 0.03, u_windscreen_end + 0.09, 0.76)

    z_floor = np.full_like(u_rings, ride_height_m)
    nose_rise = 0.11 * (1.0 - _smoothstep(0.0, 0.09, u_rings))
    diff_start = 0.76
    diff_rise = np.maximum(0.0, (u_rings - diff_start) * L) * np.tan(np.deg2rad(diffuser_angle_deg)) * 0.65
    skirt_dip = -0.35 * skirt_drop_m * _smoothstep(0.16, 0.24, u_rings) * (1.0 - _smoothstep(0.72, 0.80, u_rings))
    z_bot = np.maximum(0.06, z_floor + nose_rise + diff_rise + skirt_dip)
    if real_mode:
        # b_ramp_angle: underbody ramp slope from mid-body to diffuser.
        z_bot = z_bot + _smoothstep(0.58, 0.96, u_rings) * 0.035 * np.tanh(real_z["b_ramp_angle"])
        z_bot = np.maximum(0.045, z_bot)

    z_nose = ride_height_m + 0.24 + 0.002 * (cooling_pct - 22.0) - 0.15 * splitter_ext_m
    z_cowl = np.clip(z_nose + (u_hood_end * L) * np.tan(np.deg2rad(hood_slope_deg)) * 0.55 + 0.22, 0.68, H * 0.72)

    z_top = np.zeros_like(u_rings)
    for i, u in enumerate(u_rings):
        if u <= u_hood_end:
            t = u / max(u_hood_end, 1e-6)
            z_top[i] = z_nose + (z_cowl - z_nose) * (t ** 0.55)
        elif u <= u_windscreen_end:
            t = (u - u_hood_end) / max(u_windscreen_end - u_hood_end, 1e-6)
            z_top[i] = z_cowl + (H - z_cowl) * (3 * t * t - 2 * t * t * t)
        elif u <= u_roof_end:
            t = (u - u_windscreen_end) / max(u_roof_end - u_windscreen_end, 1e-6)
            z_top[i] = H - roof_camber_m * 0.6 * ((2.0 * t - 1.0) ** 2) + roof_camber_m * 0.15
        else:
            t = (u - u_roof_end) / max(1.0 - u_roof_end, 1e-6)
            if body == "estateback":
                tail_h = np.clip(H - 0.14 - rear_deck_drop_m * 0.4, z_cowl + 0.08, H - 0.06)
                z_top[i] = H - (H - tail_h) * (t ** 1.75)
            elif body == "notchback":
                u_deck = 0.45
                deck_h = np.clip(H - 0.34 - rear_deck_drop_m * 0.7, z_cowl + 0.02, H - 0.22)
                if t < u_deck:
                    tt = t / u_deck
                    z_top[i] = H - (H - deck_h) * (3 * tt * tt - 2 * tt * tt * tt)
                else:
                    tt = (t - u_deck) / (1.0 - u_deck)
                    z_top[i] = deck_h - 0.07 * tt + spoiler_lip_m * np.exp(-((tt - 0.92) / 0.10) ** 2)
            else:
                slant_drop = np.tan(np.deg2rad(rear_slant_deg)) * (1.0 - u_roof_end) * L * 0.85
                tail_h = np.clip(H - slant_drop - rear_deck_drop_m * 0.6, z_cowl - 0.02, H - 0.18)
                z_top[i] = H - (H - tail_h) * (t ** 1.28) + spoiler_lip_m * np.exp(-((t - 0.94) / 0.09) ** 2)

    z_top_peak = float(np.max(z_top))
    if z_top_peak > 1e-6:
        base_z = float(np.min(z_bot))
        scale_h = (H - base_z) / max(z_top_peak - base_z, 1e-4)
        z_top = base_z + (z_top - base_z) * scale_h

    z_top = np.maximum(z_top, z_bot + 0.12)

    half_w_max = W / 2.0
    nose_taper = np.power(np.clip(u_rings / 0.14, 0.0, 1.0), 0.42)
    tail_taper_frac = np.clip(boat_tail_m / max(half_w_max, 0.2), 0.02, 0.22)
    rear_taper = 1.0 - tail_taper_frac * _smoothstep(0.70, 1.0, u_rings)
    end_round = np.power(np.clip((1.0 - u_rings) / 0.06, 0.0, 1.0), 0.30)
    arch_f = 0.012 * (1.0 - front_arch_m / 0.06) * np.exp(-((u_rings - 0.20) / 0.055) ** 2)
    arch_r = 0.014 * (1.0 - rear_arch_m / 0.06) * np.exp(-((u_rings - 0.78) / 0.06) ** 2)
    half_w = half_w_max * np.minimum(nose_taper, end_round) * rear_taper + arch_f + arch_r
    half_w = half_w * (half_w_max / max(float(np.max(half_w)), 1e-4))
    half_w = np.maximum(half_w, 0.05)

    tumble_base = np.clip(0.18 + 0.008 * (gh_angle_deg - 15.0) + 0.004 * (c_pillar_deg - 20.0), 0.12, 0.38)
    cabin_mask = _smoothstep(u_hood_end - 0.04, u_windscreen_end + 0.04, u_rings) * (
        1.0 - 0.35 * _smoothstep(u_roof_end, 1.0, u_rings)
    )

    theta = np.linspace(0.0, 2.0 * np.pi, n_circumferential, endpoint=False)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    vertices_list: List[np.ndarray] = []
    z_nose_pole = float(0.55 * z_bot[0] + 0.45 * z_top[0])
    vertices_list.append(np.array([[0.0, 0.0, z_nose_pole]], dtype=np.float64))

    for i in range(n_longitudinal):
        xc = x_rings[i]
        zb = z_bot[i]
        zt = z_top[i]
        zc = 0.5 * (zb + zt)
        hz = 0.5 * (zt - zb)
        hw = half_w[i]
        tumble = tumble_base * cabin_mask[i]

        y_base = np.sign(cos_t) * (np.abs(cos_t) ** 0.72)
        z_base = np.sign(sin_t) * (np.abs(sin_t) ** 0.72)

        upper = np.maximum(0.0, (z_base - 0.10) / 0.90)
        width_scale = 1.0 - tumble * (upper ** 1.35)

        ys = hw * y_base * width_scale
        zs = np.clip(zc + hz * z_base, zb, zt)
        xs = np.full_like(ys, xc)
        vertices_list.append(np.column_stack([xs, ys, zs]))

    z_tail_pole = float(0.45 * z_bot[-1] + 0.55 * z_top[-1])
    vertices_list.append(np.array([[L, 0.0, z_tail_pole]], dtype=np.float64))

    vertices = np.vstack(vertices_list)
    if real_mode:
        # Local shell displacements so mirror/door/fender/pillar parameters
        # measurably change geometry instead of being dropped.
        u_v = np.clip(vertices[:, 0] / max(L, 1e-6), 0.0, 1.0)
        side = np.sign(vertices[:, 1])
        side_abs = np.abs(vertices[:, 1])
        upper_v = np.clip((vertices[:, 2] - ride_height_m) / max(H - ride_height_m, 1e-6), 0.0, 1.0)
        def gauss(center: float, width: float) -> np.ndarray:
            return np.exp(-((u_v - center) / width) ** 2)
        mirror_u = 0.38 + 0.035 * np.tanh(real_z["c_side_mirrors_translate_x"])
        mirror_amp = 0.014 + 0.012 * np.tanh(real_z["c_side_mirrors_rotation"])
        mirror_h = np.exp(-((upper_v - (0.72 + 0.05 * np.tanh(real_z["c_side_mirrors_translate_z"]))) / 0.16) ** 2)
        vertices[:, 1] += side * mirror_amp * gauss(mirror_u, 0.045) * mirror_h * np.clip(side_abs / max(W / 2, 1e-6), 0, 1)
        door_u = 0.52 + 0.05 * np.tanh(real_z["f_door_handles_x_position"])
        door_amp = 0.003 + 0.004 * np.tanh(real_z["f_door_handles_thickness"])
        door_h = np.exp(-((upper_v - (0.58 + 0.06 * np.tanh(real_z["f_door_handles_z_position"]))) / 0.13) ** 2)
        vertices[:, 1] += side * door_amp * gauss(door_u, 0.055) * door_h
        fender_amp = 0.010 + 0.014 * np.tanh(real_z["e_fenders_arch_offset"])
        fender = gauss(0.20, 0.065) + gauss(0.78, 0.065)
        vertices[:, 1] += side * fender_amp * fender * np.exp(-((upper_v - 0.32) / 0.24) ** 2)
        pillar = _smoothstep(0.28, 0.45, u_v) * (1.0 - _smoothstep(0.72, 0.90, u_v))
        vertices[:, 1] -= side * 0.018 * np.tanh(real_z["e_a_b_c_pillar_thickness"]) * pillar * upper_v ** 1.5
        # Nose/tail curvature vertical shaping.
        vertices[:, 2] += 0.025 * np.tanh(real_z["h_front_bumper_curvature"]) * gauss(0.06, 0.09) * upper_v
        vertices[:, 2] += 0.020 * np.tanh(real_z["g_trunklid_curvature"]) * gauss(0.94, 0.07) * upper_v

    cur_half_w = float(np.max(np.abs(vertices[:, 1])))
    if cur_half_w > 1e-6:
        vertices[:, 1] *= (W / 2.0) / cur_half_w
    cur_z_max = float(np.max(vertices[:, 2]))
    cur_z_min = float(np.min(vertices[:, 2]))
    if cur_z_max > cur_z_min + 1e-6:
        vertices[:, 2] = cur_z_min + (vertices[:, 2] - cur_z_min) * ((H - cur_z_min) / (cur_z_max - cur_z_min))

    faces_list: List[Tuple[int, int, int]] = []
    nose_idx = 0
    tail_idx = len(vertices) - 1

    r0_start = 1
    for j in range(n_circumferential):
        jn = (j + 1) % n_circumferential
        faces_list.append((nose_idx, r0_start + jn, r0_start + j))

    for i in range(n_longitudinal - 1):
        a0 = 1 + i * n_circumferential
        b0 = 1 + (i + 1) * n_circumferential
        for j in range(n_circumferential):
            jn = (j + 1) % n_circumferential
            v00 = a0 + j
            v01 = a0 + jn
            v10 = b0 + j
            v11 = b0 + jn
            faces_list.append((v00, v01, v11))
            faces_list.append((v00, v11, v10))

    rl_start = 1 + (n_longitudinal - 1) * n_circumferential
    for j in range(n_circumferential):
        jn = (j + 1) % n_circumferential
        faces_list.append((rl_start + j, rl_start + jn, tail_idx))

    faces = np.asarray(faces_list, dtype=np.int32)
    quality = verify_car_mesh(
        vertices=vertices,
        faces=faces,
        target_length_m=L,
        target_width_m=W,
        target_height_m=H,
    )
    quality.mapping_mode = mapping_mode
    quality.params_used = list(dict.fromkeys(params_used))
    quality.clipped_params = clipped_params
    quality.mapped_dimensions = mapped_dimensions
    quality.mapping_assumptions = mapping_assumptions
    return CarShellMesh(
        vertices=vertices,
        faces=faces,
        params=dict(params_physical),
        body=body,
        wheel=wheel,
        quality=quality,
    )


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _segment_intersects_triangle(
    p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, eps: float = 1e-9
) -> bool:
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) < eps:
        return False
    f = 1.0 / a
    s = p0 - v0
    u = f * float(np.dot(s, h))
    if u < eps or u > 1.0 - eps:
        return False
    q = np.cross(s, e1)
    v = f * float(np.dot(d, q))
    if v < eps or u + v > 1.0 - eps:
        return False
    t = f * float(np.dot(e2, q))
    return eps < t < 1.0 - eps


def _triangles_intersect_disjoint(t1: np.ndarray, t2: np.ndarray) -> bool:
    if (
        np.max(t1[:, 0]) < np.min(t2[:, 0])
        or np.max(t2[:, 0]) < np.min(t1[:, 0])
        or np.max(t1[:, 1]) < np.min(t2[:, 1])
        or np.max(t2[:, 1]) < np.min(t1[:, 1])
        or np.max(t1[:, 2]) < np.min(t2[:, 2])
        or np.max(t2[:, 2]) < np.min(t1[:, 2])
    ):
        return False
    for i in range(3):
        if _segment_intersects_triangle(t1[i], t1[(i + 1) % 3], t2[0], t2[1], t2[2]):
            return True
    for i in range(3):
        if _segment_intersects_triangle(t2[i], t2[(i + 1) % 3], t1[0], t1[1], t1[2]):
            return True
    return False


def count_self_intersections(vertices: np.ndarray, faces: np.ndarray, cell_size: float = 0.25) -> int:
    tris = vertices[faces]
    mins = np.min(tris, axis=1)
    maxs = np.max(tris, axis=1)
    origin = np.min(mins, axis=0)

    c_min = np.floor((mins - origin) / cell_size).astype(int)
    c_max = np.floor((maxs - origin) / cell_size).astype(int)

    grid: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    for fi in range(len(faces)):
        for ix in range(c_min[fi, 0], c_max[fi, 0] + 1):
            for iy in range(c_min[fi, 1], c_max[fi, 1] + 1):
                for iz in range(c_min[fi, 2], c_max[fi, 2] + 1):
                    grid[(ix, iy, iz)].append(fi)

    tested = set()
    intersections = 0
    face_sets = [set(f.tolist()) for f in faces]

    for bucket in grid.values():
        m = len(bucket)
        if m < 2:
            continue
        for a in range(m):
            fi = bucket[a]
            for b in range(a + 1, m):
                fj = bucket[b]
                pair = (fi, fj) if fi < fj else (fj, fi)
                if pair in tested:
                    continue
                tested.add(pair)
                if face_sets[fi] & face_sets[fj]:
                    continue
                if _triangles_intersect_disjoint(tris[fi], tris[fj]):
                    intersections += 1
    return intersections


def verify_car_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_length_m: float,
    target_width_m: float,
    target_height_m: float,
    dim_tol_mm: float = 2.0,
) -> MeshQualityReport:
    undirected_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    directed_counts: Dict[Tuple[int, int], int] = defaultdict(int)

    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            undirected_counts[key] += 1
            directed_counts[(u, v)] += 1

    boundary_edges = sum(1 for c in undirected_counts.values() if c == 1)
    non_manifold_edges = sum(1 for c in undirected_counts.values() if c > 2)
    winding_bad = sum(
        1 for (u, v), cnt in directed_counts.items() if cnt > 1 or directed_counts.get((v, u), 0) != 1
    )

    v_count = int(len(vertices))
    f_count = int(len(faces))
    e_count = int(len(undirected_counts))
    euler = v_count - e_count + f_count
    vol = _signed_volume(vertices, faces)
    self_ints = count_self_intersections(vertices, faces)

    is_watertight = (boundary_edges == 0) and (vol > 0.0)
    is_manifold = (non_manifold_edges == 0) and (winding_bad == 0) and (euler == 2)

    bb_min = np.min(vertices, axis=0)
    bb_max = np.max(vertices, axis=0)
    length_m = float(bb_max[0] - bb_min[0])
    width_m = float(bb_max[1] - bb_min[1])
    height_m = float(bb_max[2])
    ground_clearance_m = float(bb_min[2])
    frontal_area_est = float(width_m * (height_m - ground_clearance_m) * 0.84)

    len_err_mm = abs(length_m - target_length_m) * 1000.0
    wid_err_mm = abs(width_m - target_width_m) * 1000.0
    hgt_err_mm = abs(height_m - target_height_m) * 1000.0
    dims_pass = (len_err_mm <= dim_tol_mm) and (wid_err_mm <= dim_tol_mm) and (hgt_err_mm <= dim_tol_mm)
    all_pass = bool(is_watertight and is_manifold and self_ints == 0 and dims_pass)

    return MeshQualityReport(
        vertex_count=v_count,
        triangle_count=f_count,
        edge_count=e_count,
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        winding_inconsistencies=winding_bad,
        euler_characteristic=euler,
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        signed_volume_m3=vol,
        self_intersection_pairs=self_ints,
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        ground_clearance_m=ground_clearance_m,
        frontal_area_est_m2=frontal_area_est,
        target_length_m=target_length_m,
        target_width_m=target_width_m,
        target_height_m=target_height_m,
        length_error_mm=len_err_mm,
        width_error_mm=wid_err_mm,
        height_error_mm=hgt_err_mm,
        dimensions_pass=dims_pass,
        all_checks_pass=all_pass,
        honest_geometry_note=(
            "Parametric watertight car-shell mesh generated from 23 parameters for dimension checks "
            "and OpenFOAM pipeline testing. Not a true DrivAerNet++ baseline FFD CAD morph and not "
            "Class-A production surfacing; omits rotating wheels and suspension hardware."
        ),
    )


def export_stl_bytes(mesh: CarShellMesh, binary: bool = True) -> bytes:
    verts = mesh.vertices
    faces = mesh.faces
    if binary:
        header = (
            f"Shadovane parametric {mesh.body} {mesh.wheel} shell (not Class-A CAD)"
        ).encode("ascii", errors="ignore")[:80].ljust(80, b" ")
        chunks = [header, struct.pack("<I", len(faces))]
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, np.maximum(norms, 1e-12))

        for i in range(len(faces)):
            n = normals[i]
            p0, p1, p2 = v0[i], v1[i], v2[i]
            chunks.append(
                struct.pack(
                    "<12fH",
                    float(n[0]), float(n[1]), float(n[2]),
                    float(p0[0]), float(p0[1]), float(p0[2]),
                    float(p1[0]), float(p1[1]), float(p1[2]),
                    float(p2[0]), float(p2[1]), float(p2[2]),
                    0,
                )
            )
        return b"".join(chunks)

    lines = [f"solid shadovane_{mesh.body}_{mesh.wheel}"]
    for f in faces:
        p0, p1, p2 = verts[f[0]], verts[f[1]], verts[f[2]]
        n = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(n)
        if ln > 1e-12:
            n = n / ln
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        lines.append("    outer loop")
        for pt in (p0, p1, p2):
            lines.append(f"      vertex {pt[0]:.6e} {pt[1]:.6e} {pt[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid shadovane_{mesh.body}_{mesh.wheel}")
    return ("\n".join(lines) + "\n").encode("ascii")


def write_stl_file(mesh: CarShellMesh, path: str | Path, binary: bool = True) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(export_stl_bytes(mesh, binary=binary))
    return out


def parse_binary_stl_stats(stl_bytes: bytes) -> Dict[str, object]:
    if len(stl_bytes) < 84:
        raise ValueError("Invalid binary STL: shorter than 84-byte header.")
    tri_count = struct.unpack("<I", stl_bytes[80:84])[0]
    expected_len = 84 + tri_count * 50
    if len(stl_bytes) != expected_len:
        raise ValueError(f"Binary STL length mismatch: got {len(stl_bytes)}, expected {expected_len}")

    pts = np.empty((tri_count * 3, 3), dtype=np.float32)
    offset = 84
    for i in range(tri_count):
        vals = struct.unpack_from("<12fH", stl_bytes, offset)
        pts[i * 3] = vals[3:6]
        pts[i * 3 + 1] = vals[6:9]
        pts[i * 3 + 2] = vals[9:12]
        offset += 50
    return {
        "triangle_count": int(tri_count),
        "byte_size": int(len(stl_bytes)),
        "bbox_min_m": pts.min(axis=0).astype(float).tolist(),
        "bbox_max_m": pts.max(axis=0).astype(float).tolist(),
    }
