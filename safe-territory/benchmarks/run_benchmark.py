"""Reproducible benchmark suite for Shadovane Safe Territory.

Measures and verifies:
1. Teacher ensemble & distilled student accuracy + split-conformal 90%/95% held-out coverage.
2. DatumDual trust-region floor across all 3 body styles + unconstrained reward-hacking veto.
3. Hardpoint drag-tax sign stability across multiple seeds.
4. MarginForge v1 predictiveness on unseen out-of-family perturbations (Spearman correlation + quartile spread).
5. Parametric STL export quality (watertight, manifold, zero self-intersections, dimension error).
6. End-to-end latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shadovane_territory.config import BODY_STYLES, MEASURED_BENCHMARKS
from shadovane_territory.dataset import encode_categoricals
from shadovane_territory.engine import SafeTerritoryEngine
from shadovane_territory.geometry import write_stl_file
from shadovane_territory.reporting import render_markdown_report, serialize_report_json


def run_all_benchmarks(csv_path: str | None = None, seed: int = 42, save_reports: bool = True) -> dict:
    t_total = time.perf_counter()
    engine = SafeTerritoryEngine(csv_path=csv_path, seed=seed)

    # 1. Primary run: fastback WWC target 0.220
    primary = engine.run_safe_territory(
        target_cd=0.22,
        body="fastback",
        wheel="WWC",
        n_samples=500,
        top_k=6,
        compute_drag_tax=True,
        include_geometry_checks=True,
        seed=seed,
    )

    # 2. Target sweep: 0.20 (unreachable), 0.21, 0.22, 0.25
    target_sweep = {}
    for tgt in (0.20, 0.21, 0.22, 0.25):
        r = engine.run_safe_territory(
            target_cd=tgt,
            body="fastback",
            wheel="WWC",
            n_samples=300,
            top_k=3,
            compute_drag_tax=False,
            include_geometry_checks=False,
            seed=seed,
        )
        target_sweep[f"{tgt:.2f}"] = {
            "ensemble_median_abs_error": round(r["generation"]["ensemble_median_abs_error"], 5),
            "ensemble_best_abs_error": round(r["generation"]["ensemble_best_abs_error"], 5),
            "top1_ensemble_cd": round(r["top_candidates"][0]["ensemble_cd"], 5),
            "top1_gate": r["top_candidates"][0]["gate"],
            "gate_counts": r["trust"]["generated"]["gate_counts"],
            "target_reachable_in_trust_region": r["datumdual"]["target_reachable_in_trust_region"],
            "target_reachable_conservative": r["datumdual"]["target_reachable_conservative"],
            "raw_floor_cd": round(r["datumdual"]["floor"]["raw_floor_cd"], 5),
            "conservative_floor_cd": round(r["datumdual"]["floor"]["conservative_floor_cd"], 5),
            "empirical_local_min_cd": round(r["datumdual"]["floor"]["empirical_local_min_cd"], 5),
            "empirical_local_q05_cd": round(r["datumdual"]["floor"]["empirical_local_q05_cd"], 5),
            "floor_caution": r["datumdual"]["floor"]["floor_caution"],
        }

    # 3. DatumDual floor across all 3 body styles + drag-tax sign stability across 2 seeds
    h_mean = np.zeros(8, dtype=np.float64)
    body_floors = {}
    for b in BODY_STYLES:
        fl = engine.datumdual.compute_floor(h_mean, b, "WWC", seed=seed)
        body_floors[b] = {
            "trust_region_floor_cd": round(fl.trust_region_floor_cd, 5),
            "raw_floor_cd": round(fl.raw_floor_cd, 5),
            "conservative_floor_cd": round(fl.conservative_floor_cd, 5),
            "empirical_local_min_cd": round(fl.empirical_local_min_cd, 5),
            "empirical_local_q05_cd": round(fl.empirical_local_q05_cd, 5),
            "empirical_support_cd": round(fl.empirical_support_cd, 5),
            "empirical_k": fl.empirical_k,
            "empirical_neighbor_count": fl.empirical_neighbor_count,
            "below_empirical_support": fl.below_empirical_support,
            "floor_caution": fl.floor_caution,
            "trust_region_gate": fl.trust_region_gate,
            "known_reference_floor_cd": fl.known_reference_floor_cd,
            "below_known_reference_floor": fl.below_known_reference_floor,
            "gate_before_known_reference_floor_rule": fl.gate_before_known_reference_floor_rule,
            "certification_status": fl.certification_status,
            "certification_note": fl.certification_note,
            "cfd_verified": fl.cfd_verified,
            "unconstrained_gate": fl.unconstrained_gate,
            "reward_hacking_caught": fl.reward_hacking_caught,
        }

    tax_s1 = engine.datumdual.compute_hardpoint_drag_tax(h_mean, "fastback", "WWC", seed=seed)
    tax_s2 = engine.datumdual.compute_hardpoint_drag_tax(h_mean, "fastback", "WWC", seed=seed + 7)
    sign_map_1 = {x.name: (1 if x.cd_per_step >= 0 else -1) for x in tax_s1}
    sign_map_2 = {x.name: (1 if x.cd_per_step >= 0 else -1) for x in tax_s2}
    sign_matches = sum(1 for k in sign_map_1 if sign_map_1[k] == sign_map_2[k])

    # 4. MarginForge unseen perturbation predictiveness check
    cat = encode_categoricals("fastback", "WWC")
    cand_pool = engine.generator.sample(0.22, h_mean, cat, n_samples=240, seed=seed + 19, temperature=1.2)
    margin_val = engine.marginforge.validate_unseen_perturbation_predictiveness(
        hardpoints_norm=h_mean,
        aero_candidates=cand_pool,
        body="fastback",
        wheel="WWC",
        target_cd=0.22,
        seed=seed + 23,
    )

    # 5. Geometry STL verification across all 3 body styles
    geom_audit = {}
    for b in BODY_STYLES:
        top1_aero = primary["top_candidates"][0]["aero_physical"]
        mesh = engine.build_candidate_mesh(primary["hardpoints_physical"], top1_aero, body=b, wheel="WWC")
        geom_audit[b] = mesh.quality.to_dict()
        if save_reports and b == "fastback":
            write_stl_file(mesh, ROOT / "reports" / "sample_fastback_wwc.stl", binary=True)

    bench = {
        "runtime_mode": engine.dataset.runtime_mode,
        "cfd_verified": False,
        "init_seconds": engine.init_seconds,
        "total_benchmark_seconds": round(time.perf_counter() - t_total, 2),
        "surrogate_metrics": {
            "teacher_val": engine.teacher_val_metrics.to_dict(),
            "teacher_test": engine.teacher_test_metrics.to_dict(),
            "student_vs_teacher_val_mae": round(engine.student_vs_teacher_val.mae, 5),
            "student_vs_teacher_test_mae": round(engine.student_vs_teacher_test.mae, 5),
            "student_vs_true_test_r2": round(engine.student_vs_true_test.r2, 4),
            "conformal_90_half_width": round(engine.calibration.q90_half_width, 5),
            "conformal_90_test_coverage": round(engine.calibration.test_coverage_90, 4),
            "conformal_95_half_width": round(engine.calibration.q95_half_width, 5),
            "conformal_95_test_coverage": round(engine.calibration.test_coverage_95, 4),
        },
        "target_sweep_fastback_wwc": target_sweep,
        "datumdual_body_floors": body_floors,
        "drag_tax_sign_stability": {
            "matched_hardpoints": sign_matches,
            "total_hardpoints": len(sign_map_1),
            "sign_agreement_ratio": round(sign_matches / len(sign_map_1), 4),
        },
        "marginforge_unseen_predictiveness": margin_val,
        "geometry_checks_by_body": {
            b: {
                "all_checks_pass": v["all_checks_pass"],
                "watertight": v["is_watertight"],
                "manifold": v["is_manifold"],
                "self_intersections": v["self_intersection_pairs"],
                "triangles": v["triangle_count"],
                "length_error_mm": v["hardpoint_errors_mm"]["length_error_mm"],
                "width_error_mm": v["hardpoint_errors_mm"]["width_error_mm"],
                "height_error_mm": v["hardpoint_errors_mm"]["height_error_mm"],
                "mapping_mode": v.get("mapping_mode"),
                "params_used_count": len(v.get("params_used") or []),
                "clipped_params": v.get("clipped_params"),
                "mapped_dimensions": v.get("mapped_dimensions"),
            }
            for b, v in geom_audit.items()
        },
        "measured_drivaernet_reference": MEASURED_BENCHMARKS,
        "honesty": primary["honesty"],
    }

    if save_reports:
        reports_dir = ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "example_safe_territory_report.json").write_text(
            serialize_report_json(primary), encoding="utf-8"
        )
        (reports_dir / "example_safe_territory_report.md").write_text(
            render_markdown_report(primary), encoding="utf-8"
        )
        (reports_dir / "benchmark_results.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")

    return bench


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Shadovane Safe Territory benchmarks.")
    parser.add_argument("--csv", default=None, help="Optional path to real DrivAerNet++ 23-param CSV")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = run_all_benchmarks(csv_path=args.csv, seed=args.seed, save_reports=True)
    print(json.dumps(out, indent=2))
