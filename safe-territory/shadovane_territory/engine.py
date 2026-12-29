"""Core Shadovane Safe-Territory Engine orchestrating Generator, Teacher, Student, DatumDual, MarginForge, ProofBound, and Geometry."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import (
    BODY_STYLES,
    MEASURED_BENCHMARKS,
    PROJECT_LINKS,
    WHEEL_TYPES,
    default_hardpoints,
)
from .dataset import (
    DatasetBundle,
    encode_categoricals,
    generate_calibrated_synthetic_dataset,
    load_real_drivaernet_csv,
    norm_to_physical,
    physical_to_norm,
)
from .datumdual import DatumDualSolver
from .geometry import CarShellMesh, build_parametric_car_shell
from .marginforge import MarginForgeRanker, PerturbationConfig
from .models import AeroSurrogateTeacher, InverseGenerator, StudentJudge, compute_metrics
from .proofbound import ProofBoundGate


class SafeTerritoryEngine:
    """End-to-end inverse aerodynamic safe-territory engine."""

    def __init__(
        self,
        dataset: Optional[DatasetBundle] = None,
        csv_path: Optional[str | Path] = None,
        seed: int = 42,
        n_synthetic: int = 4051,
        student_epochs: int = 85,
        vae_epochs: int = 75,
    ):
        self.seed = seed
        t0 = time.perf_counter()

        if dataset is not None:
            self.dataset = dataset
        elif csv_path is not None:
            # An explicitly supplied CSV must never silently fall back to
            # synthetic data: that would mislabel the runtime mode.
            csv_file = Path(csv_path).expanduser()
            if not csv_file.exists():
                raise FileNotFoundError(f"SHADOVANE_CSV_PATH / csv_path not found: {csv_file}")
            self.dataset = load_real_drivaernet_csv(csv_file, seed=seed)
        else:
            self.dataset = generate_calibrated_synthetic_dataset(n_samples=n_synthetic, seed=seed)

        ds = self.dataset

        self.teacher = AeroSurrogateTeacher(seed=seed).fit(
            ds.X_train, ds.y_train,
            param_names=ds.param_names, param_means=ds.param_means, param_stds=ds.param_stds,
        )
        t_tr = self.teacher.predict(ds.X_train)
        t_va = self.teacher.predict(ds.X_val)
        t_te = self.teacher.predict(ds.X_test)

        self.teacher_val_metrics = compute_metrics(ds.y_val, t_va)
        self.teacher_test_metrics = compute_metrics(ds.y_test, t_te)

        self.student = StudentJudge(in_dim=ds.X_train.shape[1], seed=seed).fit_distilled(
            ds.X_train, t_tr, teacher=self.teacher, epochs=student_epochs, seed=seed
        )
        s_va = self.student.predict(ds.X_val)
        s_te = self.student.predict(ds.X_test)

        self.student_vs_teacher_val = compute_metrics(t_va, s_va)
        self.student_vs_teacher_test = compute_metrics(t_te, s_te)
        self.student_vs_true_test = compute_metrics(ds.y_test, s_te)

        self.generator = InverseGenerator(seed=seed).fit(
            ds.X_train, t_tr, self.student, epochs=vae_epochs, seed=seed
        )

        self.gate = ProofBoundGate(k_neighbors=5)
        self.calibration = self.gate.fit_and_calibrate(
            X_train=ds.X_train,
            X_val=ds.X_val,
            y_val=ds.y_val,
            teacher_val_pred=t_va,
            student_val_pred=s_va,
            X_test=ds.X_test,
            y_test=ds.y_test,
            teacher_test_pred=t_te,
            student_test_pred=s_te,
        )

        self.datumdual = DatumDualSolver(
            teacher=self.teacher,
            student=self.student,
            gate=self.gate,
            X_train=ds.X_train,
            y_train=ds.y_train,
            hardpoint_stds=ds.param_stds[:8],
        )
        self.marginforge = MarginForgeRanker(
            teacher=self.teacher,
            gate=self.gate,
            cfg=PerturbationConfig(),
            aero_names=ds.aero_names,
        )
        self.init_seconds = round(time.perf_counter() - t0, 3)

    @staticmethod
    def _summarize_vec(arr: np.ndarray) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "min": float(np.min(a)),
            "p25": float(np.quantile(a, 0.25)),
            "median": float(np.median(a)),
            "p75": float(np.quantile(a, 0.75)),
            "p95": float(np.quantile(a, 0.95)),
            "max": float(np.max(a)),
            "mean": float(np.mean(a)),
        }

    def run_safe_territory(
        self,
        target_cd: float = 0.22,
        body: str = "fastback",
        wheel: str = "WWC",
        hardpoints_physical: Optional[Dict[str, float]] = None,
        n_samples: int = 400,
        top_k: int = 8,
        compute_drag_tax: bool = True,
        include_geometry_checks: bool = True,
        seed: int = 42,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        if body not in BODY_STYLES:
            raise ValueError(f"Invalid body style {body!r}; expected {BODY_STYLES}")
        if wheel not in WHEEL_TYPES:
            raise ValueError(f"Invalid wheel type {wheel!r}; expected {WHEEL_TYPES}")

        # Real CSV hardpoints are morphing deltas, not config mm means. Default to dataset mean (h_norm=0).
        hp = {n: float(self.dataset.param_means[i]) for i, n in enumerate(self.dataset.hardpoint_names)} if self.dataset.runtime_mode == "REAL_DRIVAERNET_CSV" else default_hardpoints()
        if hardpoints_physical:
            for k, v in hardpoints_physical.items():
                if k in hp:
                    hp[k] = float(v)

        h_norm = physical_to_norm(hp, self.dataset.hardpoint_names, self.dataset.param_means[:8], self.dataset.param_stds[:8])
        cat = encode_categoricals(body, wheel)

        floor_est = self.datumdual.compute_floor(h_norm, body, wheel, seed=seed)
        drag_tax_items = (
            self.datumdual.compute_hardpoint_drag_tax(
                h_norm, body, wheel, seed=seed, base_aero_norm=floor_est.trust_region_aero_norm
            )
            if compute_drag_tax
            else []
        )

        aero_samples = self.generator.sample(
            target_cd=target_cd,
            hardpoints_norm=h_norm,
            cat_vec=cat,
            n_samples=n_samples,
            seed=seed,
            bias_correction=0.001,
        )
        if target_cd <= floor_est.conservative_floor_cd + 0.018:
            rng = np.random.default_rng(seed + 7)
            n_anchor = min(32, max(8, n_samples // 15))
            anchor_cloud = np.clip(
                floor_est.trust_region_aero_norm[None, :] + rng.normal(0.0, 0.25, size=(n_anchor, 15)),
                -2.2,
                2.2,
            )
            aero_samples[:n_anchor] = anchor_cloud

        X_gen = np.hstack(
            [
                np.repeat(h_norm[None, :], n_samples, axis=0),
                aero_samples,
                np.repeat(cat[None, :], n_samples, axis=0),
            ]
        )

        ens_cd = self.teacher.predict(X_gen)
        stu_cd = self.student.predict(X_gen)
        pb = self.gate.evaluate_batch(X_gen, ens_cd, stu_cd)

        gates = pb["gates"]
        dis = pb["disagreement"]
        oods = pb["ood"]
        c90_lo = pb["conformal_90_low"]
        c90_hi = pb["conformal_90_high"]
        c95_lo = pb["conformal_95_low"]
        c95_hi = pb["conformal_95_high"]

        gate_counts = {
            "ACCEPT": sum(1 for g in gates if g == "ACCEPT"),
            "VERIFY_CFD": sum(1 for g in gates if g == "VERIFY_CFD"),
            "REJECT": sum(1 for g in gates if g == "REJECT"),
        }

        target_err_ens = np.abs(ens_cd - target_cd)
        target_err_stu = np.abs(stu_cd - target_cd)

        shortlist_size = min(n_samples, max(36, top_k * 5))
        gate_pen = np.array([0.0 if g == "ACCEPT" else (0.0025 if g == "VERIFY_CFD" else 0.025) for g in gates])
        shortlist_idx = np.argsort(target_err_ens + gate_pen)[:shortlist_size]

        batch_margins = self.marginforge.score_batch(
            hardpoints_norm=h_norm,
            aero_batch=aero_samples[shortlist_idx],
            body=body,
            wheel=wheel,
            target_cd=target_cd,
            nominal_ensemble_cds=ens_cd[shortlist_idx],
            ood_distances=oods[shortlist_idx],
            seed=seed,
        )

        scored_pool: List[Dict[str, object]] = []
        for k_idx, idx in enumerate(shortlist_idx):
            i = int(idx)
            m = batch_margins[k_idx]
            aero_phys = norm_to_physical(
                aero_samples[i],
                self.dataset.aero_names,
                self.dataset.param_means[8:23],
                self.dataset.param_stds[8:23],
            )
            scored_pool.append(
                {
                    "index": i,
                    "ensemble_cd": float(ens_cd[i]),
                    "student_cd": float(stu_cd[i]),
                    "target_error_ensemble": float(target_err_ens[i]),
                    "disagreement": float(dis[i]),
                    "conformal_90": [float(c90_lo[i]), float(c90_hi[i])],
                    "conformal_95": [float(c95_lo[i]), float(c95_hi[i])],
                    "margin_survival": float(m.margin_survival),
                    "perturbation_cd_std": float(m.perturbation_cd_std),
                    "perturbation_cd_p95_degradation": float(m.perturbation_cd_p95_degradation),
                    "worst_case_cd": float(m.worst_case_cd),
                    "ood_distance": float(oods[i]),
                    "margin_score": float(m.margin_score),
                    "stability_score": float(m.stability_score),
                    "perturbation_mean_degradation": float(m.perturbation_mean_degradation),
                    "family_survival": {k: float(v) for k, v in m.family_survival.items()},
                    "gate": gates[i],
                    "gate_reason": self.gate.explain_gate(gates[i], float(dis[i]), float(oods[i])),
                    "cfd_verified": False,
                    "aero_norm": [float(v) for v in aero_samples[i]],
                    "aero_physical": aero_phys,
                }
            )

        top_candidates = self.marginforge.select_diverse_top_k(scored_pool, k=top_k)
        for rank, cand in enumerate(top_candidates, start=1):
            cand["rank"] = rank
            if include_geometry_checks:
                full_params = {**hp, **cand["aero_physical"]}
                mesh = build_parametric_car_shell(
                    full_params, body=body, wheel=wheel,
                    param_names=self.dataset.param_names,
                    param_means=self.dataset.param_means,
                    param_stds=self.dataset.param_stds,
                )
                cand["geometry_checks"] = mesh.quality.to_dict()

        scatter_n = min(n_samples, 220)
        rng_sc = np.random.default_rng(seed + 101)
        scatter_idx = np.unique(
            np.concatenate(
                [
                    np.array([c["index"] for c in top_candidates], dtype=int),
                    rng_sc.choice(n_samples, size=scatter_n, replace=False),
                ]
            )
        )[:240]
        territory_points = [
            {
                "index": int(i),
                "ood": round(float(oods[i]), 4),
                "ensemble_cd": round(float(ens_cd[i]), 5),
                "disagreement": round(float(dis[i]), 5),
                "gate": gates[i],
                "is_top": int(i) in {c["index"] for c in top_candidates},
            }
            for i in scatter_idx
        ]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        run_id = f"sv-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

        return {
            "meta": {
                "run_id": run_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "runtime_mode": self.dataset.runtime_mode,
                "dataset_source_note": self.dataset.source_note,
                "elapsed_ms": elapsed_ms,
                "cfd_verified": False,
                "links": PROJECT_LINKS,
            },
            "target_cd": float(target_cd),
            "body": body,
            "wheel": wheel,
            "hardpoints_physical": hp,
            "hardpoints_norm": [float(v) for v in h_norm],
            "datumdual": {
                "floor": floor_est.to_dict(),
                "target_reachable_in_trust_region": bool(target_cd >= floor_est.conservative_floor_cd),
                "target_reachable_conservative": bool(target_cd >= floor_est.conservative_floor_cd),
                "target_reachable_raw_floor": bool(target_cd >= floor_est.raw_floor_cd),
                "reachability_floor_cd": float(floor_est.conservative_floor_cd),
                "reachability_basis": "conservative_floor_cd = max(raw trust-region floor, empirical local q05 k=25)",
                "hardpoint_drag_tax": [it.to_dict() for it in drag_tax_items],
            },
            "generation": {
                "n": int(n_samples),
                "student_median_abs_error": float(np.median(target_err_stu)),
                "student_best_abs_error": float(np.min(target_err_stu)),
                "ensemble_median_abs_error": float(np.median(target_err_ens)),
                "ensemble_best_abs_error": float(np.min(target_err_ens)),
                "ensemble_mean_cd": float(np.mean(ens_cd)),
            },
            "trust": {
                "teacher_backend": self.teacher.backend,
                    "teacher_recipe": self.teacher.recipe,
                "teacher_metrics": {
                    "val": self.teacher_val_metrics.to_dict(),
                    "test": self.teacher_test_metrics.to_dict(),
                    "blend_weights": [float(w) for w in self.teacher.blend_weights],
                    "model_names": list(self.teacher.model_names),
                },
                "student_metrics": {
                    "vs_teacher_val_mae": float(self.student_vs_teacher_val.mae),
                    "vs_teacher_test_mae": float(self.student_vs_teacher_test.mae),
                    "vs_true_test_r2": float(self.student_vs_true_test.r2),
                    "vs_true_test_mae": float(self.student_vs_true_test.mae),
                },
                **self.calibration.to_dict(),
                "generated": {
                    "gate_counts": gate_counts,
                    "disagreement": self._summarize_vec(dis),
                    "ood": self._summarize_vec(oods),
                    "ensemble_cd": self._summarize_vec(ens_cd),
                },
            },
            "top_candidates": top_candidates,
            "territory_map": territory_points,
            "measured_reference": MEASURED_BENCHMARKS,
            "honesty": (
                "Tabular surrogate trust region only — NO CFD PROOF YET. "
                "ACCEPT means inside calibrated surrogate trust region (val q80 disagreement and 5-NN OOD), "
                "NOT verified by CFD or wind tunnel. Conservative floor = max(raw trust-region floor, "
                "empirical local q05 Cd from k=25 nearest same body/wheel train cars by hardpoints); "
                "reachability uses conservative floor. Raw below empirical support, or below 0.2055 "
                "for fastback WWC, sets floor_caution=true and VERIFY_CFD, certification_status=not_certified. "
                "MarginForge measures tabular parameter perturbation survival, "
                "not unsteady CFD cliffs. Parametric STL is a closed car-shell approximation, not Class-A CAD."
            ),
        }

    def build_candidate_mesh(
        self,
        hardpoints_physical: Dict[str, float],
        aero_physical: Dict[str, float],
        body: str,
        wheel: str,
    ) -> CarShellMesh:
        return build_parametric_car_shell(
            {**hardpoints_physical, **aero_physical},
            body=body,
            wheel=wheel,
            param_names=self.dataset.param_names,
            param_means=self.dataset.param_means,
            param_stds=self.dataset.param_stds,
        )
