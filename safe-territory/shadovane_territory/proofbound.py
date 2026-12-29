"""ProofBound trust-region gate: split-conformal intervals, 5-NN OOD distance, student-ensemble disagreement.

Hard honesty invariants:
- Gate verdicts are ACCEPT / VERIFY_CFD / REJECT.
- ACCEPT strictly means inside the calibrated surrogate trust region (val q80 on both disagreement and OOD).
- ACCEPT NEVER means CFD-verified. No candidate is marked cfd_verified=True without real CFD output.
- Floor caution: a raw trust-region floor below empirical local support
  (q05 Cd of k=25 nearest same body/wheel train cars by hardpoints), or below
  0.2055 for fastback WWC, is VERIFY_CFD and not certified. Conservative
  floor = max(raw floor, empirical q05 support).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .config import KNOWN_REFERENCE_FLOOR_CD

GateVerdict = Literal["ACCEPT", "VERIFY_CFD", "REJECT"]


def apply_floor_caution_rule(gate: GateVerdict, floor_caution: bool) -> GateVerdict:
    """Downgrade ACCEPT to VERIFY_CFD when floor lacks empirical support."""
    return "VERIFY_CFD" if floor_caution and gate == "ACCEPT" else gate


def apply_known_reference_floor_rule(
    gate: GateVerdict,
    floor_cd: float,
    known_reference_floor_cd: float = KNOWN_REFERENCE_FLOOR_CD,
) -> GateVerdict:
    """Backward-compatible known-reference-only downgrade."""
    return apply_floor_caution_rule(gate, float(floor_cd) < float(known_reference_floor_cd))


def floor_certification_note(
    floor_cd: float,
    gate: GateVerdict,
    gate_before_rule: GateVerdict,
    known_reference_floor_cd: float = KNOWN_REFERENCE_FLOOR_CD,
    *,
    conservative_floor_cd: float | None = None,
    empirical_local_min_cd: float | None = None,
    empirical_local_q05_cd: float | None = None,
    empirical_k: int | None = None,
    floor_caution: bool = False,
    body: str = "fastback",
    wheel: str = "WWC",
) -> str:
    """Human wording for floor certification status (always not certified)."""
    conservative = float(floor_cd if conservative_floor_cd is None else conservative_floor_cd)
    empirical = ""
    if empirical_local_q05_cd is not None:
        empirical = (
            f" Empirical local support from k={empirical_k} nearest same body/wheel "
            f"train cars by hardpoints: min {float(empirical_local_min_cd):.5f}, "
            f"q05 {float(empirical_local_q05_cd):.5f}; conservative floor "
            f"max(raw, q05) = {conservative:.5f}."
        )
    reasons = []
    if empirical_local_q05_cd is not None and float(floor_cd) < float(empirical_local_q05_cd):
        reasons.append("below empirical local q05 support")
    if body == "fastback" and wheel == "WWC" and float(floor_cd) < float(known_reference_floor_cd):
        reasons.append(f"below fastback WWC known reference {float(known_reference_floor_cd):.4f}")
    if floor_caution or reasons:
        return (
            f"Raw floor Cd {float(floor_cd):.5f} is " + " and ".join(reasons or ["under floor caution"]) +
            f": floor_caution=true, labelled {gate} (CFD-verify), not certified "
            f"(certification_status=not_certified), until real CFD verifies it. "
            f"Gate before floor-caution rule was {gate_before_rule}." + empirical
        )
    return (
        f"Raw floor Cd {float(floor_cd):.5f}; conservative floor {conservative:.5f}. "
        "Floor is not certified and not CFD-certified "
        "(certification_status=not_certified): no CFD proof yet. ACCEPT, if "
        "shown, means inside the surrogate trust region only." + empirical
    )


@dataclass
class ProofBoundCalibration:
    q90_half_width: float
    q95_half_width: float
    test_coverage_90: float
    test_coverage_95: float
    disagreement_accept: float
    disagreement_verify: float
    ood_accept: float
    ood_verify: float
    heldout_gate_counts: Dict[str, int]
    heldout_teacher_mae_by_gate: Dict[str, float]
    calibration_note: str = "val split q80 accept / q95 reject on both disagreement and 5-NN OOD"

    def to_dict(self) -> Dict[str, object]:
        return {
            "conformal": {
                "calibration_split": "val",
                "q90_half_width": float(self.q90_half_width),
                "q95_half_width": float(self.q95_half_width),
                "interval_width_90": float(2.0 * self.q90_half_width),
                "interval_width_95": float(2.0 * self.q95_half_width),
                "test_coverage_90": float(self.test_coverage_90),
                "test_coverage_95": float(self.test_coverage_95),
            },
            "thresholds": {
                "disagreement_accept": float(self.disagreement_accept),
                "disagreement_verify": float(self.disagreement_verify),
                "ood_accept": float(self.ood_accept),
                "ood_verify": float(self.ood_verify),
                "calibration": self.calibration_note,
            },
            "heldout_test": {
                "gate_counts": dict(self.heldout_gate_counts),
                "teacher_mae_by_gate": {k: float(v) for k, v in self.heldout_teacher_mae_by_gate.items()},
            },
        }


def finite_sample_conformal_quantile(abs_residuals: np.ndarray, alpha: float) -> float:
    """Exact split-conformal finite-sample quantile: ceil((n + 1) * (1 - alpha)) / n."""
    r = np.sort(np.asarray(abs_residuals, dtype=np.float64))
    n = len(r)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty residuals.")
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(r, level, method="higher"))


class ProofBoundGate:
    """Calibrated trust-region gate combining split-conformal, 5-NN OOD, and student-ensemble disagreement."""

    def __init__(self, k_neighbors: int = 5):
        self.k_neighbors = k_neighbors
        self.nn_model: NearestNeighbors | None = None
        self.train_num_23: np.ndarray | None = None
        self.calibration: ProofBoundCalibration | None = None

    def fit_and_calibrate(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        teacher_val_pred: np.ndarray,
        student_val_pred: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        teacher_test_pred: np.ndarray,
        student_test_pred: np.ndarray,
    ) -> ProofBoundCalibration:
        self.train_num_23 = np.asarray(X_train[:, :23], dtype=np.float64)
        self.nn_model = NearestNeighbors(n_neighbors=self.k_neighbors, metric="euclidean")
        self.nn_model.fit(self.train_num_23)

        val_abs_res = np.abs(y_val - teacher_val_pred)
        q90 = finite_sample_conformal_quantile(val_abs_res, alpha=0.10)
        q95 = finite_sample_conformal_quantile(val_abs_res, alpha=0.05)

        test_abs_res = np.abs(y_test - teacher_test_pred)
        cov90 = float(np.mean(test_abs_res <= q90))
        cov95 = float(np.mean(test_abs_res <= q95))

        val_dis = np.abs(student_val_pred - teacher_val_pred)
        val_ood = self.compute_ood_distance(X_val)

        d_acc = float(np.quantile(val_dis, 0.80))
        d_ver = float(np.quantile(val_dis, 0.95))
        ood_acc = float(np.quantile(val_ood, 0.80))
        ood_ver = float(np.quantile(val_ood, 0.95))

        test_dis = np.abs(student_test_pred - teacher_test_pred)
        test_ood = self.compute_ood_distance(X_test)
        test_gates = [
            self.route_single(float(d), float(o), d_acc, d_ver, ood_acc, ood_ver)
            for d, o in zip(test_dis, test_ood)
        ]

        counts: Dict[str, int] = {"ACCEPT": 0, "VERIFY_CFD": 0, "REJECT": 0}
        mae_by_gate: Dict[str, float] = {}
        for g in ("ACCEPT", "VERIFY_CFD", "REJECT"):
            mask = np.array([tg == g for tg in test_gates], dtype=bool)
            counts[g] = int(np.sum(mask))
            mae_by_gate[g] = float(np.mean(test_abs_res[mask])) if np.any(mask) else 0.0

        self.calibration = ProofBoundCalibration(
            q90_half_width=q90,
            q95_half_width=q95,
            test_coverage_90=cov90,
            test_coverage_95=cov95,
            disagreement_accept=d_acc,
            disagreement_verify=d_ver,
            ood_accept=ood_acc,
            ood_verify=ood_ver,
            heldout_gate_counts=counts,
            heldout_teacher_mae_by_gate=mae_by_gate,
        )
        return self.calibration

    def compute_ood_distance(self, X: np.ndarray) -> np.ndarray:
        if self.nn_model is None:
            raise RuntimeError("ProofBoundGate must be fitted before computing OOD distance.")
        X23 = np.atleast_2d(np.asarray(X, dtype=np.float64))[:, :23]
        dists, _ = self.nn_model.kneighbors(X23, n_neighbors=self.k_neighbors)
        raw_mean = np.mean(dists, axis=1)
        return raw_mean / np.sqrt(23.0 / 6.2)

    @staticmethod
    def route_single(
        disagreement: float,
        ood_distance: float,
        d_acc: float,
        d_ver: float,
        ood_acc: float,
        ood_ver: float,
    ) -> GateVerdict:
        if disagreement > d_ver or ood_distance > ood_ver:
            return "REJECT"
        if disagreement <= d_acc and ood_distance <= ood_acc:
            return "ACCEPT"
        return "VERIFY_CFD"

    def evaluate_batch(
        self,
        X: np.ndarray,
        teacher_pred: np.ndarray,
        student_pred: np.ndarray,
    ) -> Dict[str, object]:
        if self.calibration is None:
            raise RuntimeError("ProofBoundGate is not calibrated.")
        cal = self.calibration
        dis = np.abs(student_pred - teacher_pred)
        ood = self.compute_ood_distance(X)
        gates: List[GateVerdict] = [
            self.route_single(
                float(d),
                float(o),
                cal.disagreement_accept,
                cal.disagreement_verify,
                cal.ood_accept,
                cal.ood_verify,
            )
            for d, o in zip(dis, ood)
        ]
        c90_lo = teacher_pred - cal.q90_half_width
        c90_hi = teacher_pred + cal.q90_half_width
        c95_lo = teacher_pred - cal.q95_half_width
        c95_hi = teacher_pred + cal.q95_half_width
        return {
            "disagreement": dis,
            "ood": ood,
            "gates": gates,
            "conformal_90_low": c90_lo,
            "conformal_90_high": c90_hi,
            "conformal_95_low": c95_lo,
            "conformal_95_high": c95_hi,
            "cfd_verified": [False] * len(gates),
        }

    def explain_gate(self, gate: GateVerdict, disagreement: float, ood_distance: float) -> str:
        if self.calibration is None:
            return "Uncalibrated"
        c = self.calibration
        if gate == "ACCEPT":
            return (
                f"Inside surrogate trust region only (disagreement {disagreement:.5f} <= {c.disagreement_accept:.5f}, "
                f"OOD {ood_distance:.3f} <= {c.ood_accept:.3f}). Not CFD-verified."
            )
        if gate == "REJECT":
            reasons = []
            if disagreement > c.disagreement_verify:
                reasons.append(f"disagreement {disagreement:.5f} > {c.disagreement_verify:.5f}")
            if ood_distance > c.ood_verify:
                reasons.append(f"OOD {ood_distance:.3f} > {c.ood_verify:.3f}")
            return "Rejected as outside trust region (" + "; ".join(reasons) + ")."
        return (
            f"Borderline trust region (disagreement {disagreement:.5f}, OOD {ood_distance:.3f}); "
            "route to OpenFOAM CFD verification."
        )
