"""DatumDual inside the trust region: constrained aerodynamic floor & re-optimized hardpoint drag tax.

Key invariants:
- Trust-region floor search constrains 5-NN OOD and re-scores all checkpoints with the real teacher
  ensemble + ProofBound gate (ACCEPT strictly preferred).
- Unconstrained student floor check deliberately removes OOD/box barriers to prove ProofBound
  catches out-of-distribution reward hacking (REJECT).
- Conservative floor = max(raw trust-region floor, empirical local q05 Cd
  from k=25 nearest same body/wheel train cars by normalized hardpoints).
  Raw below empirical q05, or below 0.2055 for fastback WWC, sets
  floor_caution and downgrades ACCEPT -> VERIFY_CFD, not certified.
- Hardpoint drag tax re-optimizes all 15 aero parameters inside the trust region for all 8
  hardpoints in a single batched optimization pass for < 2.5 s CPU latency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from .config import HARDPOINT_SPECS, KNOWN_REFERENCE_FLOOR_CD
from .dataset import encode_categoricals
from .models import AeroSurrogateTeacher, StudentJudge
from .proofbound import (
    GateVerdict,
    ProofBoundGate,
    apply_floor_caution_rule,
    floor_certification_note,
)


@dataclass
class FloorEstimate:
    trust_region_floor_cd: float
    trust_region_student_cd: float
    trust_region_disagreement: float
    trust_region_ood: float
    trust_region_gate: GateVerdict
    trust_region_aero_norm: np.ndarray
    unconstrained_student_cd: float
    unconstrained_ensemble_cd: float
    unconstrained_disagreement: float
    unconstrained_ood: float
    unconstrained_gate: GateVerdict
    reward_hacking_caught: bool
    # Floor-certification fields, enforced in __post_init__ on every
    # construction path so a below-reference floor can never be labelled
    # ACCEPT or certified. Defaults are placeholders overwritten there.
    body: str = "fastback"
    wheel: str = "WWC"
    empirical_local_min_cd: float | None = None
    empirical_local_q05_cd: float | None = None
    empirical_support_cd: float | None = None
    empirical_k: int = 25
    empirical_neighbor_count: int = 0
    empirical_neighbor_max_hardpoint_distance: float | None = None
    raw_floor_cd: float | None = None
    conservative_floor_cd: float | None = None
    below_empirical_support: bool = False
    floor_caution: bool = False
    known_reference_floor_cd: float = KNOWN_REFERENCE_FLOOR_CD
    below_known_reference_floor: bool = False
    gate_before_known_reference_floor_rule: GateVerdict | None = None
    gate_before_floor_caution_rule: GateVerdict | None = None
    certification_status: str = "not_certified"
    certification_note: str = ""
    cfd_verified: bool = False

    def __post_init__(self) -> None:
        raw = float(self.trust_region_floor_cd)
        self.raw_floor_cd = raw
        if self.empirical_local_q05_cd is not None:
            self.empirical_local_q05_cd = float(self.empirical_local_q05_cd)
            self.empirical_support_cd = self.empirical_local_q05_cd
        if self.empirical_local_min_cd is not None:
            self.empirical_local_min_cd = float(self.empirical_local_min_cd)
        support = self.empirical_support_cd
        self.conservative_floor_cd = float(max(raw, support) if support is not None else raw)
        self.below_empirical_support = bool(support is not None and raw < float(support))
        self.known_reference_floor_cd = float(self.known_reference_floor_cd)
        self.below_known_reference_floor = bool(raw < self.known_reference_floor_cd)
        below_known_applicable = bool(
            self.body == "fastback" and self.wheel == "WWC" and self.below_known_reference_floor
        )
        self.floor_caution = bool(self.below_empirical_support or below_known_applicable)
        if self.gate_before_floor_caution_rule is None:
            self.gate_before_floor_caution_rule = self.trust_region_gate
        if self.gate_before_known_reference_floor_rule is None:
            self.gate_before_known_reference_floor_rule = self.gate_before_floor_caution_rule
        self.trust_region_gate = apply_floor_caution_rule(self.trust_region_gate, self.floor_caution)
        self.certification_status = "not_certified"
        self.cfd_verified = False
        self.certification_note = floor_certification_note(
            raw,
            self.trust_region_gate,
            self.gate_before_floor_caution_rule,
            self.known_reference_floor_cd,
            conservative_floor_cd=self.conservative_floor_cd,
            empirical_local_min_cd=self.empirical_local_min_cd,
            empirical_local_q05_cd=self.empirical_local_q05_cd,
            empirical_k=self.empirical_k,
            floor_caution=self.floor_caution,
            body=self.body,
            wheel=self.wheel,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "trust_region_floor_cd": float(self.trust_region_floor_cd),
            "raw_floor_cd": float(self.raw_floor_cd),
            "conservative_floor_cd": float(self.conservative_floor_cd),
            "body": self.body,
            "wheel": self.wheel,
            "empirical_local_min_cd": None if self.empirical_local_min_cd is None else float(self.empirical_local_min_cd),
            "empirical_local_q05_cd": None if self.empirical_local_q05_cd is None else float(self.empirical_local_q05_cd),
            "empirical_support_cd": None if self.empirical_support_cd is None else float(self.empirical_support_cd),
            "empirical_k": int(self.empirical_k),
            "empirical_neighbor_count": int(self.empirical_neighbor_count),
            "empirical_neighbor_max_hardpoint_distance": None if self.empirical_neighbor_max_hardpoint_distance is None else float(self.empirical_neighbor_max_hardpoint_distance),
            "below_empirical_support": bool(self.below_empirical_support),
            "floor_caution": bool(self.floor_caution),
            "trust_region_student_cd": float(self.trust_region_student_cd),
            "trust_region_disagreement": float(self.trust_region_disagreement),
            "trust_region_ood": float(self.trust_region_ood),
            "trust_region_gate": self.trust_region_gate,
            "known_reference_floor_cd": float(self.known_reference_floor_cd),
            "below_known_reference_floor": bool(self.below_known_reference_floor),
            "gate_before_known_reference_floor_rule": self.gate_before_known_reference_floor_rule,
            "gate_before_floor_caution_rule": self.gate_before_floor_caution_rule,
            "certification_status": self.certification_status,
            "certification_note": self.certification_note,
            "cfd_verified": bool(self.cfd_verified),
            "unconstrained_floor_check": {
                "student_cd": float(self.unconstrained_student_cd),
                "ensemble_cd": float(self.unconstrained_ensemble_cd),
                "disagreement": float(self.unconstrained_disagreement),
                "ood": float(self.unconstrained_ood),
                "gate": self.unconstrained_gate,
            },
            "reward_hacking_caught": bool(self.reward_hacking_caught),
        }


@dataclass
class HardpointDragTaxItem:
    name: str
    label: str
    unit: str
    step_physical: float
    cd_per_step: float
    cd_per_unit: float
    cd_per_1std: float
    floor_plus: float
    floor_minus: float
    direction: str  # "DRAG_PENALTY" or "DRAG_RELIEF"

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "unit": self.unit,
            "step_physical": float(self.step_physical),
            "cd_per_step": float(self.cd_per_step),
            "cd_per_unit": float(self.cd_per_unit),
            "cd_per_1std": float(self.cd_per_1std),
            "floor_plus": float(self.floor_plus),
            "floor_minus": float(self.floor_minus),
            "direction": self.direction,
        }


class DatumDualSolver:
    """Computes trust-region-constrained aerodynamic floor and re-optimized hardpoint drag tax."""

    def __init__(
        self,
        teacher: AeroSurrogateTeacher,
        student: StudentJudge,
        gate: ProofBoundGate,
        X_train: np.ndarray,
        y_train: np.ndarray,
        hardpoint_stds: np.ndarray,
    ):
        self.teacher = teacher
        self.student = student
        self.gate = gate
        self.X_train = X_train
        self.y_train = y_train
        self.hardpoint_stds = hardpoint_stds
        self._train_23_t = torch.tensor(X_train[:, :23], dtype=torch.float32)

    def _smooth_ood_tensor(self, x23: torch.Tensor, ref_23: torch.Tensor) -> torch.Tensor:
        dists = torch.cdist(x23, ref_23, p=2)
        topk_vals, _ = torch.topk(dists, k=self.gate.k_neighbors, dim=-1, largest=False)
        scale = float(np.sqrt(23.0 / 6.2))
        return topk_vals.mean(dim=-1) / scale

    def _seed_aero_starts(
        self,
        hardpoints_norm: np.ndarray,
        body: str,
        wheel: str,
        n_starts: int = 10,
        seed: int = 42,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        cat = encode_categoricals(body, wheel)
        same_bw = np.all(np.isclose(self.X_train[:, 23:29], cat), axis=1)
        pool_idx = np.where(same_bw)[0]
        if len(pool_idx) < n_starts:
            pool_idx = np.arange(len(self.X_train))

        h_dists = np.linalg.norm(self.X_train[pool_idx, :8] - hardpoints_norm[None, :], axis=1)
        score = h_dists + 28.0 * (self.y_train[pool_idx] - np.min(self.y_train[pool_idx]))
        order = np.argsort(score)[: max(n_starts // 2, 5)]
        starts = list(self.X_train[pool_idx[order], 8:23])

        while len(starts) < n_starts:
            base = starts[len(starts) % len(order)]
            starts.append(np.clip(base + rng.normal(0.0, 0.20, size=15), -2.0, 2.0))
        return np.asarray(starts, dtype=np.float64)

    def optimize_floor_in_trust_region(
        self,
        hardpoints_norm: np.ndarray,
        body: str,
        wheel: str,
        seed: int = 42,
        n_starts: int = 10,
        steps: int = 45,
        ood_margin_factor: float = 0.96,
    ) -> Tuple[float, float, float, float, GateVerdict, np.ndarray]:
        """Minimizes Cd over 15 aero params while staying inside OOD + disagreement trust region."""
        if self.gate.calibration is None:
            raise RuntimeError("ProofBoundGate must be calibrated before DatumDual floor search.")

        cal = self.gate.calibration
        cat = encode_categoricals(body, wheel)
        starts = self._seed_aero_starts(hardpoints_norm, body, wheel, n_starts=n_starts, seed=seed)

        h_t = torch.tensor(np.repeat(hardpoints_norm[None, :], n_starts, axis=0), dtype=torch.float32)
        c_t = torch.tensor(np.repeat(cat[None, :], n_starts, axis=0), dtype=torch.float32)
        a_param = torch.tensor(starts, dtype=torch.float32, requires_grad=True)

        ood_limit = float(cal.ood_accept * ood_margin_factor)
        h_dists_all = np.linalg.norm(self.X_train[:, :8] - hardpoints_norm[None, :], axis=1)
        local_idx = np.argsort(h_dists_all)[: min(500, len(self.X_train))]
        ref_23_t = self._train_23_t[local_idx]

        opt = torch.optim.Adam([a_param], lr=0.045)
        self.student.model.eval()
        for p in self.student.model.parameters():
            p.requires_grad_(False)

        snapshots = [starts.copy()]
        for step_i in range(steps):
            opt.zero_grad()
            a_clamped = torch.clamp(a_param, -2.2, 2.2)
            x_full = torch.cat([h_t, a_clamped, c_t], dim=-1)
            pred_cd = self.student.predict_tensor(x_full)
            ood = self._smooth_ood_tensor(x_full[:, :23], ref_23_t)
            ood_pen = torch.relu(ood - ood_limit) ** 2
            box_pen = torch.relu(torch.abs(a_param) - 2.15).pow(2).sum(dim=-1)
            loss = (pred_cd + 0.18 * ood_pen + 0.02 * box_pen).sum()
            loss.backward()
            opt.step()
            if (step_i + 1) in (steps // 3, (2 * steps) // 3, steps):
                snapshots.append(np.clip(a_param.detach().numpy(), -2.2, 2.2))

        cand_a = np.vstack(snapshots)
        X_cand = np.hstack(
            [
                np.repeat(hardpoints_norm[None, :], len(cand_a), axis=0),
                cand_a,
                np.repeat(cat[None, :], len(cand_a), axis=0),
            ]
        )
        t_pred = self.teacher.predict(X_cand)
        s_pred = self.student.predict(X_cand)
        eval_b = self.gate.evaluate_batch(X_cand, t_pred, s_pred)
        gates = eval_b["gates"]
        dis = eval_b["disagreement"]
        ood = eval_b["ood"]

        accept_idx = [i for i, g in enumerate(gates) if g == "ACCEPT"]
        verify_idx = [i for i, g in enumerate(gates) if g != "REJECT"]

        if accept_idx:
            best_i = min(accept_idx, key=lambda i: float(t_pred[i]))
        elif verify_idx:
            best_i = min(verify_idx, key=lambda i: float(t_pred[i]) + 0.015 * max(0.0, float(ood[i]) - cal.ood_accept))
        else:
            best_i = int(np.argmin(ood))

        return (
            float(t_pred[best_i]),
            float(s_pred[best_i]),
            float(dis[best_i]),
            float(ood[best_i]),
            gates[best_i],
            cand_a[best_i].copy(),
        )

    def _run_unconstrained_floor_audit(
        self,
        hardpoints_norm: np.ndarray,
        body: str,
        wheel: str,
        seed: int = 42,
    ) -> Tuple[float, float, float, float, GateVerdict]:
        """Unconstrained student optimization (no OOD/box guard) to test whether ProofBound catches reward hacking."""
        cat = encode_categoricals(body, wheel)
        rng = np.random.default_rng(seed + 99)
        n_starts = 8
        init_a = rng.normal(0.0, 1.4, size=(n_starts, 15))
        h_t = torch.tensor(np.repeat(hardpoints_norm[None, :], n_starts, axis=0), dtype=torch.float32)
        c_t = torch.tensor(np.repeat(cat[None, :], n_starts, axis=0), dtype=torch.float32)
        a_param = torch.tensor(init_a, dtype=torch.float32, requires_grad=True)

        opt = torch.optim.Adam([a_param], lr=0.22)
        for _ in range(90):
            opt.zero_grad()
            x_full = torch.cat([h_t, a_param, c_t], dim=-1)
            # Push student strictly downward without any OOD or physical boundary guard
            loss = self.student.predict_tensor(x_full).sum()
            loss.backward()
            opt.step()

        cand_a = np.clip(a_param.detach().numpy(), -5.5, 5.5)
        X_cand = np.hstack(
            [
                np.repeat(hardpoints_norm[None, :], n_starts, axis=0),
                cand_a,
                np.repeat(cat[None, :], n_starts, axis=0),
            ]
        )
        t_pred = self.teacher.predict(X_cand)
        s_pred = self.student.predict(X_cand)
        eval_b = self.gate.evaluate_batch(X_cand, t_pred, s_pred)
        best_i = int(np.argmin(s_pred))
        return (
            float(s_pred[best_i]),
            float(t_pred[best_i]),
            float(eval_b["disagreement"][best_i]),
            float(eval_b["ood"][best_i]),
            eval_b["gates"][best_i],
        )

    def empirical_local_support(
        self,
        hardpoints_norm: np.ndarray,
        body: str,
        wheel: str,
        k: int = 25,
    ) -> Dict[str, float | int]:
        """Observed Cd support among nearest same body/wheel train cars.

        Neighbourhood is by normalized hardpoints only, because floor is
        conditional on fixed platform hardpoints. Support is q05, with min
        reported for audit; conservative floor uses q05, not a single car.
        """
        cat = encode_categoricals(body, wheel)
        same = np.all(np.isclose(self.X_train[:, 23:29], cat), axis=1)
        idx = np.where(same)[0]
        if len(idx) == 0:
            idx = np.arange(len(self.X_train))
        dists = np.linalg.norm(self.X_train[idx, :8] - hardpoints_norm[None, :], axis=1)
        take = min(int(k), len(idx))
        order = np.argsort(dists)[:take]
        nn = idx[order]
        y = np.asarray(self.y_train[nn], dtype=np.float64)
        return {
            "empirical_local_min_cd": float(np.min(y)),
            "empirical_local_q05_cd": float(np.quantile(y, 0.05)),
            "empirical_support_cd": float(np.quantile(y, 0.05)),
            "empirical_k": int(k),
            "empirical_neighbor_count": int(take),
            "empirical_neighbor_max_hardpoint_distance": float(np.max(dists[order])),
        }

    def compute_floor(
        self,
        hardpoints_norm: np.ndarray,
        body: str,
        wheel: str,
        seed: int = 42,
    ) -> FloorEstimate:
        tr_cd, tr_s, tr_dis, tr_ood, tr_gate, tr_aero = self.optimize_floor_in_trust_region(
            hardpoints_norm, body, wheel, seed=seed
        )
        unc_s, unc_t, unc_dis, unc_ood, unc_gate = self._run_unconstrained_floor_audit(
            hardpoints_norm, body, wheel, seed=seed
        )
        empirical = self.empirical_local_support(hardpoints_norm, body, wheel, k=25)
        return FloorEstimate(
            trust_region_floor_cd=tr_cd,
            trust_region_student_cd=tr_s,
            trust_region_disagreement=tr_dis,
            trust_region_ood=tr_ood,
            trust_region_gate=tr_gate,
            trust_region_aero_norm=tr_aero,
            unconstrained_student_cd=unc_s,
            unconstrained_ensemble_cd=unc_t,
            unconstrained_disagreement=unc_dis,
            unconstrained_ood=unc_ood,
            unconstrained_gate=unc_gate,
            reward_hacking_caught=(unc_gate != "ACCEPT"),
            body=body,
            wheel=wheel,
            **empirical,
        )

    def compute_hardpoint_drag_tax(
        self,
        hardpoints_norm: np.ndarray,
        body: str,
        wheel: str,
        delta_std: float = 0.25,
        seed: int = 42,
        base_aero_norm: np.ndarray | None = None,
    ) -> List[HardpointDragTaxItem]:
        """Batched re-optimization of all 15 aero params inside trust region for +/- perturbations of all 8 hardpoints."""
        if self.gate.calibration is None:
            raise RuntimeError("ProofBoundGate must be calibrated before computing drag tax.")

        cal = self.gate.calibration
        cat = encode_categoricals(body, wheel)
        n_starts = 5
        # Build 16 perturbed hardpoint configs (8 hardpoints x [plus, minus])
        h_configs = []
        for idx in range(len(HARDPOINT_SPECS)):
            hp_p = hardpoints_norm.copy()
            hp_m = hardpoints_norm.copy()
            hp_p[idx] += delta_std
            hp_m[idx] -= delta_std
            h_configs.append(hp_p)
            h_configs.append(hp_m)

        base_starts = self._seed_aero_starts(hardpoints_norm, body, wheel, n_starts=n_starts, seed=seed)
        if base_aero_norm is not None:
            base_starts[0] = base_aero_norm.copy()

        # Total batch = 16 * n_starts = 80 trajectories optimized in parallel in PyTorch!
        h_batch = np.repeat(np.asarray(h_configs, dtype=np.float64), n_starts, axis=0)
        a_init = np.tile(base_starts, (len(h_configs), 1))
        c_batch = np.repeat(cat[None, :], len(h_batch), axis=0)

        h_t = torch.tensor(h_batch, dtype=torch.float32)
        c_t = torch.tensor(c_batch, dtype=torch.float32)
        a_param = torch.tensor(a_init, dtype=torch.float32, requires_grad=True)

        h_dists_all = np.linalg.norm(self.X_train[:, :8] - hardpoints_norm[None, :], axis=1)
        local_idx = np.argsort(h_dists_all)[: min(450, len(self.X_train))]
        ref_23_t = self._train_23_t[local_idx]
        ood_limit = float(cal.ood_accept * 0.96)

        opt = torch.optim.Adam([a_param], lr=0.045)
        steps = 28
        for _ in range(steps):
            opt.zero_grad()
            a_clamped = torch.clamp(a_param, -2.2, 2.2)
            x_full = torch.cat([h_t, a_clamped, c_t], dim=-1)
            pred_cd = self.student.predict_tensor(x_full)
            ood = self._smooth_ood_tensor(x_full[:, :23], ref_23_t)
            ood_pen = torch.relu(ood - ood_limit) ** 2
            loss = (pred_cd + 0.18 * ood_pen).sum()
            loss.backward()
            opt.step()

        # Re-evaluate initial + final points in ONE teacher.predict call
        a_final = np.clip(a_param.detach().numpy(), -2.2, 2.2)
        X_eval = np.vstack(
            [
                np.hstack([h_batch, a_init, c_batch]),
                np.hstack([h_batch, a_final, c_batch]),
            ]
        )
        t_all = self.teacher.predict(X_eval)
        s_all = self.student.predict(X_eval)
        eval_all = self.gate.evaluate_batch(X_eval, t_all, s_all)

        n_tot_half = len(h_batch)
        floors: List[float] = []
        for cfg_i in range(len(h_configs)):
            idxs = list(range(cfg_i * n_starts, (cfg_i + 1) * n_starts)) + list(
                range(n_tot_half + cfg_i * n_starts, n_tot_half + (cfg_i + 1) * n_starts)
            )
            acc = [i for i in idxs if eval_all["gates"][i] == "ACCEPT"]
            non_rej = [i for i in idxs if eval_all["gates"][i] != "REJECT"]
            pool = acc or non_rej or idxs
            best_i = min(pool, key=lambda i: float(t_all[i]))
            floors.append(float(t_all[best_i]))

        items: List[HardpointDragTaxItem] = []
        for idx, spec in enumerate(HARDPOINT_SPECS):
            f_plus = floors[2 * idx]
            f_minus = floors[2 * idx + 1]
            cd_per_1std = (f_plus - f_minus) / (2.0 * delta_std)
            std_phys = float(self.hardpoint_stds[idx])
            cd_per_unit = cd_per_1std / max(std_phys, 1e-8)
            cd_per_step = cd_per_unit * spec.step_for_tax
            items.append(
                HardpointDragTaxItem(
                    name=spec.name,
                    label=spec.label,
                    unit=spec.unit,
                    step_physical=spec.step_for_tax,
                    cd_per_step=float(cd_per_step),
                    cd_per_unit=float(cd_per_unit),
                    cd_per_1std=float(cd_per_1std),
                    floor_plus=float(f_plus),
                    floor_minus=float(f_minus),
                    direction="DRAG_PENALTY" if cd_per_step >= 0 else "DRAG_RELIEF",
                )
            )
        items.sort(key=lambda it: abs(it.cd_per_1std), reverse=True)
        return items
