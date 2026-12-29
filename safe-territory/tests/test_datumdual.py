"""Unit tests for DatumDual trust-region floor, reward-hacking veto, and hardpoint drag tax."""

from __future__ import annotations

import unittest
import numpy as np

from tests._fixture import get_test_engine
from shadovane_territory.datumdual import FloorEstimate


def _floor(floor_cd: float, gate: str, **kw) -> FloorEstimate:
    return FloorEstimate(
        trust_region_floor_cd=floor_cd,
        trust_region_student_cd=floor_cd,
        trust_region_disagreement=0.001,
        trust_region_ood=1.8,
        trust_region_gate=gate,
        trust_region_aero_norm=np.zeros(15, dtype=np.float64),
        unconstrained_student_cd=0.10,
        unconstrained_ensemble_cd=0.20,
        unconstrained_disagreement=0.10,
        unconstrained_ood=7.0,
        unconstrained_gate="REJECT",
        reward_hacking_caught=True,
        **kw,
    )


class TestDatumDual(unittest.TestCase):
    def test_floor_below_known_reference_is_verify_cfd_not_certified(self):
        # Measured fastback case: 0.20217 < known reference 0.2055.
        fl = _floor(0.20217, "ACCEPT")
        self.assertEqual(fl.trust_region_gate, "VERIFY_CFD")
        self.assertEqual(fl.gate_before_known_reference_floor_rule, "ACCEPT")
        self.assertTrue(fl.below_known_reference_floor)
        self.assertEqual(fl.known_reference_floor_cd, 0.2055)
        self.assertEqual(fl.certification_status, "not_certified")
        self.assertFalse(fl.cfd_verified)
        self.assertIn("not certified", fl.certification_note)
        d = fl.to_dict()
        self.assertEqual(d["trust_region_gate"], "VERIFY_CFD")
        self.assertEqual(d["certification_status"], "not_certified")
        self.assertTrue(d["below_known_reference_floor"])
        self.assertEqual(d["known_reference_floor_cd"], 0.2055)
        self.assertFalse(d["cfd_verified"])

    def test_conservative_floor_uses_empirical_q05_and_caution(self):
        fl = _floor(0.20217, "ACCEPT", empirical_local_min_cd=0.21031,
                    empirical_local_q05_cd=0.21088, empirical_neighbor_count=25)
        self.assertEqual(fl.raw_floor_cd, 0.20217)
        self.assertEqual(fl.conservative_floor_cd, 0.21088)
        self.assertTrue(fl.below_empirical_support)
        self.assertTrue(fl.floor_caution)
        self.assertEqual(fl.trust_region_gate, "VERIFY_CFD")
        d = fl.to_dict()
        self.assertEqual(d["conservative_floor_cd"], 0.21088)
        self.assertEqual(d["empirical_k"], 25)
        # Non-fastback/WWC: 0.2055 alone does not trigger caution if empirical supports it.
        fl2 = _floor(0.2040, "ACCEPT", body="notchback", wheel="WW",
                     empirical_local_min_cd=0.2000, empirical_local_q05_cd=0.2030,
                     empirical_neighbor_count=25)
        self.assertFalse(fl2.floor_caution)
        self.assertEqual(fl2.conservative_floor_cd, 0.2040)
        self.assertEqual(fl2.trust_region_gate, "ACCEPT")

    def test_floor_at_or_above_known_reference_keeps_gate_but_not_certified(self):
        for cd in (0.2055, 0.2100):
            fl = _floor(cd, "ACCEPT")
            self.assertEqual(fl.trust_region_gate, "ACCEPT")
            self.assertFalse(fl.below_known_reference_floor)
            # ACCEPT is trust region only, never CFD certification.
            self.assertEqual(fl.certification_status, "not_certified")
            self.assertFalse(fl.cfd_verified)

    def test_floor_in_trust_region_and_reward_hacking_caught(self):
        eng = get_test_engine()
        h_mean = np.zeros(8, dtype=np.float64)
        fl = eng.datumdual.compute_floor(h_mean, body="fastback", wheel="WWC", seed=42)
        self.assertGreater(fl.trust_region_floor_cd, 0.195)
        self.assertLess(fl.trust_region_floor_cd, 0.225)
        self.assertIn(fl.trust_region_gate, ("ACCEPT", "VERIFY_CFD"))
        self.assertTrue(fl.reward_hacking_caught)
        self.assertEqual(fl.unconstrained_gate, "REJECT")
        # Floor caution invariant, whichever side of 0.2055 this run lands.
        self.assertEqual(fl.certification_status, "not_certified")
        self.assertFalse(fl.cfd_verified)
        self.assertEqual(fl.known_reference_floor_cd, 0.2055)
        self.assertEqual(fl.empirical_neighbor_count, 25)
        self.assertEqual(fl.conservative_floor_cd, max(fl.raw_floor_cd, fl.empirical_local_q05_cd))
        if fl.floor_caution:
            self.assertEqual(fl.trust_region_gate, "VERIFY_CFD")
        if fl.trust_region_floor_cd < 0.2055:
            self.assertTrue(fl.below_known_reference_floor)
            self.assertTrue(fl.floor_caution)
            self.assertEqual(fl.trust_region_gate, "VERIFY_CFD")
        else:
            self.assertFalse(fl.below_known_reference_floor)

    def test_drag_tax_covers_all_8_hardpoints_with_physical_signs(self):
        eng = get_test_engine()
        h_mean = np.zeros(8, dtype=np.float64)
        tax = eng.datumdual.compute_hardpoint_drag_tax(h_mean, body="fastback", wheel="WWC", seed=42)
        self.assertEqual(len(tax), 8)
        for item in tax:
            self.assertTrue(np.isfinite(item.cd_per_step), item.name)
            self.assertTrue(np.isfinite(item.floor_plus), item.name)
            self.assertTrue(np.isfinite(item.floor_minus), item.name)
        if eng.dataset.runtime_mode != "REAL_DRIVAERNET_CSV":
            # Physical-sign assertions only hold for the calibrated synthetic
            # oracle. On the real CSV the hardpoints are morphing deltas and
            # the re-optimized tax signs are measured, not assumed (see
            # REAL_DATA_RESULTS.md drag-tax caution).
            by_name = {t.name: t for t in tax}
            # Taller roof and wider car should incur positive drag penalty
            self.assertGreater(by_name["a_car_roof_height"].cd_per_step, 0.0)
            self.assertGreater(by_name["a_car_width"].cd_per_step, 0.0)


if __name__ == "__main__":
    unittest.main()
