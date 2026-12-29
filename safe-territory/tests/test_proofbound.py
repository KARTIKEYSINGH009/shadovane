"""Unit tests for ProofBound gate, split-conformal intervals, and honesty invariants."""

from __future__ import annotations

import unittest
import numpy as np

from tests._fixture import get_test_engine
from shadovane_territory.config import KNOWN_REFERENCE_FLOOR_CD
from shadovane_territory.engine import SafeTerritoryEngine
from shadovane_territory.proofbound import (
    ProofBoundGate,
    apply_known_reference_floor_rule,
    finite_sample_conformal_quantile,
    floor_certification_note,
)


class TestProofBound(unittest.TestCase):
    def test_finite_sample_conformal_quantile_ordering_and_coverage(self):
        rng = np.random.default_rng(7)
        res = np.abs(rng.normal(0.0, 0.005, size=500))
        q90 = finite_sample_conformal_quantile(res, alpha=0.10)
        q95 = finite_sample_conformal_quantile(res, alpha=0.05)
        self.assertGreater(q95, q90)
        self.assertGreaterEqual(np.mean(res <= q90), 0.90)
        self.assertGreaterEqual(np.mean(res <= q95), 0.95)

    def test_gate_routing_boundaries(self):
        self.assertEqual(ProofBoundGate.route_single(0.001, 1.5, 0.002, 0.003, 2.0, 2.35), "ACCEPT")
        self.assertEqual(ProofBoundGate.route_single(0.0025, 1.5, 0.002, 0.003, 2.0, 2.35), "VERIFY_CFD")
        self.assertEqual(ProofBoundGate.route_single(0.001, 2.1, 0.002, 0.003, 2.0, 2.35), "VERIFY_CFD")
        self.assertEqual(ProofBoundGate.route_single(0.0035, 1.5, 0.002, 0.003, 2.0, 2.35), "REJECT")
        self.assertEqual(ProofBoundGate.route_single(0.001, 2.4, 0.002, 0.003, 2.0, 2.35), "REJECT")

    def test_known_reference_floor_rule_below_02055_is_verify_cfd_not_certified(self):
        self.assertEqual(KNOWN_REFERENCE_FLOOR_CD, 0.2055)
        # Measured fastback floor 0.20217 is below known 0.2055: CFD-verify.
        self.assertEqual(apply_known_reference_floor_rule("ACCEPT", 0.20217), "VERIFY_CFD")
        self.assertEqual(apply_known_reference_floor_rule("VERIFY_CFD", 0.20217), "VERIFY_CFD")
        self.assertEqual(apply_known_reference_floor_rule("REJECT", 0.20217), "REJECT")
        # At/above the reference the trust-region gate is unchanged.
        self.assertEqual(apply_known_reference_floor_rule("ACCEPT", 0.2055), "ACCEPT")
        self.assertEqual(apply_known_reference_floor_rule("ACCEPT", 0.2100), "ACCEPT")
        note = floor_certification_note(0.20217, "VERIFY_CFD", "ACCEPT")
        self.assertIn("0.20217", note)
        self.assertIn("0.2055", note)
        self.assertIn("VERIFY_CFD", note)
        self.assertIn("not certified", note)
        self.assertIn("certification_status=not_certified", note)

    def test_explicit_missing_csv_path_never_falls_back_to_synthetic(self):
        with self.assertRaises(FileNotFoundError):
            SafeTerritoryEngine(csv_path="/nonexistent/drivaer_missing.csv")

    def test_calibrated_engine_conformal_and_never_cfd_verified(self):
        eng = get_test_engine()
        cal = eng.calibration
        self.assertGreater(cal.q95_half_width, cal.q90_half_width)
        self.assertGreater(cal.test_coverage_90, 0.80)
        self.assertGreater(cal.test_coverage_95, 0.85)

        t_pred = eng.teacher.predict(eng.dataset.X_test[:20])
        s_pred = eng.student.predict(eng.dataset.X_test[:20])
        out = eng.gate.evaluate_batch(eng.dataset.X_test[:20], t_pred, s_pred)
        self.assertTrue(all(v is False for v in out["cfd_verified"]))
        self.assertTrue(np.all(out["conformal_95_low"] <= out["conformal_90_low"]))
        self.assertTrue(np.all(out["conformal_95_high"] >= out["conformal_90_high"]))


if __name__ == "__main__":
    unittest.main()
