"""Unit tests for MarginForge v1 perturbation scoring, diversity selection, and unseen predictiveness."""

from __future__ import annotations

import unittest
import numpy as np

from tests._fixture import get_test_engine
from shadovane_territory.dataset import encode_categoricals


class TestMarginForge(unittest.TestCase):
    def test_margin_score_bounds_and_diversity_selection(self):
        eng = get_test_engine()
        rep = eng.run_safe_territory(
            target_cd=0.22,
            body="fastback",
            wheel="WWC",
            n_samples=120,
            top_k=5,
            compute_drag_tax=False,
            include_geometry_checks=False,
            seed=42,
        )
        cands = rep["top_candidates"]
        self.assertEqual(len(cands), 5)
        for c in cands:
            self.assertGreaterEqual(c["margin_survival"], 0.0)
            self.assertLessEqual(c["margin_survival"], 1.0)
            self.assertGreaterEqual(c["margin_score"], 0.0)
            self.assertLessEqual(c["margin_score"], 1.0)
            self.assertFalse(c["cfd_verified"])
            self.assertGreaterEqual(c["stability_score"], 0.0)
            self.assertLessEqual(c["stability_score"], 1.0)
            self.assertEqual(len(c["family_survival"]), 6)

        # Top candidates must be distinct in 15D aero space
        vecs = np.array([c["aero_norm"] for c in cands])
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                self.assertGreater(float(np.linalg.norm(vecs[i] - vecs[j])), 1e-4)

    def test_unseen_perturbation_predictiveness(self):
        eng = get_test_engine()
        h_mean = np.zeros(8, dtype=np.float64)
        cat = encode_categoricals("fastback", "WWC")
        pool = eng.generator.sample(0.22, h_mean, cat, n_samples=32, seed=11, temperature=1.2)
        res = eng.marginforge.validate_unseen_perturbation_predictiveness(
            hardpoints_norm=h_mean,
            aero_candidates=pool,
            body="fastback",
            wheel="WWC",
            target_cd=0.22,
            seed=11,
        )
        self.assertEqual(res["n_evaluated"], 32)
        self.assertGreaterEqual(res["spearman_margin_vs_stability"], -1.0)
        self.assertLessEqual(res["spearman_margin_vs_stability"], 1.0)
        self.assertEqual(res["n_unseen_perturbations"], 96)
        self.assertEqual(len(res["spearman_bootstrap_95ci"]), 2)


if __name__ == "__main__":
    unittest.main()
