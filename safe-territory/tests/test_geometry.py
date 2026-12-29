"""Unit tests for 23-parameter parametric car shell, watertight/manifold/self-intersection checks, and STL export."""

from __future__ import annotations

import unittest

from shadovane_territory.config import BODY_STYLES, default_aero_params, default_hardpoints
from shadovane_territory.geometry import (
    build_parametric_car_shell,
    export_stl_bytes,
    parse_binary_stl_stats,
)


class TestGeometry(unittest.TestCase):
    def test_all_body_styles_watertight_manifold_zero_self_intersections(self):
        params = {**default_hardpoints(), **default_aero_params()}
        for body in BODY_STYLES:
            mesh = build_parametric_car_shell(params, body=body, wheel="WWC")
            q = mesh.quality
            self.assertTrue(q.is_watertight, f"{body} not watertight")
            self.assertTrue(q.is_manifold, f"{body} not manifold")
            self.assertEqual(q.euler_characteristic, 2, f"{body} Euler != 2")
            self.assertEqual(q.boundary_edges, 0)
            self.assertEqual(q.non_manifold_edges, 0)
            self.assertEqual(q.winding_inconsistencies, 0)
            self.assertEqual(q.self_intersection_pairs, 0)
            self.assertGreater(q.signed_volume_m3, 3.0)
            self.assertTrue(q.dimensions_pass)
            self.assertTrue(q.all_checks_pass)

    def test_binary_and_ascii_stl_roundtrip(self):
        params = {**default_hardpoints(), **default_aero_params()}
        params["a_car_length"] = 4720.0
        params["a_car_width"] = 1810.0
        params["a_car_roof_height"] = 1390.0
        mesh = build_parametric_car_shell(params, body="fastback", wheel="WWC")

        bin_bytes = export_stl_bytes(mesh, binary=True)
        stats = parse_binary_stl_stats(bin_bytes)
        self.assertEqual(stats["triangle_count"], mesh.quality.triangle_count)
        length_m = stats["bbox_max_m"][0] - stats["bbox_min_m"][0]
        width_m = stats["bbox_max_m"][1] - stats["bbox_min_m"][1]
        self.assertAlmostEqual(length_m, 4.720, places=3)
        self.assertAlmostEqual(width_m, 1.810, places=3)

        ascii_bytes = export_stl_bytes(mesh, binary=False)
        self.assertTrue(ascii_bytes.startswith(b"solid shadovane_fastback_WWC"))
        self.assertIn(b"endsolid shadovane_fastback_WWC", ascii_bytes)


if __name__ == "__main__":
    unittest.main()


class TestRealGeometryMapping(unittest.TestCase):
    def test_every_real_param_moves_shell_no_clipping(self):
        import numpy as np
        from shadovane_territory.config import HARDPOINT_NAMES, REAL_AERO_PARAM_NAMES
        names = list(HARDPOINT_NAMES) + list(REAL_AERO_PARAM_NAMES)
        means = np.zeros(23); stds = np.ones(23) * 10.0
        # Greenhouse raw scale is large in CSV; std supplied by dataset in real use.
        stds[3] = 100.0
        base = {n: 0.0 for n in names}
        m0 = build_parametric_car_shell(base, body="fastback", wheel="WWC",
            param_names=names, param_means=means, param_stds=stds)
        self.assertEqual(m0.quality.mapping_mode, "real_drivaer_delta")
        self.assertEqual(len(m0.quality.params_used), 23)
        self.assertEqual(m0.quality.clipped_params, [])
        self.assertTrue(m0.quality.all_checks_pass)
        for i, n in enumerate(names):
            q = dict(base); q[n] += float(stds[i])
            m = build_parametric_car_shell(q, body="fastback", wheel="WWC",
                param_names=names, param_means=means, param_stds=stds)
            d = float(np.max(np.linalg.norm(m.vertices - m0.vertices, axis=1)))
            self.assertGreater(d, 1e-4, f"{n} did not move shell")
            self.assertTrue(m.quality.all_checks_pass, n)
