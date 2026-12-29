"""Unit tests for OpenFOAM case preparation, yaw/ride-height sweeps, and coefficient.dat comparison."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "openfoam" / "scripts"))

from shadovane_territory.config import default_aero_params, default_hardpoints
from shadovane_territory.geometry import build_parametric_car_shell, write_stl_file
from prepare_case import prepare_openfoam_case
from run_sweep import build_sweep_suite
from compare_cfd import evaluate_case_dir, compare_sweep


class TestOpenFOAMPackage(unittest.TestCase):
    def test_prepare_case_sweep_and_compare_parser(self):
        params = {**default_hardpoints(), **default_aero_params()}
        mesh = build_parametric_car_shell(params, body="fastback", wheel="WWC")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            stl_p = write_stl_file(mesh, tmp_p / "cand.stl", binary=True)

            # 1. Single case prep + pending honesty status
            cdir = tmp_p / "case_single"
            m = prepare_openfoam_case(
                stl_path=stl_p,
                case_dir=cdir,
                yaw_deg=5.0,
                ride_delta_mm=-15.0,
                target_cd=0.22,
                predicted_cd=0.2205,
                conformal_90=[0.209, 0.232],
            )
            self.assertFalse(m["cfd_executed"])
            self.assertTrue((cdir / "Allrun.sh").exists())
            self.assertTrue((cdir / "constant" / "triSurface" / "carBody.stl").exists())
            self.assertNotIn("__UX__", (cdir / "0" / "U").read_text(encoding="utf-8"))
            self.assertNotIn("__A_REF__", (cdir / "system" / "controlDict").read_text(encoding="utf-8"))

            pending = evaluate_case_dir(cdir)
            self.assertEqual(pending["status"], "PENDING_CFD")
            self.assertFalse(pending["cfd_verified"])

            # 2. Simulate real OpenFOAM forceCoeffs output file to verify parser math
            post = cdir / "postProcessing" / "forceCoeffs1" / "0"
            post.mkdir(parents=True, exist_ok=True)
            dat_lines = [
                "# Time Cd Cs Cl",
                "100 0.2450 0.001 -0.05",
                "200 0.2280 0.001 -0.04",
                "300 0.2230 0.001 -0.04",
                "400 0.2220 0.001 -0.04",
                "500 0.2215 0.001 -0.04",
            ]
            (post / "coefficient.dat").write_text(chr(10).join(dat_lines) + chr(10), encoding="utf-8")
            parsed = evaluate_case_dir(cdir)
            self.assertEqual(parsed["status"], "CFD_COMPLETED")
            self.assertTrue(parsed["cfd_verified"])
            self.assertAlmostEqual(parsed["cfd_cd"], 0.2215, places=4)
            self.assertTrue(parsed["within_conformal_90"])

            # 3. Sweep generation (2 yaws x 2 rides = 4 cases)
            sdir = tmp_p / "sweep"
            sw = build_sweep_suite(stl_p, sdir, yaw_angles=(0.0, 5.0), ride_deltas_mm=(-20.0, 0.0))
            self.assertEqual(sw["n_cases"], 4)
            self.assertTrue((sdir / "run_all_cases.sh").exists())
            cmp_res = compare_sweep(sdir)
            self.assertEqual(cmp_res["total_cases"], 4)
            self.assertEqual(cmp_res["pending_cases"], 4)


if __name__ == "__main__":
    unittest.main()
