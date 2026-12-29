"""End-to-end API tests: standalone HTTP server, FastAPI app, Pydantic schemas."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from tests._fixture import get_test_engine
from api.schemas import RunRequest
from api.service import WorkbenchService
from api.standalone_server import make_handler
from shadovane_territory.geometry import parse_binary_stl_stats


def assert_floor_caution(case: unittest.TestCase, floor: dict) -> None:
    """Floor below known reference 0.2055 must be VERIFY_CFD, not certified."""
    case.assertEqual(floor["known_reference_floor_cd"], 0.2055)
    case.assertEqual(floor["certification_status"], "not_certified")
    case.assertFalse(floor["cfd_verified"])
    case.assertIn("not certified", floor["certification_note"])
    case.assertEqual(floor["raw_floor_cd"], floor["trust_region_floor_cd"])
    case.assertEqual(floor["empirical_neighbor_count"], 25)
    case.assertAlmostEqual(
        floor["conservative_floor_cd"],
        max(floor["raw_floor_cd"], floor["empirical_local_q05_cd"]),
    )
    if floor["floor_caution"]:
        case.assertEqual(floor["trust_region_gate"], "VERIFY_CFD")
    if floor["trust_region_floor_cd"] < 0.2055:
        case.assertTrue(floor["below_known_reference_floor"])
        case.assertTrue(floor["floor_caution"])
        case.assertEqual(floor["trust_region_gate"], "VERIFY_CFD")
    else:
        case.assertFalse(floor["below_known_reference_floor"])


class TestWorkbenchAPI(unittest.TestCase):
    def _assert_floor_caution(self, floor: dict) -> None:
        assert_floor_caution(self, floor)

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.svc = WorkbenchService(runs_dir=cls._tmp.name)
        cls.svc._engine = get_test_engine()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.svc))
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def test_pydantic_schema_validation(self):
        req = RunRequest(target_cd=0.22, body="fastback", wheel="WWC", n_samples=120, top_k=4)
        self.assertEqual(req.target_cd, 0.22)
        with self.assertRaises(Exception):
            RunRequest(target_cd=0.05)

    def test_health_metadata_run_stl_and_reports(self):
        with urllib.request.urlopen(f"{self.base}/api/health") as r:
            health = json.loads(r.read().decode("utf-8"))
        self.assertEqual(health["status"], "ok")
        self.assertFalse(health["cfd_verified"])

        with urllib.request.urlopen(f"{self.base}/api/metadata") as r:
            meta = json.loads(r.read().decode("utf-8"))
        self.assertEqual(len(meta["hardpoints"]), 8)
        self.assertEqual(len(meta["aero_params"]), 15)
        self.assertEqual(meta["floor_certification"]["known_reference_floor_cd"], 0.2055)
        self.assertEqual(
            meta["floor_certification"]["certification_status_without_cfd"], "not_certified"
        )
        self.assertIn("VERIFY_CFD", meta["floor_certification"]["rule"])

        payload = json.dumps(
            {
                "target_cd": 0.22,
                "body": "fastback",
                "wheel": "WWC",
                "n_samples": 120,
                "top_k": 3,
                "compute_drag_tax": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/api/run",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            rep = json.loads(r.read().decode("utf-8"))

        run_id = rep["meta"]["run_id"]
        self.assertFalse(rep["meta"]["cfd_verified"])
        self.assertEqual(len(rep["top_candidates"]), 3)
        self.assertEqual(len(rep["datumdual"]["hardpoint_drag_tax"]), 8)
        self._assert_floor_caution(rep["datumdual"]["floor"])

        with urllib.request.urlopen(f"{self.base}/api/runs") as r:
            runs = json.loads(r.read().decode("utf-8"))["runs"]
        self.assertEqual(runs[0]["run_id"], run_id)
        self.assertEqual(runs[0]["floor_certification_status"], "not_certified")
        self.assertEqual(runs[0]["known_reference_floor_cd"], 0.2055)
        if runs[0]["below_known_reference_floor"]:
            self.assertEqual(runs[0]["floor_gate"], "VERIFY_CFD")

        # Download binary STL for rank #1
        with urllib.request.urlopen(f"{self.base}/api/runs/{run_id}/candidates/1/stl") as r:
            stl_bytes = r.read()
        stl_stats = parse_binary_stl_stats(stl_bytes)
        self.assertGreater(stl_stats["triangle_count"], 500)

        # Download Markdown and JSON reports
        with urllib.request.urlopen(f"{self.base}/api/runs/{run_id}/report.md") as r:
            md_txt = r.read().decode("utf-8")
        self.assertIn("NO CFD PROOF YET", md_txt)
        self.assertIn("DatumDual", md_txt)
        self.assertIn("Floor certification:** `not_certified`", md_txt)
        self.assertIn("0.2055", md_txt)
        self.assertIn("Conservative floor Cd", md_txt)
        self.assertIn("Empirical local support", md_txt)

        with urllib.request.urlopen(f"{self.base}/api/runs/{run_id}/report.json") as r:
            rep_json = json.loads(r.read().decode("utf-8"))
        self.assertEqual(rep_json["meta"]["run_id"], run_id)

        # Verify UI HTML serves cleanly on /
        with urllib.request.urlopen(f"{self.base}/") as r:
            html = r.read().decode("utf-8")
        self.assertIn("SHADOVANE", html)


class TestFastAPIWorkbench(unittest.TestCase):
    """FastAPI app (api/app.py) via TestClient, sharing the fixture engine."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient

        import api.app as app_module

        cls.app_module = app_module
        cls._tmp = tempfile.TemporaryDirectory()
        cls._prev_engine = app_module.service._engine
        cls._prev_runs_dir = app_module.service.runs_dir
        app_module.service._engine = get_test_engine()
        from pathlib import Path

        app_module.service.runs_dir = Path(cls._tmp.name)
        cls.client = TestClient(app_module.app)

    @classmethod
    def tearDownClass(cls):
        cls.app_module.service._engine = cls._prev_engine
        cls.app_module.service.runs_dir = cls._prev_runs_dir
        cls._tmp.cleanup()

    def test_fastapi_health_metadata_run_reports_and_validation(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertFalse(health.json()["cfd_verified"])

        meta = self.client.get("/api/metadata")
        self.assertEqual(meta.status_code, 200)
        meta_json = meta.json()
        self.assertEqual(len(meta_json["hardpoints"]), 8)
        self.assertEqual(len(meta_json["aero_params"]), 15)
        self.assertEqual(meta_json["floor_certification"]["known_reference_floor_cd"], 0.2055)
        self.assertIn("not certified", meta_json["floor_certification"]["rule"])

        run = self.client.post(
            "/api/run",
            json={
                "target_cd": 0.22,
                "body": "fastback",
                "wheel": "WWC",
                "n_samples": 120,
                "top_k": 3,
                "compute_drag_tax": False,
            },
        )
        self.assertEqual(run.status_code, 200, run.text)
        rep = run.json()
        run_id = rep["meta"]["run_id"]
        self.assertFalse(rep["meta"]["cfd_verified"])
        self.assertEqual(len(rep["top_candidates"]), 3)
        assert_floor_caution(self, rep["datumdual"]["floor"])
        self.assertIn("0.2055", rep["honesty"])
        self.assertIn("not_certified", rep["honesty"])

        runs = self.client.get("/api/runs")
        self.assertEqual(runs.status_code, 200)
        summaries = runs.json()["runs"]
        self.assertTrue(any(s["run_id"] == run_id for s in summaries))
        summary = next(s for s in summaries if s["run_id"] == run_id)
        self.assertEqual(summary["floor_certification_status"], "not_certified")
        if summary["below_known_reference_floor"]:
            self.assertEqual(summary["floor_gate"], "VERIFY_CFD")

        md = self.client.get(f"/api/runs/{run_id}/report.md")
        self.assertEqual(md.status_code, 200)
        self.assertIn("NO CFD PROOF YET", md.text)
        self.assertIn("Floor certification:** `not_certified`", md.text)

        stl = self.client.get(f"/api/runs/{run_id}/candidates/1/stl")
        self.assertEqual(stl.status_code, 200)
        self.assertGreater(parse_binary_stl_stats(stl.content)["triangle_count"], 500)

        index = self.client.get("/")
        self.assertEqual(index.status_code, 200)
        self.assertIn("SHADOVANE", index.text)

        invalid = self.client.post("/api/run", json={"target_cd": 0.05})
        self.assertEqual(invalid.status_code, 422)

        missing = self.client.get("/api/runs/no-such-run")
        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
