"""Production hardening tests: validation, settings, saved runs, HTTP guards."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from api.schemas import GeometryExportRequest, RunRequest
from api.service import WorkbenchService, validate_run_id, validate_run_inputs
from api.settings import Settings
from api.standalone_server import make_handler
from shadovane_territory.config import default_aero_params, default_hardpoints


class TestProductionValidation(unittest.TestCase):
    def test_schema_rejects_unknown_and_nonfinite(self):
        with self.assertRaises(Exception):
            RunRequest(target_cd=0.22, unexpected=True)
        with self.assertRaises(Exception):
            RunRequest(hardpoints={"unknown": 1.0})
        with self.assertRaises(Exception):
            RunRequest(hardpoints={"a_car_length": float("inf")})
        with self.assertRaises(Exception):
            RunRequest(n_samples=60, top_k=12, seed=-1)

    def test_geometry_schema_requires_exact_maps(self):
        req = GeometryExportRequest(
            hardpoints=default_hardpoints(),
            aero_params=default_aero_params(),
        )
        self.assertEqual(len(req.hardpoints), 8)
        self.assertEqual(len(req.aero_params), 15)
        bad = default_aero_params()
        bad.pop(next(iter(bad)))
        with self.assertRaises(Exception):
            GeometryExportRequest(hardpoints=default_hardpoints(), aero_params=bad)

    def test_service_validation_rejects_bool_numbers_and_unknown_hardpoint(self):
        base = dict(
            target_cd=0.22,
            body="fastback",
            wheel="WWC",
            hardpoints=None,
            n_samples=120,
            top_k=3,
            compute_drag_tax=True,
            seed=42,
        )
        self.assertEqual(validate_run_inputs(**base)["target_cd"], 0.22)
        with self.assertRaises(ValueError):
            validate_run_inputs(**{**base, "n_samples": True})
        with self.assertRaises(ValueError):
            validate_run_inputs(**{**base, "hardpoints": {"nope": 1.0}})
        with self.assertRaises(ValueError):
            validate_run_inputs(**{**base, "compute_drag_tax": "yes"})

    def test_run_id_traversal_rejected(self):
        self.assertEqual(validate_run_id("sv-20261230-abc_123"), "sv-20261230-abc_123")
        for bad in ("../secret", "..\\secret", "/tmp/x", "", "a/b", "a.json"):
            with self.assertRaises(ValueError):
                validate_run_id(bad)

    def test_settings_env_and_production_cors_guard(self):
        env = {
            "SHADOVANE_ENV": "production",
            "SHADOVANE_PORT": "9000",
            "SHADOVANE_CORS_ORIGINS": "https://example.com",
            "SHADOVANE_MAX_SAVED_RUNS": "25",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = Settings.from_env()
        self.assertEqual(cfg.port, 9000)
        self.assertEqual(cfg.cors_origins, ("https://example.com",))
        self.assertEqual(cfg.max_saved_runs, 25)
        with patch.dict(
            os.environ,
            {"SHADOVANE_ENV": "production", "SHADOVANE_CORS_ORIGINS": "*"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                Settings.from_env()


class TestSavedRuns(unittest.TestCase):
    def test_disk_runs_list_after_restart_and_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            svc = WorkbenchService(runs_dir=tmp, max_saved_runs=2)
            for index in range(3):
                run_id = f"sv-test-{index}"
                report = {
                    "meta": {
                        "run_id": run_id,
                        "timestamp_utc": f"2026-12-30T00:00:0{index}Z",
                        "runtime_mode": "CALIBRATED_SYNTHETIC_LOCAL",
                    },
                    "target_cd": 0.22,
                    "body": "fastback",
                    "wheel": "WWC",
                    "datumdual": {
                        "floor": {
                            "raw_floor_cd": 0.20217,
                            "trust_region_floor_cd": 0.20217,
                            "conservative_floor_cd": 0.21088,
                            "empirical_local_min_cd": 0.21031,
                            "empirical_local_q05_cd": 0.21088,
                            "floor_caution": True,
                            "trust_region_gate": "VERIFY_CFD",
                            "known_reference_floor_cd": 0.2055,
                            "below_known_reference_floor": True,
                            "certification_status": "not_certified",
                        }
                    },
                    "trust": {"generated": {"gate_counts": {"ACCEPT": 1, "VERIFY_CFD": 2, "REJECT": 0}}},
                }
                svc._runs[run_id] = report
                svc._persist_run(run_id, report)

            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 2)
            restarted = WorkbenchService(runs_dir=tmp, max_saved_runs=2)
            summaries = restarted.list_runs()
            self.assertEqual([s["run_id"] for s in summaries], ["sv-test-2", "sv-test-1"])
            self.assertEqual(summaries[0]["floor_gate"], "VERIFY_CFD")
            self.assertFalse(summaries[0]["cfd_verified"])


class TestStandaloneGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.svc = WorkbenchService(runs_dir=cls._tmp.name)
        cls.settings = Settings(
            cors_origins=("http://localhost:8000",),
            max_request_bytes=128,
            rate_limit_per_minute=100,
        )
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.svc, cls.settings))
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def test_health_version_ready_and_security_headers(self):
        with urllib.request.urlopen(f"{self.base}/api/health") as response:
            payload = json.loads(response.read())
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["version"], "1.0.0")
            self.assertFalse(payload["engine_ready"])
            self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
            self.assertTrue(response.headers["X-Request-ID"])
        with urllib.request.urlopen(f"{self.base}/api/version") as response:
            self.assertEqual(json.loads(response.read())["api_version"], "1")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{self.base}/api/ready")
        self.assertEqual(ctx.exception.code, 503)

    def test_invalid_post_and_traversal(self):
        request = urllib.request.Request(
            f"{self.base}/api/run",
            data=b'{"target_cd":0.22,"unknown":1}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request)
        self.assertEqual(ctx.exception.code, 400)

        request = urllib.request.Request(
            f"{self.base}/api/run",
            data=b"x" * 129,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request)
        self.assertEqual(ctx.exception.code, 413)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{self.base}/api/runs/..%2Fsecret")
        self.assertEqual(ctx.exception.code, 404)


class TestFastAPIGuards(unittest.TestCase):
    def test_health_version_security_and_validation(self):
        from fastapi.testclient import TestClient

        import api.app as app_module

        client = TestClient(app_module.app)
        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["version"], "1.0.0")
        self.assertEqual(health.headers["x-content-type-options"], "nosniff")
        self.assertTrue(health.headers["x-request-id"])

        version = client.get("/api/version")
        self.assertEqual(version.status_code, 200)
        self.assertEqual(version.json()["name"], "shadovane-safe-territory")

        invalid = client.post("/api/run", json={"target_cd": 0.22, "unknown": 1})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn("0.22", invalid.text)


if __name__ == "__main__":
    unittest.main()
