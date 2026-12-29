"""Workbench centre viewport must be real candidate STL geometry, not an image."""
import base64
import hashlib
import json
import re
import unittest
from pathlib import Path

from shadovane_territory.geometry import parse_binary_stl_stats

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
HTML = (WEB / "index.html").read_text(encoding="utf-8")
APP = (WEB / "app.js").read_text(encoding="utf-8")
VIEWER = (WEB / "stl-viewer.js").read_text(encoding="utf-8")
REPORT = json.loads((WEB / "demo-report.json").read_text(encoding="utf-8"))


def embedded_assets():
    raw = (WEB / "stl-assets.js").read_text(encoding="utf-8")
    payload = raw.split("window.SHADOVANE_STL_ASSETS = ", 1)[1].rstrip().rstrip(";")
    return json.loads(payload)


class WorkbenchSTLViewportTests(unittest.TestCase):
    def test_no_concept_image_viewport(self):
        for text in (HTML, APP):
            self.assertNotIn("concept-viewport", text)
            self.assertNotIn("concept thumbnail", text)
            self.assertNotIn("viewport-img", text)
            self.assertNotIn("/static/assets.js", text)
        self.assertFalse((WEB / "assets" / "concept-viewport.jpg").exists())
        self.assertFalse((WEB / "assets.js").exists())
        self.assertIn('<canvas id="stl-canvas"', HTML)
        self.assertIn("Real STL shell", HTML)
        self.assertIn("Streamline overlay is illustrative, not CFD", HTML)

    def test_embedded_stls_match_benchmark_geometry(self):
        assets = embedded_assets()
        self.assertEqual(assets["source_run_id"], REPORT["meta"]["run_id"])
        self.assertEqual(sorted(assets["candidates"]), ["1", "2", "3", "4", "5"])
        for cand in REPORT["top_candidates"][:5]:
            asset = assets["candidates"][str(cand["rank"])]
            stl = base64.b64decode(asset["stl_base64"])
            stats = parse_binary_stl_stats(stl)
            self.assertEqual(stats["triangle_count"], cand["geometry_checks"]["triangle_count"])
            self.assertEqual(hashlib.sha256(stl).hexdigest(), asset["sha256"])
            self.assertEqual(asset["dimensions_m"], cand["geometry_checks"]["dimensions_m"])
            self.assertAlmostEqual(asset["ensemble_cd"], cand["ensemble_cd"])
            on_disk = (WEB / "assets" / "candidates" / f"candidate-{cand['rank']}.stl").read_bytes()
            self.assertEqual(on_disk, stl)

    def test_candidates_are_distinct_geometry(self):
        assets = embedded_assets()
        hashes = {a["sha256"] for a in assets["candidates"].values()}
        self.assertEqual(len(hashes), 5)

    def test_viewer_interactions_present(self):
        for token in [
            "parseSTL", "pointerdown", "pointermove", "wheel",
            "Iso", "Side", "Top", "Front",
            "setWireframe", "setStreamlines", "setGrid", "setAxes", "drawSilhouette",
            "FLOW", "illustrative",
        ]:
            self.assertIn(token, VIEWER + HTML)
        self.assertIn("loadCandidateGeometry(c)", APP)
        self.assertIn("embeddedSTL(c.rank)", APP)

    def test_signed_in_backend_stl_still_used(self):
        # Live/saved runs fetch the backend STL with auth; demo uses embedded.
        self.assertIn("`/api/runs/${runId}/candidates/${c.rank}/stl`", APP)
        self.assertIn("headers: authHeaders()", APP)
        self.assertIn("promptSignIn('STL export')", APP)

    def test_generation_script_is_reproducible(self):
        script = (ROOT / "scripts" / "generate_candidate_stls.py").read_text(encoding="utf-8")
        self.assertIn("build_parametric_car_shell", script)
        self.assertIn("geometry_checks", script)
        self.assertIn("demo-report.json", script)
        self.assertIsNone(re.search(r"concept|gemini.*image", script, re.IGNORECASE))


if __name__ == "__main__":
    unittest.main()
