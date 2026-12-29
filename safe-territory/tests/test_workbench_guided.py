from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
JS = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")


class GuidedWorkbenchTests(unittest.TestCase):
    def test_guided_tour_and_scenarios_present(self):
        for text in [
            "Start 60s tour",
            "Cd 0.220 reachable",
            "Cd 0.200 below floor",
            "Roof-height drag tax",
            "Preset scenarios replay measured real-benchmark results",
            "They do not run new compute",
        ]:
            self.assertIn(text, HTML)
        for text in [
            "1. Start with a target",
            "2. Inspect candidates",
            "3. Read the safety gate",
            "4. Respect the floor",
            "5. Price the hardpoints",
            "6. End with honest CFD status",
            "10000",
        ]:
            self.assertIn(text, JS)

    def test_preset_numbers_are_real_benchmark_values(self):
        for text in ["0.21897", "0.21088", "17 / 463 / 20", "0.20281", "10 / 255 / 35", "−0.00457"]:
            self.assertIn(text, HTML + JS)
        self.assertIn("reachability is false", JS)
        self.assertIn("Surrogate sensitivity only, not CFD proof", JS)

    def test_sign_in_only_for_custom_actions(self):
        self.assertIn("Sign in only for a custom run, STL export, saved runs or API access", HTML)
        self.assertIn("promptSignIn('STL export')", JS)
        self.assertIn("promptSignIn('Saved runs')", JS)
        self.assertIn("if (!signedIn) { openSignIn();", JS)
        self.assertIn("/api/session/verify", JS)
        self.assertIn("sessionStorage.setItem('shadovane_api_key', key)", JS)
        self.assertNotIn("localStorage.setItem('shadovane_api_key'", JS)

    def test_viewport_status_syncs_with_toggles(self):
        self.assertIn("function refreshViewportStatus()", JS)
        self.assertGreaterEqual(JS.count("refreshViewportStatus();"), 4)
        self.assertIn("Wireframe: ${st.wireframe ? 'ON' : 'OFF'}", JS)
        self.assertIn("Flow: ${st.streamlines ? 'ON illustrative' : 'OFF'}", JS)

    def test_tour_styles_are_responsive(self):
        self.assertIn(".guided-bar", CSS)
        self.assertIn(".tour-card", CSS)
        self.assertIn(".tour-highlight", CSS)
        self.assertIn("@media(max-width:760px)", CSS)


if __name__ == "__main__":
    unittest.main()
