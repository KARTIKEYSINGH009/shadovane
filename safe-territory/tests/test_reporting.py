"""Unit tests for Markdown report floor-certification wording."""

from __future__ import annotations

import unittest

from shadovane_territory.reporting import render_markdown_report


def _report(floor: dict) -> dict:
    return {
        "meta": {
            "run_id": "sv-test",
            "runtime_mode": "REAL_DRIVAERNET_CSV",
            "timestamp_utc": "2026-12-30T00:00:00+00:00",
            "elapsed_ms": 1.0,
        },
        "target_cd": 0.22,
        "body": "fastback",
        "wheel": "WWC",
        "datumdual": {
            "floor": floor,
            "target_reachable_in_trust_region": True,
            "hardpoint_drag_tax": [],
        },
        "generation": {"n": 10},
        "trust": {
            "teacher_metrics": {"test": {"r2": 0.9, "mae": 0.005}},
            "student_metrics": {"vs_teacher_val_mae": 0.001, "vs_teacher_test_mae": 0.001},
            "conformal": {
                "q90_half_width": 0.011,
                "q95_half_width": 0.013,
                "test_coverage_90": 0.91,
                "test_coverage_95": 0.95,
            },
            "generated": {"gate_counts": {"ACCEPT": 1, "VERIFY_CFD": 8, "REJECT": 1}},
        },
        "top_candidates": [],
        "honesty": "NO CFD PROOF YET",
    }


def _floor(floor_cd: float, gate: str, **extra) -> dict:
    floor = {
        "trust_region_floor_cd": floor_cd,
        "trust_region_gate": gate,
        "trust_region_ood": 1.789,
        "trust_region_disagreement": 0.00128,
        "unconstrained_floor_check": {
            "student_cd": 0.09602,
            "ensemble_cd": 0.20000,
            "ood": 7.026,
            "disagreement": 0.10398,
            "gate": "REJECT",
        },
        "reward_hacking_caught": True,
    }
    floor.update(extra)
    return floor


class TestReportingFloorCaution(unittest.TestCase):
    def test_below_reference_floor_report_is_verify_cfd_not_certified(self):
        md = render_markdown_report(
            _report(
                _floor(
                    0.20217,
                    "VERIFY_CFD",
                    known_reference_floor_cd=0.2055,
                    below_known_reference_floor=True,
                    gate_before_known_reference_floor_rule="ACCEPT",
                    certification_status="not_certified",
                    certification_note=(
                        "Floor Cd 0.20217 is below the known reference floor 0.2055: "
                        "labelled VERIFY_CFD (CFD-verify), not certified "
                        "(certification_status=not_certified), until real CFD verifies it."
                    ),
                    cfd_verified=False,
                )
            )
        )
        self.assertIn("0.20217", md)
        self.assertIn("Gate: `VERIFY_CFD`", md)
        self.assertIn("Floor certification:** `not_certified`", md)
        self.assertIn("0.2055", md)
        self.assertIn("not certified", md)

    def test_saved_pre_rule_below_reference_report_is_relabelled_on_render(self):
        # Old saved report shape: floor 0.20217 with gate ACCEPT, no
        # certification fields. Re-rendering must not repeat ACCEPT.
        md = render_markdown_report(_report(_floor(0.20217, "ACCEPT")))
        self.assertIn("Gate: `VERIFY_CFD`", md)
        self.assertNotIn("Gate: `ACCEPT`", md)
        self.assertIn("not_certified", md)
        self.assertIn("0.2055", md)

    def test_above_reference_floor_report_still_not_certified(self):
        md = render_markdown_report(_report(_floor(0.21000, "ACCEPT")))
        self.assertIn("Gate: `ACCEPT`", md)
        self.assertIn("Floor certification:** `not_certified`", md)
        self.assertIn("not CFD-certified", md)


if __name__ == "__main__":
    unittest.main()
