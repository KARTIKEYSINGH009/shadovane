"""JSON and Markdown audit report generator for Shadovane Safe Territory runs."""

from __future__ import annotations

import json
from typing import Dict, List

from .config import KNOWN_REFERENCE_FLOOR_CD


def render_markdown_report(report: Dict[str, object]) -> str:
    meta = report["meta"]
    dd = report["datumdual"]
    trust = report["trust"]
    gen = report["generation"]
    cands: List[Dict[str, object]] = report["top_candidates"]
    tax: List[Dict[str, object]] = dd["hardpoint_drag_tax"]

    lines: List[str] = []
    lines.append(f"# Shadovane Safe-Territory Engineering Report ({meta['run_id']})")
    lines.append("")
    lines.append("## Provenance & Honesty Gate")
    lines.append(f"- **Runtime mode:** `{meta['runtime_mode']}`")
    lines.append(f"- **CFD proof status:** `NO CFD PROOF YET` (`cfd_verified = false` for all candidates)")
    lines.append("- **Gate definition:** `ACCEPT` means inside surrogate trust region only (val q80 disagreement & 5-NN OOD), **not** verified by CFD.")
    lines.append("- **Floor caution:** conservative floor = `max(raw trust-region floor, empirical local q05 Cd from k=25 nearest same body/wheel train cars by hardpoints)`; reachability uses conservative floor. Raw below empirical support, or below `0.2055` for fastback WWC, sets `floor_caution=true` and `VERIFY_CFD`, **not certified**.")
    lines.append(f"- **Generated timestamp (UTC):** `{meta['timestamp_utc']}`")
    lines.append("")
    lines.append("## Input Specification")
    lines.append(f"- **Target Cd:** `{report['target_cd']:.4f}`")
    lines.append(f"- **Body style:** `{report['body']}` | **Wheel type:** `{report['wheel']}`")
    lines.append(f"- **Samples generated:** `{gen['n']}` | **Run elapsed:** `{meta['elapsed_ms']} ms`")
    lines.append("")
    lines.append("## DatumDual Floor Audit (Inside Trust Region)")
    fl = dd["floor"]
    unc = fl["unconstrained_floor_check"]
    # Floor-certification fields, with fallbacks so re-rendering a saved
    # pre-rule report still relabels a below-reference floor (e.g. fastback
    # 0.20217 < 0.2055, formerly ACCEPT) as VERIFY_CFD / not certified.
    floor_cd = float(fl.get("raw_floor_cd", fl["trust_region_floor_cd"]))
    conservative_cd = float(fl.get("conservative_floor_cd", floor_cd))
    empirical_min = fl.get("empirical_local_min_cd")
    empirical_q05 = fl.get("empirical_local_q05_cd")
    floor_caution = bool(fl.get("floor_caution", False))
    known_ref = float(fl.get("known_reference_floor_cd", KNOWN_REFERENCE_FLOOR_CD))
    below_ref = bool(fl.get("below_known_reference_floor", floor_cd < known_ref))
    floor_gate = fl["trust_region_gate"]
    gate_before_rule = fl.get("gate_before_known_reference_floor_rule", floor_gate)
    if (floor_caution or below_ref) and floor_gate == "ACCEPT":
        floor_gate = "VERIFY_CFD"
    cert_status = fl.get("certification_status", "not_certified")
    cert_note = fl.get("certification_note") or (
        f"Floor Cd {floor_cd:.5f} is below the known reference floor {known_ref:.4f}: "
        f"labelled {floor_gate} (CFD-verify), not certified "
        f"(certification_status=not_certified), until real CFD verifies it. "
        f"Gate before this floor rule was {gate_before_rule}."
        if below_ref
        else "Floor is not certified and not CFD-certified (certification_status=not_certified): no CFD proof yet."
    )
    lines.append(
        f"- **Raw trust-region floor Cd:** `{floor_cd:.5f}` | "
        f"**Conservative floor Cd:** `{conservative_cd:.5f}` "
        f"(Gate: `{floor_gate}`, floor_caution: `{floor_caution}`, OOD: `{fl['trust_region_ood']:.3f}`, "
        f"Disagreement: `{fl['trust_region_disagreement']:.5f}`)"
    )
    if empirical_q05 is not None:
        lines.append(
            f"- **Empirical local support (k={fl.get('empirical_k', 25)} nearest same body/wheel train cars by hardpoints):** "
            f"min `{float(empirical_min):.5f}`, q05/support `{float(empirical_q05):.5f}`, "
            f"below empirical support: `{bool(fl.get('below_empirical_support', floor_cd < float(empirical_q05)))}`. "
            "Conservative floor = max(raw, q05)."
        )
    lines.append(
        f"- **Floor certification:** `{cert_status}` "
        f"(known reference floor `{known_ref:.4f}`, below known reference: `{below_ref}`, "
        f"gate before floor rule: `{gate_before_rule}`). {cert_note}"
    )
    lines.append(f"- **Target reachable (conservative floor basis):** `{dd['target_reachable_in_trust_region']}`")
    lines.append(
        f"- **Unconstrained floor audit (reward-hacking check):** Student `{unc['student_cd']:.5f}` / "
        f"Ensemble `{unc['ensemble_cd']:.5f}` (OOD: `{unc['ood']:.3f}`, Disagreement: `{unc['disagreement']:.5f}`, "
        f"Gate: `{unc['gate']}`, Caught: `{fl['reward_hacking_caught']}`)"
    )
    lines.append("")
    lines.append("## Hardpoint Drag Tax (Re-Optimized Aero Parameters Inside Trust Region)")
    lines.append("| Hardpoint | Step | Delta Cd / Step | Direction | Floor (-) | Floor (+) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for item in tax:
        sign = "+" if item["cd_per_step"] >= 0 else ""
        lines.append(
            f"| {item['label']} (`{item['name']}`) | +{item['step_physical']:.0f} {item['unit']} "
            f"| `{sign}{item['cd_per_step']:.5f}` | `{item['direction']}` "
            f"| `{item['floor_minus']:.5f}` | `{item['floor_plus']:.5f}` |"
        )
    lines.append("")
    lines.append("## ProofBound Trust-Region Summary")
    tm = trust["teacher_metrics"]
    sm = trust["student_metrics"]
    cf = trust["conformal"]
    gc = trust["generated"]["gate_counts"]
    lines.append(f"- **Teacher Ensemble Test R2 / MAE:** `{tm['test']['r2']:.4f}` / `{tm['test']['mae']:.5f}`")
    lines.append(f"- **Student vs Teacher Val / Test MAE:** `{sm['vs_teacher_val_mae']:.5f}` / `{sm['vs_teacher_test_mae']:.5f}`")
    lines.append(f"- **Split-Conformal 90% Half-Width:** `+/- {cf['q90_half_width']:.5f}` (held-out coverage `{cf['test_coverage_90']*100:.1f}%`)")
    lines.append(f"- **Split-Conformal 95% Half-Width:** `+/- {cf['q95_half_width']:.5f}` (held-out coverage `{cf['test_coverage_95']*100:.1f}%`)")
    lines.append(f"- **Generated Gate Routing (`n={gen['n']}`):** `ACCEPT {gc['ACCEPT']}` | `VERIFY_CFD {gc['VERIFY_CFD']}` | `REJECT {gc['REJECT']}`")
    lines.append("")
    lines.append("## Top Diverse Safe-Territory Candidates")
    lines.append("| Rank | Ensemble Cd | 90% Conformal Interval | Gate | Margin Survival | Perturb Std | OOD 5NN | Disagreement | Mesh OK | CFD Verified |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in cands:
        c90 = c["conformal_90"]
        mesh_ok = c.get("geometry_checks", {}).get("all_checks_pass", "N/A")
        lines.append(
            f"| #{c['rank']} | `{c['ensemble_cd']:.5f}` | `[{c90[0]:.4f}, {c90[1]:.4f}]` | `{c['gate']}` "
            f"| `{c['margin_survival']*100:.1f}%` | `{c['perturbation_cd_std']:.5f}` | `{c['ood_distance']:.3f}` "
            f"| `{c['disagreement']:.5f}` | `{mesh_ok}` | `{c['cfd_verified']}` |"
        )
    lines.append("")
    lines.append("## Honest Limits")
    lines.append(f"> {report['honesty']}")
    lines.append("")
    return "\n".join(lines)


def serialize_report_json(report: Dict[str, object]) -> str:
    return json.dumps(report, indent=2)
