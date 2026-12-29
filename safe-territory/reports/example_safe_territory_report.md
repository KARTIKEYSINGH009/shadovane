# Shadovane Safe-Territory Engineering Report (sv-20261229-193225-8aa81c)

## Provenance & Honesty Gate
- **Runtime mode:** `REAL_DRIVAERNET_CSV`
- **CFD proof status:** `NO CFD PROOF YET` (`cfd_verified = false` for all candidates)
- **Gate definition:** `ACCEPT` means inside surrogate trust region only (val q80 disagreement & 5-NN OOD), **not** verified by CFD.
- **Floor caution:** conservative floor = `max(raw trust-region floor, empirical local q05 Cd from k=25 nearest same body/wheel train cars by hardpoints)`; reachability uses conservative floor. Raw below empirical support, or below `0.2055` for fastback WWC, sets `floor_caution=true` and `VERIFY_CFD`, **not certified**.
- **Generated timestamp (UTC):** `2026-12-29T19:32:25.388228+00:00`

## Input Specification
- **Target Cd:** `0.2200`
- **Body style:** `fastback` | **Wheel type:** `WWC`
- **Samples generated:** `500` | **Run elapsed:** `11747.7 ms`

## DatumDual Floor Audit (Inside Trust Region)
- **Raw trust-region floor Cd:** `0.20217` | **Conservative floor Cd:** `0.21088` (Gate: `VERIFY_CFD`, floor_caution: `True`, OOD: `1.791`, Disagreement: `0.00136`)
- **Empirical local support (k=25 nearest same body/wheel train cars by hardpoints):** min `0.21031`, q05/support `0.21088`, below empirical support: `True`. Conservative floor = max(raw, q05).
- **Floor certification:** `not_certified` (known reference floor `0.2055`, below known reference: `True`, gate before floor rule: `ACCEPT`). Raw floor Cd 0.20217 is below empirical local q05 support and below fastback WWC known reference 0.2055: floor_caution=true, labelled VERIFY_CFD (CFD-verify), not certified (certification_status=not_certified), until real CFD verifies it. Gate before floor-caution rule was ACCEPT. Empirical local support from k=25 nearest same body/wheel train cars by hardpoints: min 0.21031, q05 0.21088; conservative floor max(raw, q05) = 0.21088.
- **Target reachable (conservative floor basis):** `True`
- **Unconstrained floor audit (reward-hacking check):** Student `0.10267` / Ensemble `0.22157` (OOD: `6.680`, Disagreement: `0.11890`, Gate: `REJECT`, Caught: `True`)

## Hardpoint Drag Tax (Re-Optimized Aero Parameters Inside Trust Region)
| Hardpoint | Step | Delta Cd / Step | Direction | Floor (-) | Floor (+) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Roof Height (`a_car_roof_height`) | +10 mm | `-0.00457` | `DRAG_RELIEF` | `0.21222` | `0.20225` |
| Greenhouse Angle (`a_car_green_house_angle`) | +1 deg | `-0.00019` | `DRAG_RELIEF` | `0.21215` | `0.20230` |
| Rear Window Length (`d_rear_window_length`) | +15 mm | `+0.00418` | `DRAG_PENALTY` | `0.20227` | `0.21211` |
| Front Bumper Length (`h_front_bumper_length`) | +15 mm | `-0.00204` | `DRAG_RELIEF` | `0.20311` | `0.20145` |
| Car Width (`a_car_width`) | +10 mm | `-0.00030` | `DRAG_RELIEF` | `0.20272` | `0.20182` |
| Car Length (`a_car_length`) | +20 mm | `-0.00042` | `DRAG_RELIEF` | `0.20262` | `0.20204` |
| Trunklid Length (`g_trunklid_length`) | +15 mm | `-0.00074` | `DRAG_RELIEF` | `0.20253` | `0.20202` |
| Windscreen Length (`d_winscreen_length`) | +15 mm | `+0.00033` | `DRAG_PENALTY` | `0.20207` | `0.20239` |

## ProofBound Trust-Region Summary
- **Teacher Ensemble Test R2 / MAE:** `0.9160` / `0.00525`
- **Student vs Teacher Val / Test MAE:** `0.00128` / `0.00121`
- **Split-Conformal 90% Half-Width:** `+/- 0.01137` (held-out coverage `91.6%`)
- **Split-Conformal 95% Half-Width:** `+/- 0.01357` (held-out coverage `95.0%`)
- **Generated Gate Routing (`n=500`):** `ACCEPT 17` | `VERIFY_CFD 463` | `REJECT 20`

## Top Diverse Safe-Territory Candidates
| Rank | Ensemble Cd | 90% Conformal Interval | Gate | Margin Survival | Perturb Std | OOD 5NN | Disagreement | Mesh OK | CFD Verified |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | `0.21897` | `[0.2076, 0.2303]` | `ACCEPT` | `100.0%` | `0.00085` | `1.787` | `0.00185` | `True` | `False` |
| #2 | `0.22042` | `[0.2090, 0.2318]` | `ACCEPT` | `100.0%` | `0.00096` | `1.756` | `0.00086` | `True` | `False` |
| #3 | `0.21813` | `[0.2068, 0.2295]` | `ACCEPT` | `100.0%` | `0.00074` | `1.788` | `0.00071` | `True` | `False` |
| #4 | `0.21894` | `[0.2076, 0.2303]` | `ACCEPT` | `100.0%` | `0.00082` | `1.776` | `0.00114` | `True` | `False` |
| #5 | `0.22103` | `[0.2097, 0.2324]` | `ACCEPT` | `100.0%` | `0.00092` | `1.722` | `0.00185` | `True` | `False` |
| #6 | `0.22150` | `[0.2101, 0.2329]` | `ACCEPT` | `99.0%` | `0.00084` | `1.684` | `0.00167` | `True` | `False` |

## Honest Limits
> Tabular surrogate trust region only — NO CFD PROOF YET. ACCEPT means inside calibrated surrogate trust region (val q80 disagreement and 5-NN OOD), NOT verified by CFD or wind tunnel. Conservative floor = max(raw trust-region floor, empirical local q05 Cd from k=25 nearest same body/wheel train cars by hardpoints); reachability uses conservative floor. Raw below empirical support, or below 0.2055 for fastback WWC, sets floor_caution=true and VERIFY_CFD, certification_status=not_certified. MarginForge measures tabular parameter perturbation survival, not unsteady CFD cliffs. Parametric STL is a closed car-shell approximation, not Class-A CAD.
