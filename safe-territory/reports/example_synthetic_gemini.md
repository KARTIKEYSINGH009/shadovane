# Shadovane Safe-Territory Engineering Report (sv-20261229-181215-ff4745)

## Provenance & Honesty Gate
- **Runtime mode:** `CALIBRATED_SYNTHETIC_LOCAL`
- **CFD proof status:** `NO CFD PROOF YET` (`cfd_verified = false` for all candidates)
- **Gate definition:** `ACCEPT` means inside surrogate trust region only (val q80 disagreement & 5-NN OOD), **not** verified by CFD.
- **Generated timestamp (UTC):** `2026-12-29T18:12:15.735627+00:00`

## Input Specification
- **Target Cd:** `0.2200`
- **Body style:** `fastback` | **Wheel type:** `WWC`
- **Samples generated:** `500` | **Run elapsed:** `6061.3 ms`

## DatumDual Floor Audit (Inside Trust Region)
- **Trust-region constrained floor Cd:** `0.20776` (Gate: `ACCEPT`, OOD: `2.036`, Disagreement: `0.00416`)
- **Target reachable inside trust region:** `True`
- **Unconstrained floor audit (reward-hacking check):** Student `0.19332` / Ensemble `0.23241` (OOD: `3.776`, Disagreement: `0.03909`, Gate: `REJECT`, Caught: `True`)

## Hardpoint Drag Tax (Re-Optimized Aero Parameters Inside Trust Region)
| Hardpoint | Step | Delta Cd / Step | Direction | Floor (-) | Floor (+) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Roof Height (`a_car_roof_height`) | +10 mm | `+0.00277` | `DRAG_PENALTY` | `0.20472` | `0.21095` |
| Car Width (`a_car_width`) | +10 mm | `+0.00096` | `DRAG_PENALTY` | `0.20625` | `0.20888` |
| Car Length (`a_car_length`) | +20 mm | `-0.00049` | `DRAG_RELIEF` | `0.20844` | `0.20672` |
| Greenhouse Angle (`a_car_green_house_angle`) | +1 deg | `-0.00084` | `DRAG_RELIEF` | `0.20834` | `0.20700` |
| Rear Window Length (`d_rear_window_length`) | +15 mm | `-0.00040` | `DRAG_RELIEF` | `0.20844` | `0.20735` |
| Front Bumper Length (`h_front_bumper_length`) | +15 mm | `-0.00059` | `DRAG_RELIEF` | `0.20819` | `0.20716` |
| Windscreen Length (`d_winscreen_length`) | +15 mm | `-0.00034` | `DRAG_RELIEF` | `0.20818` | `0.20740` |
| Trunklid Length (`g_trunklid_length`) | +15 mm | `-0.00019` | `DRAG_RELIEF` | `0.20819` | `0.20773` |

## ProofBound Trust-Region Summary
- **Teacher Ensemble Test R2 / MAE:** `0.9297` / `0.00656`
- **Student vs Teacher Val / Test MAE:** `0.00263` / `0.00268`
- **Split-Conformal 90% Half-Width:** `+/- 0.01292` (held-out coverage `88.9%`)
- **Split-Conformal 95% Half-Width:** `+/- 0.01541` (held-out coverage `93.2%`)
- **Generated Gate Routing (`n=500`):** `ACCEPT 473` | `VERIFY_CFD 24` | `REJECT 3`

## Top Diverse Safe-Territory Candidates
| Rank | Ensemble Cd | 90% Conformal Interval | Gate | Margin Survival | Perturb Std | OOD 5NN | Disagreement | Mesh OK | CFD Verified |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | `0.22177` | `[0.2088, 0.2347]` | `ACCEPT` | `89.6%` | `0.00132` | `1.533` | `0.00077` | `True` | `False` |
| #2 | `0.22196` | `[0.2090, 0.2349]` | `ACCEPT` | `85.4%` | `0.00133` | `1.512` | `0.00005` | `True` | `False` |
| #3 | `0.22207` | `[0.2091, 0.2350]` | `ACCEPT` | `81.2%` | `0.00137` | `1.617` | `0.00101` | `True` | `False` |
| #4 | `0.22222` | `[0.2093, 0.2351]` | `ACCEPT` | `83.3%` | `0.00145` | `1.494` | `0.00030` | `True` | `False` |
| #5 | `0.22241` | `[0.2095, 0.2353]` | `ACCEPT` | `79.2%` | `0.00141` | `1.609` | `0.00018` | `True` | `False` |
| #6 | `0.22194` | `[0.2090, 0.2349]` | `ACCEPT` | `85.4%` | `0.00170` | `1.607` | `0.00038` | `True` | `False` |

## Honest Limits
> Tabular surrogate trust region only — NO CFD PROOF YET. ACCEPT means inside calibrated surrogate trust region (val q80 disagreement and 5-NN OOD), NOT verified by CFD or wind tunnel. MarginForge measures tabular parameter perturbation survival, not unsteady CFD cliffs. Parametric STL is a closed car-shell approximation, not Class-A CAD.
