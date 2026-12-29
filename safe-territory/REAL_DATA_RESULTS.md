# Real Data Results, 2026-12-29

Extracted Gemini ZIP to `~/workspace/shadovane/gemini-safe-territory/`.
Real CSV: `~/workspace/aerosurrogate/data/drivaer_merged_for_gemini.csv`.
Runtime mode: `REAL_DRIVAERNET_CSV`. No CFD run. No push/deploy.

## Code adaptations
- Loader now accepts `average_cd` target.
- Wheel type parsed from `design_id`.
- `frontal_area_m2` excluded from aero params.
- Canonical 15 aero columns used in Shadovane order.
- Provided train/val/test split used.
- Engine default hardpoints use real dataset means in real mode, because real hardpoints are morphing deltas, not config mm means.

## Tests
Command: `SHADOVANE_CSV_PATH=... ~/workspace/shadovane/venv/bin/python -m unittest discover -s tests -v`
Result: 10 passed, 1 import error. `test_api` failed because `pydantic` is not installed in Shadovane venv.
Standalone API smoke passed: `/api/health` ok, `/api/metadata` runtime_mode `REAL_DRIVAERNET_CSV`, `cfd_verified=false`.

## Benchmark real data
Init 14.147 s, total benchmark 25.0 s.
Teacher val R2 0.8839 MAE 0.00600. Teacher test R2 0.8940 MAE 0.00591.
Student vs teacher MAE val 0.00093, test 0.00106. Student vs true test R2 0.8971.
Conformal 90 half-width 0.01248, test coverage 90.5%. 95 half-width 0.01546, coverage 95.5%.

Primary fastback WWC target 0.220, n=500:
- Ensemble median abs error 0.00157, best 0.0000027, mean Cd 0.21879.
- Gate ACCEPT 14, VERIFY_CFD 416, REJECT 70.
- DatumDual trust floor 0.20530 ACCEPT, OOD 1.796, disagreement 0.00024.
- Unconstrained floor student 0.14105, ensemble 0.21471, OOD 6.839, disagreement 0.07366, REJECT.

Target sweep n=300 each:
- 0.20 median err 0.00782, gate 5/235/60, reachable false.
- 0.21 median err 0.00171, gate 5/254/41, reachable true.
- 0.22 median err 0.00152, gate 6/250/44, reachable true.
- 0.25 median err 0.00103, gate 3/186/111, reachable true.

DatumDual floors: estateback 0.23236, fastback 0.20530, notchback 0.20560. All trust gate ACCEPT, unconstrained REJECT.
Drag tax sign stability 8/8 across seeds. Primary tax largest: windscreen length +0.00134 per labelled step, front bumper length -0.00116, car length -0.00101. Caution: step labels use config mm/deg while real hardpoint values are morphing deltas, so physical step interpretation is not yet trustworthy.

MarginForge unseen predictiveness: Spearman 0.190, p=0.146, top quartile p90 degradation 0.00254 vs bottom 0.00286. Direction correct, not statistically strong.

Geometry: all bodies watertight, manifold, 0 self-intersections, 1536 triangles, length error 0.0 mm. Caution: geometry uses invented aero_* defaults when real aero names are supplied, and hardpoint mm specs clip real delta values, so mesh is parametric shell only, not candidate-faithful DrivAer geometry.

## Comparison
Synthetic Gemini benchmark: teacher test R2 0.9297 MAE 0.00656, primary gate 473/24/3, floor 0.20776, MarginForge Spearman 0.402 p=0.00144.
Real rerun: teacher test R2 0.8940 MAE 0.00591, primary gate 14/416/70, floor 0.20530, MarginForge Spearman 0.190 p=0.146.
Our 2026-12-29 trust run: teacher test R2 0.9160 MAE 0.00525, generated n=2000 ensemble median err 0.00198, gate 35/1963/2, optimised floor rejected.
Read: Gemini system shape works on real data and floor is credible, but its teacher is weaker than our pooled ensemble because feature engineering is simpler. Gate behaviour now matches reality: most candidates need CFD. MarginForge signal weakens on real data.

## Defects
- API test dependency missing in venv: pydantic.
- Teacher not equal to AeroSurrogate pooled ensemble performance.
- Drag-tax physical step labels mismatch real delta units.
- Geometry not candidate-faithful for real aero parameter names.
- OpenFOAM package templates/scripts only, no solver run, cfd_verified=false.

## Fix pass, 2026-12-29 late
Kartikey approved fixing teacher, geometry, MarginForge. No push/deploy/CFD.

### Teacher fixed
- Exact AeroSurrogate pooled recipe vendored in `shadovane_territory/models.py`:
  GEO_COLS order, build_features, make_models, fit_blend_weights from
  `~/workspace/aerosurrogate/src/models/train_pooled_surrogate.py`.
- Blend weights learned from 5-fold OOF inside train only. Val/test untouched.
- Dataset normalization changed to train-only means/stds/mins/maxs.
- Blend weights 0.4831 / 0.1278 / 0.3891, HistGBDT backend.
- Teacher val R2 0.9028 MAE 0.00548. Test R2 0.9160 MAE 0.00525.
  Matches our trust-region teacher. Previous Gemini teacher: test R2 0.8940 MAE 0.00591.
- Student vs teacher MAE val 0.00128, test 0.00122. Student vs true test R2 0.9157.
  Gate still works. Student distillation slightly worse than previous weak-teacher run,
  because exact teacher is harder; not hidden.
- Conformal 90 half-width 0.01137 coverage 91.6%. 95 half-width 0.01357 coverage 95.0%.

### Geometry fixed
- Real mode maps all 23 real DrivAer parameters. No invented aero_* defaults.
  No silent input clipping: `clipped_params=[]`, `params_used_count=23`.
- Delta mapping documented in geometry quality report: length/width/roof/windscreen/
  rear-window/bumper/trunklid deltas added in mm to baseline
  4612/1760/1418/1120/920/885/490 mm. Greenhouse/aero effects use train-standardized
  z-scores with documented scales, because raw greenhouse scale is not plain degrees.
- Mirror, door-handle, fender, pillar parameters now move local shell vertices.
- Sensitivity test: +1 std in each of 23 real params moves shell, all checks pass.
- Benchmark geometry all bodies: watertight, manifold, Euler 2, 0 self-intersections,
  1536 triangles, length/width/height error 0.0 mm.
- Still parametric shell only. Not DrivAer mesh morph, not Class-A CAD, no wheels/suspension.

### MarginForge fixed
- Aero roles resolved by parameter name, not synthetic indices.
- Six stratified families: aero tolerance, hardpoint tolerance, panel-gap/flushness,
  operating pitch/ride proxy, rear-separation proxy, dirt/damage proxy.
- Common random numbers across candidates, antithetic symmetric pairs, 96 score perturbations.
- Predeclared pure stability score excludes target error and OOD.
  margin_score for ranking = 0.80 stability + 0.10 OOD + 0.10 target.
- Validation: 240 candidates, 96 unseen perturbations, different seed, 1.6x correlated stress.
- Spearman 0.628, p=1.1e-27, bootstrap 95% CI [0.520, 0.720].
- Top quartile unseen p90 degradation 0.00234 vs bottom 0.00344.
- Previous: Spearman 0.190, p=0.146, n=60.
- Honest limit: predictiveness is inside the same surrogate teacher, not CFD.

### Benchmark after fix
Init 59.1 s, total 83.2 s. Exact teacher OOF training is the cost.
Primary fastback WWC target 0.220 n=500:
- Ensemble median abs error 0.00111, best 0.0000048, mean Cd 0.21868.
- Gate ACCEPT 19 / VERIFY_CFD 464 / REJECT 17.
- Top candidate ensemble Cd 0.21903, gate ACCEPT, stability 0.907, margin survival 1.00.
Target sweep median errors: 0.20:0.00600, 0.21:0.00154, 0.22:0.00107, 0.25:0.00085.
DatumDual floors: estateback 0.23332, fastback 0.20217, notchback 0.20603.
Drag-tax sign stability 8/8.
Caution: fastback floor 0.20217 is below earlier known generation floor about 0.2055.
Ensemble and gate accept it, but it is not CFD-certified and should be treated as
VERIFY_CFD-worthy before any floor claim. Unconstrained floor still REJECT.

### Tests and API
Unit tests: 11 passed, 1 import error (`test_api`, pydantic/fastapi missing in shared venv).
New real-geometry sensitivity test passed. MarginForge stability/family tests passed.
Standalone API smoke on real CSV passed after engine warm-up:
health ok, metadata REAL_DRIVAERNET_CSV + aerosurrogate_pooled_exact, cfd_verified=false,
run gate 1/57/2 for n=60, top geometry real_drivaer_delta with 23 params, STL 76,884 bytes.

## Floor-caution rule + FastAPI test pass, 2026-12-30

No push/deploy/spend. No OpenFOAM solver work.

### Floor rule implemented
Known reference floor is now a code constant, `KNOWN_REFERENCE_FLOOR_CD = 0.2055`
(`shadovane_territory/config.py`). A trust-region floor Cd strictly below it is
downgraded `ACCEPT -> VERIFY_CFD` by
`proofbound.apply_known_reference_floor_rule`, enforced on every
`FloorEstimate` construction (`__post_init__`), with report/API fields
`known_reference_floor_cd`, `below_known_reference_floor`,
`gate_before_known_reference_floor_rule`, `certification_status="not_certified"`,
`certification_note`, and `cfd_verified=false`. No floor at any Cd is certified
without real CFD. The rule is surfaced in the gate, Markdown/JSON reports
(including re-rendering saved pre-rule reports), API payloads
(`datumdual.floor.*`, `/api/metadata` `floor_certification`, `/api/runs`
`floor_gate`/`floor_certification_status`), benchmark body floors, web KPI
labels, and README Honest Limits #6.

Measured cases:
- Historical benchmark fastback floor 0.20217 < 0.2055: example/benchmark
  report artifacts relabelled Gate `VERIFY_CFD`, `certification_status`
  `not_certified`, gate before rule `ACCEPT` preserved for audit.
- Real-CSV test-fixture engine (student 45 / VAE 40 epochs) fastback floor
  0.20336 < 0.2055: gate before rule `ACCEPT`, labelled `VERIFY_CFD`,
  `certification_status="not_certified"`, unconstrained audit still `REJECT`.
  Teacher test R2 0.9160, MAE 0.00525 in that run.

### Dependencies
Project-local `.venv` created (shared Shadovane/AeroSurrogate venvs untouched):
`python3 -m venv .venv`, CPU torch first
(`.venv/bin/pip install --resume-retries 20 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu`;
the unpinned latest 2.16.0+cpu download failed at 221.8/223.0 MB, cached
2.15.0+cpu installed cleanly), then
`.venv/bin/pip install --resume-retries 20 -r requirements.txt`.
Installed: numpy 2.6.0, scipy 1.18.1, scikit-learn 1.10.0, pandas 3.1.2,
torch 2.15.0+cpu, pydantic 2.14.4, fastapi 0.170.3, uvicorn 0.58.0,
pytest 9.2.0, httpx 0.29.0, starlette 1.11.2.

### Tests
Test fixture now honours `SHADOVANE_CSV_PATH` (real engine when set;
set-but-missing path errors instead of silently using synthetic data, as does
an explicit engine `csv_path`). New tests: FastAPI TestClient end-to-end
(health/metadata/run/runs/report.md/STL/index/422/404), floor-rule unit tests,
reporting relabel tests, missing-CSV test. Drag-tax physical-sign assertions
apply in synthetic mode only; on the real CSV hardpoints are morphing deltas
and tax signs are measured, not assumed.

- `SHADOVANE_CSV_PATH=~/workspace/aerosurrogate/data/drivaer_merged_for_gemini.csv .venv/bin/python -m unittest discover -s tests -v`
  -> 21 tests, OK, 103.734 s (final run; earlier run 92.208 s also OK).
- `env -u SHADOVANE_CSV_PATH .venv/bin/python -m unittest discover -s tests -v`
  -> 21 tests, OK, 25.617 s.
- `env -u SHADOVANE_CSV_PATH .venv/bin/pytest -q`
  -> 21 passed, 1 Starlette/httpx deprecation warning, 41.92 s.


## Gemini audit conservative-floor pass, 2026-12-30

No push/deploy. No CFD claim.

### Floor rule
- Empirical support: k=25 nearest train cars, same body/wheel, Euclidean distance in normalized 8-hardpoint space.
- Report empirical local min and q05. Support = q05.
- Conservative floor = `max(raw trust-region floor, empirical q05)`.
- `floor_caution=true` and gate downgraded to `VERIFY_CFD` when raw is below empirical q05, or below 0.2055 for fastback WWC.
- Reachability strictly uses conservative floor, no tolerance.
- Report, API metadata/run summaries, benchmark, web UI, and React workbench show raw + conservative.

### Latest real benchmark
- Init 205.747 s, total 267.52 s, runtime `REAL_DRIVAERNET_CSV`, `cfd_verified=false`.
- Teacher val R2 0.9028 MAE 0.00548; test R2 0.9160 MAE 0.00525.
- Student vs teacher MAE val 0.00128, test 0.00121.
- Conformal 90 half-width 0.01137 coverage 91.6%; 95 half-width 0.01357 coverage 95.0%.
- Primary fastback WWC target 0.220 n=500: ensemble median error 0.00109, best 0.0000059, gate ACCEPT 17 / VERIFY_CFD 463 / REJECT 20 (92.6% VERIFY latest rerun; UI audit card retains requested prior benchmark 92.8%, 464/500).
- Primary floor: raw 0.20217, empirical min 0.21031, q05/conservative 0.21088, floor_caution true, VERIFY_CFD, not certified.
- Target sweep median error / conservative reachable: 0.20 0.00602/false, 0.21 0.00156/false, 0.22 0.00111/true, 0.25 0.00088/true.
- Body floors raw/conservative: estateback 0.23329/0.23877, fastback 0.20217/0.21088, notchback 0.20603/0.20822. All raw below empirical q05, all floor_caution VERIFY_CFD.
- Drag-tax sign stability 8/8.
- MarginForge latest Spearman 0.653, p=1.4e-30, CI [0.558,0.740], top degradation 0.00234 vs bottom 0.00343. UI audit proof card shows prior Spearman 0.628 benchmark. Surrogate-internal only.

### Tests, dependencies, UI
- Synthetic pytest: 22 passed, 67.45 s.
- Real-CSV pytest: 22 passed, 317.10 s.
- `requirements.txt`: `pydantic>=2.7,<3`, `fastapi>=0.115,<1.0`; installed pydantic 2.14.4, FastAPI 0.170.3.
- UI recruiter strip: Input / Output / Real Proof / Honest Limits.
- Gate explanation card, MarginForge proof card, dynamic floor-caution bar.
- Desktop/mobile screenshots rerun: `reports/ui-desktop.png`, `reports/ui-mobile.png`.

## OpenFOAM CFD first check, 2026-12-30
Full detail: `OPENFOAM_PROOF_STATUS.md`. Relative ranking/pipeline proof only,
not mesh-converged absolute Cd, not production validation.
- OpenFOAM 11 native forceCoeffs fixed (v1912 sha1 bug bypassed).
- Known DrivAerML run_1 dataset Cd 0.30351. Coarse full 49,533 cells,
  500 iter, Cd 0.32571 (+7.3%), Cl 0.259 vs dataset 0.068.
  Half-car symmetry 192,876 cells, 400 iter, Cd 0.33070 tail mean,
  residuals p 4.7e-3 not converged, peak solver RSS 357 MB.
- Candidate target 0.220 predicted 0.220027. Coarse full 50,480 cells,
  converged 185 iter, Cd 0.21059. Half 168,774 cells, converged 345 iter,
  Cd 0.17415, peak solver RSS 315 MB.
- Ranking direction consistent (candidate below known), absolute Cd
  mesh-sensitive (0.211 -> 0.174) and known-car error +7..9%.
  Candidate Cd is NOT verified. Next: layers, mesh convergence, rotating wheels.
