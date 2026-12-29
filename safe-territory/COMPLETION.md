# Shadovane Completion Checklist, 2026-12-30

## Done
- [x] Teacher exact AeroSurrogate pooled recipe, real CSV.
- [x] Geometry all 23 real params, no invented defaults, no silent clipping, STL checks pass.
- [x] MarginForge six families, unseen perturbation validation.
- [x] ProofBound conformal/OOD/disagreement gate.
- [x] Conservative floor = max(raw, empirical local q05 k=25 same body/wheel by hardpoints); raw+conservative in report/API/UI; floor_caution + VERIFY_CFD below empirical support or 0.2055 fastback WWC; reachability uses conservative floor.
- [x] All tests pass including FastAPI: 22 synthetic pytest, 22 real-CSV pytest. Pydantic pinned >=2.7,<3; FastAPI >=0.115,<1.0.
- [x] Real CSV benchmark rerun after changes.
- [x] Workbench UI recruiter strip Input/Output/Real Proof/Honest Limits, gate explanation, MarginForge proof card, floor-caution bar; desktop/mobile screenshots rerun.
- [x] README final setup/run/architecture/measured numbers/honest limits/OpenFOAM status.
- [x] Final ZIP created outside project: ~/workspace/shadovane/shadovane-safe-territory-final.zip

## Measured real data
- Teacher val R2 0.9028 MAE 0.00548; test R2 0.9160 MAE 0.00525.
- Student vs teacher MAE val 0.00128, test 0.00122.
- Conformal 90 half-width 0.01137 coverage 91.6%; 95 half-width 0.01357 coverage 95.0%.
- Target sweep median ensemble error: 0.20:0.00602, 0.21:0.00156, 0.22:0.00111, 0.25:0.00088. Conservative reachability false/false/true/true.
- Primary fastback WWC 0.220 n=500 gate ACCEPT 17 / VERIFY_CFD 463 / REJECT 20 (92.6% VERIFY latest; UI audit card 92.8%, 464/500).
- Floors raw/conservative: estateback 0.23329/0.23877 (empirical min/q05 0.23652/0.23877), fastback 0.20217/0.21088 (0.21031/0.21088), notchback 0.20603/0.20822 (0.20339/0.20822); all floor_caution VERIFY_CFD/not certified.
- Drag-tax sign stability 8/8.
- MarginForge latest Spearman 0.653, p=1.4e-30, CI [0.558,0.740], surrogate-internal. UI audit proof card 0.628.
- Geometry watertight/manifold/Euler 2/0 self-intersections, dimension error 0.0 mm, parametric shell only.
- UI screenshots rerun from latest real benchmark report: conservative floor 0.2109, raw 0.2022, gate 17/463/20, CFD FIRST CHECK, ABSOLUTE NOT VERIFIED.

## Blocked / not proof
- OpenFOAM first check (2026-12-30): known DrivAerML dataset Cd 0.30351; coarse full Cd 0.32571 (+7.3%), half-car Cd 0.33070 (+9.0%, not converged). Candidate target Cd 0.220, predicted 0.220027; coarse full Cd 0.21059, half-car Cd 0.17415. Ranking direction is consistent, but absolute Cd is mesh-sensitive and NOT verified. `cfd_verified=false` for production claims until boundary layers, mesh convergence, rotating wheels, and matched validation pass.
- Parametric STL is not DrivAer mesh morph, not Class-A CAD, no wheels/suspension.
- Synthetic fallback exists and is labelled; synthetic numbers are not real proof.

## Next CFD proof
1. Boundary layers and mesh convergence coarse/medium/fine, residuals below 1e-4, stable Cd.
2. Rotating wheels / rolling road and matched known-car validation.
3. Run normal Cd 0.220 candidate vs safe-territory Cd 0.220 candidate, yaw/ride sweep.
4. Compare target/predicted/CFD Cd. Only then claim CFD-verified.

## Production checklist / blockers
- [x] Clean final ZIP rebuilt excluding caches, `.venv`, saved_runs, raw CSV, installed OpenFOAM/deps roots, DrivAerML raw STL, triSurface duplicates, polyMesh, OpenFOAM time/processor/postProcessing dirs, logs, binaries, and any `coefficient.dat`.
- [ ] CFD proof blocker: first check done, absolute Cd not verified; `cfd_verified=false` for production claims.
- [ ] Production deployment blocker: no push/deploy performed; live website still separate Rotunda showcase, workbench not deployed.
- [ ] Geometry blocker: parametric STL shell only, not DrivAer morph/Class-A CAD.
- [ ] Floor blocker: conservative floor is empirical-support guard, not CFD-certified floor.
