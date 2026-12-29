# Shadovane Safe Territory

Target-first inverse automotive aerodynamics with trust-region routing, hardpoint drag-tax pricing, multi-family perturbation ranking, watertight parametric STL export, and an OpenFOAM CFD proof package.

- **Shadovane repo:** https://github.com/KARTIKEYSINGH009/shadovane
- **AeroSurrogate repo:** https://github.com/KARTIKEYSINGH009/aerosurrogate
- **Solveto repo:** https://github.com/KARTIKEYSINGH009/solveto
- **Live demos:** https://shadovane.vercel.app · https://aerosurrogate.vercel.app · https://solveto-aero.vercel.app

## What Shadovane Does
Normal aerodynamic design picks a shape and then measures drag. Shadovane inverts the workflow: you fix **8 vehicle platform hardpoints**, pick a **body style** (`estateback`, `fastback`, `notchback`), **wheel type** (`WW`, `WWC`, `WWS`), and a **target Cd**. Shadovane generates diverse 15-parameter aerodynamic candidates, re-ranks them with the pooled AeroSurrogate ensemble, evaluates **safe aerodynamic territory** (DatumDual + MarginForge v1), routes every candidate through **ProofBound** (`ACCEPT / VERIFY_CFD / REJECT`), exports watertight parametric STL geometry, and prepares runnable OpenFOAM verification cases.

## Architecture
1. `shadovane_territory/models.py` — Exact AeroSurrogate pooled recipe in real mode (`build_features`/`make_models`/`fit_blend_weights`, train-OOF blend weights 0.4831/0.1278/0.3891, HistGBDT backend), differentiable PyTorch `StudentJudge`, and surrogate-guided `ConditionalAeroVAE` (15 aero params conditioned on target Cd, 8 hardpoints, body, wheel).
2. `shadovane_territory/proofbound.py` — Split-conformal 90%/95% intervals calibrated on `val`, 5-NN Euclidean OOD distance in 23D space, student–ensemble disagreement, and `ACCEPT / VERIFY_CFD / REJECT` routing (`val q80 / q95`). Also owns floor caution: raw below empirical local q05 support, or below `0.2055` for fastback WWC, is downgraded `ACCEPT -> VERIFY_CFD`, not certified.
3. `shadovane_territory/datumdual.py` — Trust-region-constrained aerodynamic floor search, unconstrained reward-hacking audit, and symmetric re-optimized hardpoint drag tax across all 8 hardpoints. `FloorEstimate` reports raw floor, empirical local min/q05 from k=25 nearest same body/wheel train cars by hardpoints, conservative floor `max(raw, q05)`, `floor_caution`, gate, certification status/note. Reachability uses conservative floor.
4. `shadovane_territory/marginforge.py` — Six name-resolved perturbation families, common random numbers, antithetic pairs, predeclared pure stability score, unseen-perturbation Spearman validation with bootstrap CI.
5. `shadovane_territory/geometry.py` — All-23-real-parameter delta-mapped closed car-shell mesh builder (no invented aero defaults, no silent clipping), binary/ASCII STL exporter, watertight/manifold/Euler ($\chi=2$) checks, Möller–Trumbore self-intersection audit, and hardpoint dimension checks.
6. `openfoam/` — Steady RANS (`simpleFoam` + `snappyHexMesh` + `kOmegaSST` + `forceCoeffs`) templates, `prepare_case.py`, `run_sweep.py` (yaw $	imes$ ride-height), and `compare_cfd.py`.
7. `api/` & `web/` — FastAPI server (`api/app.py`), zero-dependency stdlib fallback server (`api/standalone_server.py`), matte dark-studio engineering workbench (`web/`), and drop-in React component (`web/react/SafeTerritoryWorkbench.tsx`).

## Quick Start (Free Tools Only)
```bash
# 1. Install dependencies into the project-local venv (free tools only).
#    CPU torch first, so pip does not pull the multi-GB CUDA build.
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

# 2. Run the workbench (FastAPI)
.venv/bin/uvicorn api.app:app --reload --port 8000

# OR run with zero extra web dependencies (stdlib HTTP server)
.venv/bin/python -m api.standalone_server --port 8000

# Optional: point to your local real DrivAerNet++ 23-parameter CSV (4,051 usable designs)
export SHADOVANE_CSV_PATH=/path/to/drivaernet_23params.csv
.venv/bin/python -m api.standalone_server --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## Run Tests & Benchmarks
```bash
# Full test suite, including the FastAPI TestClient test (unittest or pytest).
# Without SHADOVANE_CSV_PATH the fixture uses a small synthetic engine.
.venv/bin/python -m unittest discover -s tests -v
# or: .venv/bin/pytest -v

# Genuine real-data run: the test fixture honours SHADOVANE_CSV_PATH and
# builds the engine on that CSV (a set-but-missing path is an error, never a
# silent synthetic fallback).
SHADOVANE_CSV_PATH=/path/to/drivaer_merged_for_gemini.csv \
  .venv/bin/python -m unittest discover -s tests -v

# Run full benchmark suite and regenerate reports/
.venv/bin/python benchmarks/run_benchmark.py --csv /path/to/drivaer_merged_for_gemini.csv
```

## Measured Reference Numbers (DrivAerNet++ 4,051 Usable Designs)
- **AeroSurrogate pooled ensemble:** val $R^2$ `0.9042`, test $R^2$ `0.9168`, test MAE `0.00522`, conformal `+/-0.0107` (90%) / `+/-0.0136` (95%), latency `~0.6 ms`. Caveat: `GroupKFold` $R^2 = 0.8881$ below `0.895` proof bar.
- **Shadovane Phase 2:** student vs. teacher MAE `0.00115` (val) / `0.00112` (test); student vs. true test $R^2 = 0.9144$, MAE `0.00528`; fastback WWC median error `0.00108` at target `0.22`, floor near `0.2055` at mean hardpoints, `~0.001` low-side bias at `0.22 / 0.25`.
- **Trust-Region 2026-12-29 run (`n=2000`, fastback WWC target `0.220`):** teacher test $R^2 = 0.9160$, MAE `0.00525`; conformal 90% `+/-0.01136` (`91.6%` cov), 95% `+/-0.01352` (`94.8%` cov); generated gate counts `ACCEPT 35 / VERIFY_CFD 1963 / REJECT 2`; unconstrained floor `0.19728` student / `0.20071` ensemble caught and `REJECT`ed. Full JSON preserved in `reports/measured_trust_region_2026_12_29.json`.

## Honest Limits (Read Before Claiming Proof)
1. **CFD first check, absolute Cd not verified:** OpenFOAM first check (2026-12-30): known DrivAerML dataset Cd 0.30351; coarse full Cd 0.32571 (+7.3%), half-car Cd 0.33070 (+9.0%, not converged). Candidate target Cd 0.220, predicted 0.220027; coarse full Cd 0.21059, half-car Cd 0.17415. Ranking direction is consistent, but absolute Cd is mesh-sensitive and NOT verified. `cfd_verified=false` for production claims until boundary layers, mesh convergence, rotating wheels, and matched validation pass.
2. **`ACCEPT` is routing, not proof:** `ACCEPT` strictly means inside the calibrated tabular surrogate trust region (`val q80` disagreement and 5-NN OOD), never wind-tunnel or CFD certification.
3. **Offline synthetic fallback:** When `SHADOVANE_CSV_PATH` is not supplied, the engine runs on `CALIBRATED_SYNTHETIC_LOCAL` (explicitly tagged in every API payload and report). A supplied-but-missing CSV path is an error, never a silent synthetic fallback.
4. **Parametric STL vs. real DrivAer morph:** `geometry.py` exports a watertight parametric car-shell loft for dimensional checks and OpenFOAM pipeline validation—not a true DrivAerNet++ FFD mesh morph, not Class-A surfacing, and without rotating wheels/suspension.
5. **Competitive honesty:** Shadovane is not claimed to outperform PhysicsX or Neural Concept overall. Its wedge is target-first inverse design around fixed hardpoints with explicit safe-territory and solver-verified routing.
6. **Conservative floor and floor caution:** Conservative floor = `max(raw trust-region floor, empirical local q05 Cd from k=25 nearest same body/wheel train cars by normalized hardpoints)`. Empirical min is reported for audit; q05 is support. Reachability uses conservative floor strictly. Raw below empirical q05, or below `0.2055` for fastback WWC, sets `floor_caution=true`, downgrades `ACCEPT -> VERIFY_CFD`, and remains **not certified** until real CFD. Latest real fastback WWC: raw `0.20217`, empirical min `0.21031`, q05/conservative `0.21088`, so target `0.21` is not reachable on conservative basis and `0.22` is. Report/API/UI show raw + conservative. No floor is certified without CFD.

See `REAL_DATA_RESULTS.md` for real-data passes. Latest Gemini-audit rerun: teacher test R2 0.9160 MAE 0.00525, primary gate 17/463/20 (92.6% VERIFY_CFD; UI proof card retains audit benchmark 92.8%, 464/500), MarginForge Spearman 0.653 latest (audit card 0.628), geometry 23/23 params used with 0 clipped.

## Final completion run, 2026-12-30
- Tests: 31 passed in pushed safe-territory suite. Earlier passes: 22 synthetic pytest, 22 real-CSV pytest. FastAPI TestClient included. Dependencies pin `pydantic>=2.7,<3`, `fastapi>=0.115,<1.0` (installed pydantic 2.14.4, FastAPI 0.170.3).
- Real benchmark rerun: runtime `REAL_DRIVAERNET_CSV`, teacher test R2 0.9160 MAE 0.00525, conformal 90 coverage 91.6%, 95 coverage 95.0%.
- Target sweep median ensemble error: Cd 0.20 = 0.00600, 0.21 = 0.00154, 0.22 = 0.00107, 0.25 = 0.00085.
- Floors raw/conservative: estateback 0.23329/0.23877, fastback 0.20217/0.21088, notchback 0.20603/0.20822. All floor_caution=true, VERIFY_CFD/not certified because raw is below empirical q05. Unconstrained reward-hacking floors REJECT.
- MarginForge latest Spearman 0.653, p=1.4e-30, CI [0.558,0.740], surrogate-internal only. UI audit proof card shows prior 0.628 benchmark.
- UI screenshots: `reports/ui-desktop.png`, `reports/ui-mobile.png`.
- OpenFOAM: OpenFOAM first check (2026-12-30): known DrivAerML dataset Cd 0.30351; coarse full Cd 0.32571 (+7.3%), half-car Cd 0.33070 (+9.0%, not converged). Candidate target Cd 0.220, predicted 0.220027; coarse full Cd 0.21059, half-car Cd 0.17415. Ranking direction is consistent, but absolute Cd is mesh-sensitive and NOT verified. `cfd_verified=false` for production claims until boundary layers, mesh convergence, rotating wheels, and matched validation pass. See `OPENFOAM_PROOF_STATUS.md`.
- Synthetic fallback numbers are labelled synthetic and are not real-data proof.

## Production deploy and runbook

Full checklist and remaining blockers: `PRODUCTION_READINESS.md`.
Configuration template: `.env.example`. Security rules: `SECURITY.md`.
Licence and dataset credits: `LICENSE`, `NOTICE`.

### Local production-style run
```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[api,dev]"
export SHADOVANE_ENV=production
export SHADOVANE_CORS_ORIGINS=http://127.0.0.1:8000,http://localhost:8000
export SHADOVANE_CSV_PATH=/absolute/path/to/drivaer_merged_for_gemini.csv
export SHADOVANE_RUNS_DIR=/absolute/path/to/saved_runs
# Optional write protection; clients send X-API-Key on POST endpoints.
# export SHADOVANE_API_KEY='replace-with-long-random-secret'
.venv/bin/uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Stdlib fallback:
```bash
.venv/bin/python -m api.standalone_server --host 127.0.0.1 --port 8000
# or, after package install:
shadovane-server --host 127.0.0.1 --port 8000
```

### Docker Compose
```bash
cp .env.example .env
# Edit .env: explicit CORS origins, API key if exposed, CSV path if mounted.
docker compose up --build -d
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS http://127.0.0.1:8000/api/version
curl -fsS 'http://127.0.0.1:8000/api/ready?warm=true'
docker compose logs -f shadovane
docker compose down
```
Compose binds localhost only, runs non-root/read-only, drops capabilities,
and stores saved runs in the `shadovane-runs` volume. Mount the real CSV
read-only; never bake it or secrets into the image. Public deployment needs
a TLS reverse proxy, authentication, explicit CORS, proxy rate limits, log
rotation, backups of the runs volume, and monitoring on `/api/health` plus
`/api/ready`.

### API operations
- `GET /api/health`: liveness, version, engine-ready flag; does not load model.
- `GET /api/version`: package/API version.
- `GET /api/ready?warm=true`: readiness; warms engine when requested.
- `GET /api/metadata`: runtime mode, parameters, calibration, honest limits.
- `POST /api/run`: strict validated run; saved atomically under runs dir.
- `GET /api/runs?limit=50`: saved-run summaries, including after restart.
- `GET /api/runs/{run_id}`: full report JSON.
- `GET /api/runs/{run_id}/report.json|report.md`: report downloads.
- `GET /api/runs/{run_id}/candidates/{rank}/stl`: candidate STL download.
- `POST /api/geometry/stl`: exact 8-hardpoint + 15-aero STL export.

Write endpoints enforce body-size and per-client rate limits. When
`SHADOVANE_API_KEY` is set, writes require `X-API-Key`. Errors do not echo
submitted values or internal exception text. Logs include request ID,
method, path, status, and duration; do not log API keys or dataset contents.

### Backup, rollback, incident basics
1. Back up the saved-runs volume and the exact CSV/version used.
2. Record image tag, package version, CSV checksum, and benchmark report.
3. Roll back by redeploying the previous image tag; saved-run JSON is
   backward-read with floor-caution relabelling for pre-rule runs.
4. If readiness fails, check CSV path/permissions, memory, disk, and logs.
5. If synthetic mode appears in production, stop traffic: `SHADOVANE_CSV_PATH`
   is unset or wrong. Synthetic output is not production proof.
6. If CFD status is claimed anywhere without parsed solver output, treat it
   as a release-blocking honesty defect.
