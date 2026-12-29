# Shadovane Production Readiness

Date: 2026-12-30
Scope: `gemini-safe-territory` workbench package only. No push, deploy, or spend was performed.
Verdict: **production-hardened local tool, not yet 100% production tool.**
The software shell is much closer. CFD proof, geometry fidelity, model-artifact
operations, async execution, and real deployment verification still block a
full production claim.

## Pass / fail checklist

### Packaging and delivery
- [x] PASS `pyproject.toml` has build backend, dynamic version from `api.__version__`, dependencies, API/dev extras, console script, URLs, licence metadata, package discovery.
- [x] PASS `MANIFEST.in` includes web/OpenFOAM/benchmark/docs and excludes saved runs/caches.
- [x] PASS `Dockerfile` exists: Python 3.12 slim, CPU torch first, non-root user, healthcheck, runs volume, FastAPI entrypoint.
- [x] PASS `docker-compose.yml` exists: localhost bind, read-only filesystem, tmpfs, cap-drop ALL, no-new-privileges, named runs volume, healthcheck.
- [x] PASS `.dockerignore` excludes venv/cache/saved runs/secrets/ZIPs.
- [ ] FAIL Docker image build/run not verified on this VM: no `docker` or `podman` binary available.
- [ ] FAIL Python distribution build not verified: `build` module not installed in project venv; CI installs dev extras and runs `python -m build`.
- [x] PASS CI workflow file exists at `.github/workflows/ci.yml`: Python 3.11/3.12, CPU torch, compile check, pytest, distribution build, Docker build and health smoke.
- [ ] FAIL CI has not run. It is local only until placed at a GitHub repository root or adjusted for a subdirectory. No push was authorized.
- [ ] FAIL No dependency lockfile, SBOM, vulnerability scan, or signed release artifact yet.

### API, validation, errors
- [x] PASS FastAPI and stdlib servers share service validation.
- [x] PASS Strict run validation: target Cd range/finite, body/wheel enums, sample/top-k/seed integer ranges, boolean type, unknown hardpoints, non-finite or absurd parameter values.
- [x] PASS Geometry export requires exact 8 hardpoints and exact 15 synthetic or 15 real aero parameters.
- [x] PASS Unknown JSON fields rejected in FastAPI schemas and stdlib POST handlers.
- [x] PASS `GET /api/health` is liveness only and does not initialize the model.
- [x] PASS `GET /api/version` returns package/API version.
- [x] PASS `GET /api/ready` returns 503 until engine is ready; `?warm=true` initializes it.
- [x] PASS Metadata includes version, runtime mode, calibration, floor-certification rule, and `cfd_verified=false`.
- [x] PASS Error responses use 400/401/404/405/413/415/422/429/500 appropriately.
- [x] PASS Validation errors do not echo submitted values; unhandled errors return generic `Internal server error`.
- [x] PASS Request body size limit, default 64 KiB, configurable by env.
- [x] PASS Per-client write rate limit, default 30/minute, configurable by env. This is a local guard, not a substitute for proxy rate limiting.
- [ ] FAIL Runs are synchronous and serialized. A long run can occupy a worker and hit proxy timeouts. Production needs an async job queue, job status/cancel endpoints, worker isolation, and timeouts.
- [ ] FAIL No OpenAPI contract snapshot or backward-compatibility test for response schemas yet.

### Saved runs and downloads
- [x] PASS Run IDs are regex-validated; path traversal such as `../secret` is rejected.
- [x] PASS Saved runs are written atomically with temp file, fsync, and replace.
- [x] PASS Save failures are logged, not silently swallowed.
- [x] PASS Saved-run list merges disk history after restart.
- [x] PASS Retention cap enforced in memory and on disk, default 200, configurable by env.
- [x] PASS Report JSON download exists.
- [x] PASS Report Markdown download exists.
- [x] PASS Candidate STL download exists with rank validation.
- [x] PASS Custom geometry STL endpoint exists in FastAPI and stdlib server.
- [ ] FAIL Saved runs are local JSON files only. Multi-instance production needs database/object storage, user ownership, access control, backup/restore tests, and migration policy.
- [ ] FAIL No run deletion/export-all/admin retention API yet.

### Config, logging, security basics
- [x] PASS Env config documented in `.env.example`: environment, host, port, CSV path, runs dir, retention, CORS, API key, body limit, rate limit, log level.
- [x] PASS Production wildcard CORS is rejected; default CORS is localhost only.
- [x] PASS Optional `SHADOVANE_API_KEY` protects write endpoints with constant-time comparison.
- [x] PASS Security headers: request ID, nosniff, frame deny, referrer policy, permissions policy, API no-store.
- [x] PASS Structured-enough logs: request ID, method, path, status, duration; engine/run lifecycle logs; exception logs server-side only.
- [x] PASS `SECURITY.md` documents private reporting and deployment rules.
- [ ] FAIL No user accounts, roles, per-user quotas, audit log, or tenant isolation.
- [ ] FAIL No TLS/domain/reverse-proxy configuration in this package. Compose binds localhost only by design.
- [ ] FAIL No metrics, tracing, dashboards, alerting, log rotation, or uptime monitoring wired.
- [ ] FAIL No secret manager integration. Env API key is acceptable for a single-host tool, not a full production platform.

### Licence and credits
- [x] PASS `LICENSE` added: MIT, Kartikey Singh.
- [x] PASS `NOTICE` credits DrivAerNet++, related repos, OpenFOAM as separate third-party solver, Python dependency licences, and honesty notice.
- [ ] FAIL Commercial/hosted use of real DrivAerNet++ data needs upstream licence confirmation. Existing AeroSurrogate notice says CC BY-NC 4.0 non-commercial research/education; do not assume commercial rights.
- [ ] FAIL Trademark/name clearance for public commercial launch is not documented here.

### Tests and smoke checks performed
- [x] PASS `tests/test_production.py`: 9 passed.
- [x] PASS `tests/test_api.py + tests/test_production.py`: 12 passed, 1 Starlette/httpx deprecation warning.
- [x] PASS `python -m compileall -q api tests/test_production.py`.
- [x] PASS `.venv/bin/python -m pip check`: no broken requirements.
- [x] PASS Health/version/readiness service smoke without engine warm-up.
- [ ] FAIL Full test suite was not rerun in this hardening pass; other agents were patching floor/UI/OpenFOAM in parallel. Latest completion file reports 22 synthetic and 22 real-CSV tests before this pass. Rerun full suite after parallel patches settle and rebuild final ZIP.
- [ ] FAIL No load test, soak test, browser E2E test, accessibility audit, or mobile device test in this pass.

## Exact remaining blockers to 100% production tool

1. **CFD absolute proof is missing.** OpenFOAM first check (2026-12-30): known DrivAerML dataset Cd 0.30351; coarse full Cd 0.32571 (+7.3%), half-car Cd 0.33070 (+9.0%, not converged). Candidate target Cd 0.220, predicted 0.220027; coarse full Cd 0.21059, half-car Cd 0.17415. Ranking direction is consistent, but absolute Cd is mesh-sensitive and NOT verified. `cfd_verified=false` for production claims until boundary layers, mesh convergence, rotating wheels, and matched validation pass.
2. **Geometry is parametric shell only.** It is watertight and 23-parameter mapped, but not a true DrivAer morph, not Class-A CAD, no rotating wheels/suspension/cooling packaging. Production engineering use needs CAD-grade geometry or a clearly bounded concept-stage label.
3. **Model startup trains/builds in-process.** No versioned model artifact, checksum, model registry, warm cache, or reproducibility manifest for teacher/student/VAE weights. Startup time, memory, and deterministic rebuild must be measured and controlled.
4. **Synchronous serialized compute.** One run at a time protects the model stack but limits throughput. Add job queue, workers, cancellation, progress, timeouts, and per-user quotas.
5. **Single-host storage.** Local JSON saved runs do not scale across instances and have no ownership/access control. Add database/object storage and tested backup/restore.
6. **Auth is optional API key only.** Public production needs real authentication, authorization, audit logs, and abuse controls at the edge.
7. **Deployment is not verified.** Docker build, CI run, distribution build, TLS proxy, domain, monitoring, alerting, rollback drill, and backup restore drill still need execution evidence.
8. **Dependency supply chain is not locked.** Add lockfile or pinned image digest, SBOM, vulnerability scanning, and release signing/provenance.
9. **Dataset rights are not cleared for commercial production.** Confirm DrivAerNet++ licence scope before hosted/commercial use with real data.
10. **Operational SLOs are undefined.** Define startup time, run latency, memory ceiling, error budget, data-retention policy, support/runbook owner, and incident process.
11. **OpenFOAM execution is not productionized.** Solver runs need isolated workers, CPU/RAM/time limits, case artifact storage, log capture, retry policy, and result parser tests against real coefficient files.
12. **Final package must be rebuilt after parallel patches.** Floor/UI/OpenFOAM changes and this hardening pass must land in one clean ZIP with full tests, benchmark, screenshots, and checksums.

## Production claim allowed today

Allowed: "Local production-hardened research workbench with real-data surrogate
benchmarks, trust-region routing, saved runs, report/STL downloads, Docker/CI
scaffolding, and honest CFD first-check status, absolute Cd not verified."

Not allowed: "100% production engineering tool", "CFD-verified", "certified
floor", "Class-A CAD", or "safe for production vehicle decisions" until the
blockers above are closed with measured evidence.
