"""FastAPI Workbench Backend for Shadovane Safe Territory.

Run with:
    uvicorn api.app:app --host 127.0.0.1 --port 8000

Production configuration is environment-backed; see .env.example and
PRODUCTION_READINESS.md. Do not expose this API publicly without TLS,
authentication at the edge or SHADOVANE_API_KEY, and explicit CORS origins.
"""

from __future__ import annotations

import hmac
import logging
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path as ApiPath, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from .schemas import GeometryExportRequest, RunRequest
from .service import WorkbenchService, validate_run_id
from .settings import Settings, configure_logging

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
settings = Settings.from_env()
configure_logging(settings.log_level)
service = WorkbenchService(
    csv_path=settings.csv_path,
    runs_dir=settings.runs_dir,
    max_saved_runs=settings.max_saved_runs,
)

app = FastAPI(
    title="Shadovane Safe Territory Workbench API",
    version=__version__,
    description=(
        "Target-first inverse automotive aerodynamics with trust-region routing "
        "(DatumDual + MarginForge v1 + ProofBound + Parametric STL). "
        "ACCEPT means inside surrogate trust region only, not CFD-verified. "
        "Conservative floor=max(raw, empirical local q05 k=25); raw below empirical support or below 0.2055 fastback WWC "
        "is labelled VERIFY_CFD with certification_status=not_certified, not a "
        "certified floor claim, until real CFD verifies it."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    expose_headers=["X-Request-ID", "Content-Disposition"],
)

_rate_windows: dict[str, deque[float]] = defaultdict(deque)


def _client_key(request: Request) -> str:
    # Do not trust X-Forwarded-For here; a reverse proxy should enforce its
    # own client-IP rate limit. This is a local abuse guard only.
    return request.client.host if request.client else "unknown"


def _rate_limited(request: Request) -> bool:
    now = time.monotonic()
    window = _rate_windows[_client_key(request)]
    while window and now - window[0] >= 60:
        window.popleft()
    if len(window) >= settings.rate_limit_per_minute:
        return True
    window.append(now)
    return False


@app.middleware("http")
async def production_guardrails(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    if len(request_id) > 128 or not all(ch.isalnum() or ch in "-_" for ch in request_id):
        request_id = uuid.uuid4().hex
    started = time.perf_counter()

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            too_large = int(content_length) > settings.max_request_bytes
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
        if too_large:
            return JSONResponse({"detail": "Request body too large"}, status_code=413)

    is_write = request.method == "POST" and request.url.path.startswith("/api/")
    # Saved runs and downloads are signed-in only when a key is configured.
    is_protected_read = request.method == "GET" and request.url.path.startswith("/api/runs")
    if (is_write or is_protected_read) and settings.api_key:
        supplied = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(supplied, settings.api_key):
            return JSONResponse({"detail": "Invalid or missing API key"}, status_code=401)
    if is_write and _rate_limited(request):
        return JSONResponse({"detail": "Rate limit exceeded"}, status_code=429)

    try:
        response = await call_next(request)
    except Exception:
        logger.exception("unhandled request failure request_id=%s path=%s", request_id, request.url.path)
        response = JSONResponse({"detail": "Internal server error"}, status_code=500)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
    logger.info(
        "request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - started) * 1000,
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # Keep field-level detail for clients, without echoing submitted values.
    detail = [
        {"loc": list(error.get("loc", ())), "msg": error.get("msg", "Invalid input"), "type": error.get("type")}
        for error in exc.errors()
    ]
    return JSONResponse({"detail": detail}, status_code=422)


def _safe_run_id(run_id: str) -> str:
    try:
        return validate_run_id(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc


@app.get("/api/health")
def health() -> dict:
    return service.health()


@app.get("/api/version")
def version() -> dict:
    return service.version_info()


@app.get("/api/ready")
def ready(warm: bool = Query(default=False)) -> JSONResponse:
    payload = service.readiness(warm=warm)
    return JSONResponse(payload, status_code=200 if payload["engine_ready"] else 503)


@app.post("/api/session/verify")
def verify_session(request: Request) -> dict:
    """API-key sign-in check. No accounts, no passwords stored.

    With SHADOVANE_API_KEY set, the middleware has already rejected a bad
    key with 401 before this runs. Without a key, the backend is open
    local mode and sign-in is not required.
    """
    return {
        "signed_in": True,
        "auth_required": bool(settings.api_key),
        "mode": "api_key" if settings.api_key else "open_local",
        "unlocks": ["live_generation", "downloads", "saved_runs"],
    }


@app.get("/api/metadata")
def metadata() -> dict:
    return service.get_metadata()


@app.post("/api/run")
def run_territory(req: RunRequest) -> dict:
    try:
        return service.execute_run(
            target_cd=req.target_cd,
            body=req.body,
            wheel=req.wheel,
            hardpoints=req.hardpoints,
            n_samples=req.n_samples,
            top_k=req.top_k,
            compute_drag_tax=req.compute_drag_tax,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/runs")
def list_runs(limit: int = Query(default=50, ge=1, le=200)) -> dict:
    return {"runs": service.list_runs(limit=limit)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    run_id = _safe_run_id(run_id)
    try:
        rep = service.get_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    if rep is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return rep


@app.get("/api/runs/{run_id}/report.json")
def download_report_json(run_id: str) -> Response:
    run_id = _safe_run_id(run_id)
    try:
        payload = service.export_report_json(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'},
    )


@app.get("/api/runs/{run_id}/report.md")
def download_report_md(run_id: str) -> PlainTextResponse:
    run_id = _safe_run_id(run_id)
    try:
        md = service.export_report_markdown(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    return PlainTextResponse(
        content=md,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{run_id}.md"'},
    )


@app.get("/api/runs/{run_id}/candidates/{rank}/stl")
def download_candidate_stl(
    run_id: str,
    rank: Annotated[int, ApiPath(ge=1, le=12)],
) -> Response:
    run_id = _safe_run_id(run_id)
    try:
        stl_bytes = service.export_candidate_stl(run_id, rank)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Candidate not found") from exc
    return Response(
        content=stl_bytes,
        media_type="application/sla",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_rank{rank}.stl"'},
    )


@app.post("/api/geometry/stl")
def export_custom_stl(req: GeometryExportRequest) -> Response:
    try:
        stl_bytes = service.export_geometry_stl(
            body=req.body,
            wheel=req.wheel,
            hardpoints=req.hardpoints,
            aero_params=req.aero_params,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=stl_bytes,
        media_type="application/sla",
        headers={"Content-Disposition": f'attachment; filename="shadovane_{req.body}_{req.wheel}.stl"'},
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(WEB_DIR / "index.html"))
