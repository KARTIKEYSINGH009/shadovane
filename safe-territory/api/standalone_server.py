"""Stdlib HTTP server for Shadovane Safe Territory Workbench.

Use this when FastAPI/uvicorn are not installed:
    python -m api.standalone_server --port 8000

It shares validation, saved-run, report, and STL behaviour with FastAPI.
Production exposure still needs TLS and authentication at the edge or
SHADOVANE_API_KEY; see PRODUCTION_READINESS.md.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import mimetypes
import re
import time
import uuid
from collections import defaultdict, deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, unquote, urlsplit

from .service import WorkbenchService, validate_run_id
from .settings import Settings, configure_logging

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
_RUN_KEYS = {
    "target_cd",
    "body",
    "wheel",
    "hardpoints",
    "n_samples",
    "top_k",
    "compute_drag_tax",
    "seed",
}
_GEOMETRY_KEYS = {"body", "wheel", "hardpoints", "aero_params"}


def make_handler(service: WorkbenchService, settings: Optional[Settings] = None):
    cfg = settings or Settings.from_env()
    rate_windows: dict[str, deque[float]] = defaultdict(deque)

    class ShadovaneHandler(BaseHTTPRequestHandler):
        server_version = "Shadovane"
        sys_version = ""

        def _request_id(self) -> str:
            supplied = self.headers.get("X-Request-ID", "")
            if supplied and len(supplied) <= 128 and all(ch.isalnum() or ch in "-_" for ch in supplied):
                return supplied
            return uuid.uuid4().hex

        def _cors_origin(self) -> Optional[str]:
            origin = self.headers.get("Origin")
            if origin and origin.rstrip("/") in cfg.cors_origins:
                return origin
            return None

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
            extra_headers: Optional[dict] = None,
            *,
            head_only: bool = False,
        ):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-ID", self._request_id())
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            self.send_header("Cache-Control", "no-store")
            origin = self._cors_origin()
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key, X-Request-ID")
                self.send_header("Access-Control-Expose-Headers", "X-Request-ID, Content-Disposition")
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def _send_json(self, obj: object, status: int = 200, *, head_only: bool = False):
            self._send_bytes(
                json.dumps(obj).encode("utf-8"),
                "application/json; charset=utf-8",
                status=status,
                head_only=head_only,
            )

        def _error(self, status: int, detail: str):
            self._send_json({"detail": detail}, status=status)

        def _authorized_write(self) -> bool:
            if not cfg.api_key:
                return True
            return hmac.compare_digest(self.headers.get("X-API-Key", ""), cfg.api_key)

        def _rate_limited(self) -> bool:
            now = time.monotonic()
            window = rate_windows[self.client_address[0] if self.client_address else "unknown"]
            while window and now - window[0] >= 60:
                window.popleft()
            if len(window) >= cfg.rate_limit_per_minute:
                return True
            window.append(now)
            return False

        def do_OPTIONS(self):
            if self.headers.get("Origin") and not self._cors_origin():
                return self._error(403, "Origin not allowed")
            self._send_bytes(b"", "text/plain", status=204)

        def do_HEAD(self):
            self._handle_get(head_only=True)

        def do_GET(self):
            self._handle_get(head_only=False)

        def _handle_get(self, *, head_only: bool):
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)

            try:
                if path == "/api/health":
                    return self._send_json(service.health(), head_only=head_only)
                if path == "/api/version":
                    return self._send_json(service.version_info(), head_only=head_only)
                if path == "/api/ready":
                    warm = query.get("warm", ["false"])[0].lower() in {"1", "true", "yes"}
                    payload = service.readiness(warm=warm)
                    return self._send_json(
                        payload,
                        status=200 if payload["engine_ready"] else 503,
                        head_only=head_only,
                    )
                if path == "/api/metadata":
                    return self._send_json(service.get_metadata(), head_only=head_only)
                if path.startswith("/api/runs") and not self._authorized_write():
                    return self._error(401, "Invalid or missing API key")
                if path == "/api/runs":
                    raw_limit = query.get("limit", ["50"])[0]
                    try:
                        limit = int(raw_limit)
                    except ValueError:
                        return self._error(400, "limit must be an integer between 1 and 200")
                    return self._send_json({"runs": service.list_runs(limit=limit)}, head_only=head_only)

                match = re.fullmatch(r"/api/runs/([^/]+)/candidates/(\d+)/stl", path)
                if match:
                    run_id = validate_run_id(match.group(1))
                    rank = int(match.group(2))
                    data = service.export_candidate_stl(run_id, rank)
                    return self._send_bytes(
                        data,
                        "application/sla",
                        extra_headers={"Content-Disposition": f'attachment; filename="{run_id}_rank{rank}.stl"'},
                        head_only=head_only,
                    )

                match = re.fullmatch(r"/api/runs/([^/]+)/report\.json", path)
                if match:
                    run_id = validate_run_id(match.group(1))
                    data = service.export_report_json(run_id).encode("utf-8")
                    return self._send_bytes(
                        data,
                        "application/json; charset=utf-8",
                        extra_headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'},
                        head_only=head_only,
                    )

                match = re.fullmatch(r"/api/runs/([^/]+)/report\.md", path)
                if match:
                    run_id = validate_run_id(match.group(1))
                    data = service.export_report_markdown(run_id).encode("utf-8")
                    return self._send_bytes(
                        data,
                        "text/markdown; charset=utf-8",
                        extra_headers={"Content-Disposition": f'attachment; filename="{run_id}.md"'},
                        head_only=head_only,
                    )

                match = re.fullmatch(r"/api/runs/([^/]+)", path)
                if match:
                    run_id = validate_run_id(match.group(1))
                    rep = service.get_run(run_id)
                    if rep is None:
                        return self._error(404, "Run not found")
                    return self._send_json(rep, head_only=head_only)

                if path.startswith("/api/"):
                    return self._error(404, "Not found")

                if path in {"/", "/index.html"}:
                    target = WEB_DIR / "index.html"
                elif path.startswith("/static/"):
                    target = WEB_DIR / path[len("/static/") :]
                else:
                    target = WEB_DIR / path.lstrip("/")

                resolved = target.resolve()
                web_root = WEB_DIR.resolve()
                if resolved.is_file() and (resolved == web_root or web_root in resolved.parents):
                    ctype, _ = mimetypes.guess_type(str(resolved))
                    return self._send_bytes(
                        resolved.read_bytes(),
                        ctype or "application/octet-stream",
                        head_only=head_only,
                    )
                return self._error(HTTPStatus.NOT_FOUND, "Not found")
            except (KeyError, ValueError):
                return self._error(404, "Not found")
            except Exception:
                logger.exception("standalone GET failed path=%s", path)
                return self._error(500, "Internal server error")

        def do_POST(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/api/session/verify":
                if not self._authorized_write():
                    return self._error(401, "Invalid or missing API key")
                return self._send_json({
                    "signed_in": True,
                    "auth_required": bool(cfg.api_key),
                    "mode": "api_key" if cfg.api_key else "open_local",
                    "unlocks": ["live_generation", "downloads", "saved_runs"],
                })
            if path not in {"/api/run", "/api/geometry/stl"}:
                return self._error(404, "Not found")
            if not self._authorized_write():
                return self._error(401, "Invalid or missing API key")
            if self._rate_limited():
                return self._error(429, "Rate limit exceeded")

            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                return self._error(415, "Content-Type must be application/json")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._error(400, "Invalid Content-Length")
            if length < 0:
                return self._error(400, "Invalid Content-Length")
            if length > cfg.max_request_bytes:
                return self._error(413, "Request body too large")

            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body_json = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return self._error(400, "Request body must be valid JSON")
            if not isinstance(body_json, dict):
                return self._error(400, "Request body must be a JSON object")

            try:
                if path == "/api/run":
                    unknown = sorted(set(body_json) - _RUN_KEYS)
                    if unknown:
                        raise ValueError(f"Unknown field(s): {', '.join(unknown)}")
                    rep = service.execute_run(
                        target_cd=body_json.get("target_cd", 0.22),
                        body=body_json.get("body", "fastback"),
                        wheel=body_json.get("wheel", "WWC"),
                        hardpoints=body_json.get("hardpoints"),
                        n_samples=body_json.get("n_samples", 400),
                        top_k=body_json.get("top_k", 6),
                        compute_drag_tax=body_json.get("compute_drag_tax", True),
                        seed=body_json.get("seed", 42),
                    )
                    return self._send_json(rep, status=200)

                unknown = sorted(set(body_json) - _GEOMETRY_KEYS)
                if unknown:
                    raise ValueError(f"Unknown field(s): {', '.join(unknown)}")
                if "hardpoints" not in body_json or "aero_params" not in body_json:
                    raise ValueError("hardpoints and aero_params are required")
                data = service.export_geometry_stl(
                    body=body_json.get("body", "fastback"),
                    wheel=body_json.get("wheel", "WWC"),
                    hardpoints=body_json["hardpoints"],
                    aero_params=body_json["aero_params"],
                )
                body = body_json.get("body", "fastback")
                wheel = body_json.get("wheel", "WWC")
                return self._send_bytes(
                    data,
                    "application/sla",
                    extra_headers={"Content-Disposition": f'attachment; filename="shadovane_{body}_{wheel}.stl"'},
                )
            except ValueError as exc:
                return self._error(400, str(exc))
            except Exception:
                logger.exception("standalone POST failed path=%s", path)
                return self._error(500, "Internal server error")

        def _method_not_allowed(self):
            self._send_json(
                {"detail": "Method not allowed"},
                status=405,
            )

        do_PUT = _method_not_allowed
        do_PATCH = _method_not_allowed
        do_DELETE = _method_not_allowed

        def log_message(self, format: str, *args):
            logger.info("%s - %s", self.client_address[0], format % args)

    return ShadovaneHandler


def run_server(
    host: Optional[str] = None,
    port: Optional[int] = None,
    service: Optional[WorkbenchService] = None,
    settings: Optional[Settings] = None,
    *,
    warm_engine: bool = True,
):
    cfg = settings or Settings.from_env()
    configure_logging(cfg.log_level)
    svc = service or WorkbenchService(
        csv_path=cfg.csv_path,
        runs_dir=cfg.runs_dir,
        max_saved_runs=cfg.max_saved_runs,
    )
    if warm_engine:
        _ = svc.engine
    bind_host = host or cfg.host
    bind_port = cfg.port if port is None else port
    server = ThreadingHTTPServer((bind_host, bind_port), make_handler(svc, cfg))
    logger.info("Shadovane Safe Territory Workbench listening on http://%s:%s", bind_host, bind_port)
    print(f"Shadovane Safe Territory Workbench listening on http://{bind_host}:{bind_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Shadovane Safe Territory Workbench server.")
    parser.add_argument("--host", default=None, help="Bind host (default: SHADOVANE_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: SHADOVANE_PORT or 8000)")
    parser.add_argument("--no-warm", action="store_true", help="Do not initialize the engine before binding")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, warm_engine=not args.no_warm)


if __name__ == "__main__":
    main()
