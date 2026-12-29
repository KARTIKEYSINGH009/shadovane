"""Environment-backed runtime settings and logging for the workbench API."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from . import __version__

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
)


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _env_origins() -> tuple[str, ...]:
    raw = os.environ.get("SHADOVANE_CORS_ORIGINS", "").strip()
    if not raw:
        return DEFAULT_CORS_ORIGINS
    origins = tuple(origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip())
    if "*" in origins and os.environ.get("SHADOVANE_ENV", "development").lower() == "production":
        raise ValueError("SHADOVANE_CORS_ORIGINS must not contain '*' in production")
    return origins


@dataclass(frozen=True)
class Settings:
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    csv_path: str | None = None
    runs_dir: Path = ROOT_DIR / "reports" / "saved_runs"
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    api_key: str | None = None
    max_request_bytes: int = 64 * 1024
    rate_limit_per_minute: int = 30
    max_saved_runs: int = 200
    log_level: str = "INFO"
    version: str = __version__

    @classmethod
    def from_env(cls) -> "Settings":
        runs_dir_raw = os.environ.get("SHADOVANE_RUNS_DIR", "").strip()
        return cls(
            environment=os.environ.get("SHADOVANE_ENV", "development").strip().lower() or "development",
            host=os.environ.get("SHADOVANE_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_env_int("SHADOVANE_PORT", 8000, minimum=1, maximum=65535),
            csv_path=os.environ.get("SHADOVANE_CSV_PATH") or None,
            runs_dir=Path(runs_dir_raw).expanduser() if runs_dir_raw else ROOT_DIR / "reports" / "saved_runs",
            cors_origins=_env_origins(),
            api_key=os.environ.get("SHADOVANE_API_KEY") or None,
            max_request_bytes=_env_int(
                "SHADOVANE_MAX_REQUEST_BYTES", 64 * 1024, minimum=1024, maximum=10 * 1024 * 1024
            ),
            rate_limit_per_minute=_env_int(
                "SHADOVANE_RATE_LIMIT_PER_MINUTE", 30, minimum=1, maximum=10000
            ),
            max_saved_runs=_env_int("SHADOVANE_MAX_SAVED_RUNS", 200, minimum=1, maximum=100000),
            log_level=os.environ.get("SHADOVANE_LOG_LEVEL", "INFO").strip().upper() or "INFO",
        )


def configure_logging(level: str = "INFO") -> None:
    """Configure process logging once, without overriding an embedding app."""
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
