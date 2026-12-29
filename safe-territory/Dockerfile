# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SHADOVANE_ENV=production \
    SHADOVANE_HOST=0.0.0.0 \
    SHADOVANE_PORT=8000 \
    SHADOVANE_RUNS_DIR=/data/saved_runs \
    SHADOVANE_LOG_LEVEL=INFO

WORKDIR /app

# Install CPU-only torch first; the default Linux wheel can pull multi-GB CUDA deps.
RUN python -m pip install --upgrade pip \
    && python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY api ./api
COPY shadovane_territory ./shadovane_territory
COPY web ./web
COPY benchmarks ./benchmarks
COPY openfoam ./openfoam

RUN python -m pip install ".[api]" \
    && useradd --create-home --uid 10001 shadovane \
    && mkdir -p /data/saved_runs \
    && chown -R shadovane:shadovane /app /data

USER shadovane
EXPOSE 8000
VOLUME ["/data/saved_runs"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).read()" || exit 1

# FastAPI is the production entrypoint. Put TLS/auth/rate limiting at the
# reverse proxy, or set SHADOVANE_API_KEY for write endpoints.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1"]
