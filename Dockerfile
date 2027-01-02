# FastAPI + shunya library (Timescale-backed API). Build from repo root.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra api --extra timescale --extra ml --no-install-project

COPY shunya/ shunya/
COPY api/ api/
COPY algorithms/ algorithms/

RUN uv sync --frozen --no-dev --extra api --extra timescale --extra ml

COPY scripts/ scripts/
COPY docker/api-entrypoint.sh /api-entrypoint.sh
COPY docker/compose-bootstrap.sh docker/compose-bootstrap.sh
COPY docker/compose_bootstrap_probe.py docker/compose_bootstrap_probe.py
RUN chmod +x /api-entrypoint.sh docker/compose-bootstrap.sh

EXPOSE 8000
ENTRYPOINT ["/api-entrypoint.sh"]
CMD ["uv", "run", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
