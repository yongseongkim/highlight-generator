# syntax=docker/dockerfile:1.7

ARG NODE_IMAGE=node:22-alpine
ARG PYTHON_IMAGE=python:3.11-slim
ARG UV_VERSION=0.11

# Stage 1: build static frontend/dist (no separate Node/SSR frontend pod).
FROM ${NODE_IMAGE} AS frontend-builder

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/public ./public
COPY frontend/src ./src
RUN npm run build

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv-bin

# Stage 2: lean FastAPI + PostgreSQL runtime serving API and Same-Origin static dist.
FROM ${PYTHON_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/tmp \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH="/app/backend/.venv/bin:${PATH}" \
    PYTHONPATH="/app:/app/backend" \
    PYTHONUNBUFFERED="1"

# ffmpeg is used only for 1-frame court preview extraction (no GPU/PyTorch deps).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv-bin /uv /uvx /usr/local/bin/

WORKDIR /app
COPY backend/pyproject.toml backend/uv.lock* /app/backend/
RUN uv sync --directory /app/backend --no-dev --extra oci

COPY worker /app/worker
COPY backend/app /app/backend/app
COPY backend/scripts /app/backend/scripts
COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/backend/data \
    && chown -R 10001:10001 /app/backend/data

LABEL org.opencontainers.image.source="https://github.com/yongseongkim/highlight-generator"

USER 10001:10001
EXPOSE 8000

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
