# syntax=docker/dockerfile:1.7

ARG PYTHON_IMAGE=python:3.11-slim
ARG UV_VERSION=0.11

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv-bin

FROM ${PYTHON_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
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

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/backend/data /app/frontend/dist \
    && chown -R appuser:appuser /app/backend/data

USER appuser
EXPOSE 8000

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
