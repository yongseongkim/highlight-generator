# syntax=docker/dockerfile:1.7

ARG CUDA_IMAGE=nvidia/cuda:12.8.0-runtime-ubuntu24.04
ARG UV_VERSION=0.11

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv-bin

# Stage 1: install Python 3.11 and frozen CUDA dependencies via uv.
FROM ${CUDA_IMAGE} AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_TOOL_DIR=/opt/uv-tools \
    UV_TOOL_BIN_DIR=/usr/local/bin \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv-bin /uv /uvx /usr/local/bin/

WORKDIR /app
COPY .python-version pyproject.toml uv.lock ./
COPY worker ./worker

# Install locked dependencies into /app/.venv and yt-dlp into /opt/uv-tools without altering uv.lock.
RUN uv sync --frozen --no-dev \
    && uv tool install yt-dlp

# Stage 2: lean CUDA 12.8 runtime with NVDEC video capability, yt-dlp/ffmpeg, and pre-baked weights.
FROM ${CUDA_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    # `video` capability is required so NVIDIA Container Toolkit mounts libnvcuvid.so for PyNvVideoCodec.
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH="/app" \
    HIGHLIGHT_MODELS_DIR="/app/models" \
    YOLO_CONFIG_DIR="/tmp/ultralytics" \
    ULTRALYTICS_AUTOINSTALL="false" \
    TMPDIR="/work" \
    PYTHONUNBUFFERED="1"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /usr/sbin/nologin worker \
    && mkdir -p /work /tmp/ultralytics /app/models \
    && chown -R worker:worker /work /tmp/ultralytics

WORKDIR /app

COPY --from=builder /opt/uv-python /opt/uv-python
COPY --from=builder /opt/uv-tools /opt/uv-tools
COPY --from=builder /usr/local/bin/yt-dlp /usr/local/bin/yt-dlp
COPY --from=builder /app/.venv /app/.venv
COPY worker ./worker
# Pre-bake required default weights (YOLO11-pose + SAM 3) and optional TrackNetV3 / YOLOE weights if present.
COPY models/yolo11s-pose.pt models/sam3.pt models/tracknetv3.p[t] models/yoloe-11s-seg.p[t] /app/models/

USER worker

ENTRYPOINT ["/app/.venv/bin/python", "-m", "worker.run_job"]
