#!/usr/bin/env bash
set -euo pipefail

# Build (and optionally push) the linux/amd64 GCP Batch Spot GPU worker image.
# Usage:
#   ./worker/scripts/build_and_push.sh [IMAGE_TAG] [--push]
# Example:
#   ./worker/scripts/build_and_push.sh asia-northeast3-docker.pkg.dev/MY_PROJECT/highlight/worker:v1 --push

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_TAG="${1:-highlight-worker:local}"
PUSH_FLAG="${2:-}"

for weight in "models/yolo11s-pose.pt" "models/sam3.pt"; do
    if [[ ! -f "${REPO_ROOT}/${weight}" ]]; then
        echo "ERROR: Required model checkpoint is missing: ${REPO_ROOT}/${weight}" >&2
        echo "Download models before building the pre-baked worker image (see worker/README.md)." >&2
        exit 1
    fi
done
for opt_weight in "models/tracknetv3.pt" "models/yoloe-11s-seg.pt"; do
    if [[ -f "${REPO_ROOT}/${opt_weight}" ]]; then
        echo "Including optional checkpoint: ${opt_weight}"
    fi
done

echo "Building worker image (${IMAGE_TAG}) for linux/amd64..."
if [[ "${PUSH_FLAG}" == "--push" ]]; then
    docker buildx build \
        --platform linux/amd64 \
        -f "${REPO_ROOT}/worker/Dockerfile" \
        -t "${IMAGE_TAG}" \
        --push \
        "${REPO_ROOT}"
else
    docker buildx build \
        --platform linux/amd64 \
        -f "${REPO_ROOT}/worker/Dockerfile" \
        -t "${IMAGE_TAG}" \
        --load \
        "${REPO_ROOT}"
fi
