#!/usr/bin/env bash
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p outputs

sudo docker run --rm --gpus all --network=host --shm-size=8g \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e GPU_ID="${GPU_ID:-1}" \
    -e WATERMARK_BITS="${WATERMARK_BITS:-1011101001101001}" \
    -v "$PWD/data/nerf_synthetic:/app/data/nerf_synthetic" \
    -v "$PWD/outputs:/app/outputs" \
    -v "$PWD/run.sh:/app/run.sh:ro" \
    test-cert:cu121 bash /app/run.sh
