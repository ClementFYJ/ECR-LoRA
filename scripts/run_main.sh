#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-imagenet-a}"
GPU="${2:-0}"
SEEDS="${3:-0 1 2}"

python main.py \
  --config "configs/${DATASET}.json" \
  --device "${GPU}" \
  --seed ${SEEDS}
