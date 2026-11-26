#!/usr/bin/env bash
set -euo pipefail

DEVICE="${1:--1}"

python main.py \
  --config configs/smoke_toy.json \
  --device "${DEVICE}" \
  --log_tag smoke
