#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export PYTHONDONTWRITEBYTECODE=1
export PATH="/root/autodl-tmp/envs/drivingeditor/bin:$PATH"
exec /root/autodl-tmp/envs/drivingeditor/bin/python -u ops/run_vehicle_boxes.py "$@"
