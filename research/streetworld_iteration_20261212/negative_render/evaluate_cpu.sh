#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=""
py=/root/autodl-tmp/envs/drivingeditor/bin/python
test -s capture.json
test -s history_visible.npz
test -s independent_returns.npz
taskset -c 24-25 "$py" -Bu analysis_road.py
taskset -c 24-25 "$py" -Bu verify_output.py
taskset -c 24-25 "$py" -Bu ray_attribution.py --compare
taskset -c 24-25 "$py" -Bu brief.py
