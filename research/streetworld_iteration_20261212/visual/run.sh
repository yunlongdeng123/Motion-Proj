#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/autodl-tmp/_wsjob/streetworld_recam_20261212
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$base/loop:$base/official:$base/official/repo"
py=$base/official/venv/bin/python
test ! -e "$2"
nice -n 5 "$py" -Bu experiments.py "$1" "$2"
echo "Queue complete" "$(date -Is)"
nice -n 10 "$py" -Bu "$base/eval/run_metrics.py" "$PWD/$2" --name "vis_$2" --expected raw track track_guard native_track_guard track_guard_brake track_guard_off track_guard_open
