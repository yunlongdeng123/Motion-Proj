#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/autodl-tmp/_wsjob/streetworld_recam_20261212
mkdir -p tmp
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OMP_WAIT_POLICY=passive NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp"
export PYTHONPATH="$PWD/../visual:$base/loop:$base/official:$base/official/repo"
exec nice -n 8 taskset -c 12-13 "$base/official/venv/bin/python" -Bu "$@"
