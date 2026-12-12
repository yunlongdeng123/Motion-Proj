#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/autodl-tmp/_wsjob/streetworld_recam_20261212
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$base/loop:$base/official:$base/official/repo"
export TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/.mpl"
exec taskset -c 24-25 "$base/official/venv/bin/python" -Bu "$@"
