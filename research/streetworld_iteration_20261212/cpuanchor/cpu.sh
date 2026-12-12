#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp"
export XDG_CACHE_HOME="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp"
unset PYTHONPATH
exec nice -n 10 taskset -c 8,9 /root/autodl-tmp/envs/drivingeditor/bin/python -Bu "$@"
