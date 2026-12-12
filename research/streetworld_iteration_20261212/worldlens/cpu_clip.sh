#!/bin/bash
set -e
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.mpl" TMPDIR="$PWD/tmp"
mkdir -p tmp
exec taskset -c 8,9,10 /root/autodl-tmp/_wsjob/streetworld_recam_20261212/official/venv/bin/python -Bu "$@"
