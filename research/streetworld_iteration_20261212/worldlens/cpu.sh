#!/bin/bash
set -e
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.mpl" TMPDIR="$PWD/tmp"
mkdir -p tmp
exec taskset -c 8,9,10 /root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/mmlab_env/bin/python -Bu "$@"
