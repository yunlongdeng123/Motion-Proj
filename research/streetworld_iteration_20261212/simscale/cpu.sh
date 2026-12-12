#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 GDAL_NUM_THREADS=1
export NAVSIM_DEVKIT_ROOT="$PWD/upstream" NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$PWD/data/nuplan-maps-v1.0"
export NAVSIM_EXP_ROOT="$PWD/exp" OPENSCENE_DATA_ROOT="$PWD/data" PYTHONPATH="$PWD/deps:$PWD/add:$PWD/upstream"
P=../../closed_loop_hugsim_20261203/ltf_env/bin/python
exec taskset -c "${SIM_CPU_SET:-122-127}" "$P" -Bu "$@"
