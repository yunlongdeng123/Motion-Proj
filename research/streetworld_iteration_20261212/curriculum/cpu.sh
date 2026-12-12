#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sim="$(cd ../simscale && pwd)"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 GDAL_NUM_THREADS=1
export NAVSIM_DEVKIT_ROOT="$sim/upstream" NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$sim/data/nuplan-maps-v1.0"
export NAVSIM_EXP_ROOT="$PWD/exp" OPENSCENE_DATA_ROOT="$sim/data" PYTHONPATH="$sim:$sim/deps:$sim/add:$sim/upstream"
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.mpl"
mkdir -p "$TMPDIR" "$PWD/exp"
for f in data prepared upstream; do
  if ! test -e "$f"; then ln -s "$sim/$f" "$f"; fi
  test "$(readlink -f "$f")" = "$sim/$f"
done
exec taskset -c 24-25 nice -n 12 ../../closed_loop_hugsim_20261203/ltf_env/bin/python -Bu "$@"
