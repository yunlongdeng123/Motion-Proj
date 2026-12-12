#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
J=/root/autodl-tmp/_wsjob
exec 9<>"$J/S1_front3_recam199_20261211/queue/gpu.lock"
if ! flock -n 9; then echo BUSY_LOCK; exit 96; fi
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == "${EXPECTED_GPU_UUID:?}" ]] || { echo "device changed $uuid"; exit 98; }
processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z "$processes" ]] || { echo BUSY_GPU "$processes"; exit 97; }
echo "$uuid $(cat /proc/sys/kernel/random/boot_id) $(date -Ins) $$"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache" CUDA_CACHE_PATH="$PWD/.cuda"
mkdir -p tmp
if [ ! -e projects ];then ln -s $J/closed_loop_hugsim_20261203/runtime_sources/UniAD_SIM/projects projects;fi
exec taskset -c 8,9,10 $J/closed_loop_hugsim_20261203/mmlab_env/bin/python -Bu "$@"
