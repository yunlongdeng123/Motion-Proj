#!/usr/bin/env bash
# bash vision_bundle.sh cases_live live_rgb17 live_rgb_guard17 live_native17
set -euo pipefail
cd "$(dirname "$0")"
if (( $# < 2 )); then
  echo "Usage: bash vision_bundle.sh OUTPUT_DIR COMPLETED_ARM [COMPLETED_ARM ...]" >&2
  exit 2
fi
dst=$1
shift
E=${E:-/root/autodl-tmp/_wsjob/streetworld_recam_20261212/eval}
py=${PYTHON:-/root/autodl-tmp/envs/dggt_data_cpu/bin/python}
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1
export PYTHONPATH="$E/waymo_167:$E/tf213"
runner=(taskset -c "${CPUSET:-24-27}" nice -n 12 "$py" -B -u)
for arm in "$@"; do
  [[ "$arm" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
  for name in sample.npz sample.json events.json; do
    if [[ ! -s "../visual/$arm/$name" ]]; then echo "Incomplete $arm/$name" >&2; exit 3; fi
  done
  if [[ "$arm" == *guard* && ! -s "../visual/$arm/done.json" ]]; then
    echo "Incomplete $arm/done.json" >&2; exit 3
  fi
done
bash vision.sh "$dst" "$@"
"${runner[@]}" forensics.py "$dst" local065 --vision
"${runner[@]}" vision_compact.py "$dst" "$@"
