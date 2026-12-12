#!/usr/bin/env bash
# Input format matches the sibling three-camera simulator. Each directory must be complete.
set -euo pipefail
cd "$(dirname "$0")"
E=${E:-/root/autodl-tmp/_wsjob/streetworld_recam_20261212/eval}
py=${PYTHON:-/root/autodl-tmp/envs/dggt_data_cpu/bin/python}
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1
export PYTHONPATH="$E/waymo_167:$E/tf213"
dst=${1:-reproduction}
shift || true
if (( $# == 0 )); then set -- rgb17 native17 rgb_guard17 native_guard17; fi
for branch in "$@"; do
  src="../visual/$branch"
  folder="$dst/vision/$branch"
  mkdir -p "$folder"
  if [[ -s "$folder/score.json" ]]; then echo "existing score $folder"; continue; fi
  taskset -c "${CPUSET:-24-27}" nice -n 12 "$py" -B -u score_visual.py "$src" "$folder" 2>&1 | tee "$folder/score.$(date +%s).log"
done
