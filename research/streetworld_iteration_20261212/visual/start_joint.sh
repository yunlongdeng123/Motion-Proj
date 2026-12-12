#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/autodl-tmp/_wsjob/streetworld_recam_20261212
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$base/loop:$base/official:$base/official/repo"
py=$base/official/venv/bin/python
if [[ $# == 0 ]]; then
  set -- eng_rgb113 live_rgb17 live_rgb_guard17 live_native17 live_native_guard17
fi
"$py" -Bu "$PWD/live_joint.py" "$@"
formal=()
for name in "$@"; do if [[ $name == live_* ]]; then formal+=("$name"); fi; done
if (( ${#formal[@]} > 0 )); then
   cd ../wosac
   bash vision_bundle.sh cases_live "${formal[@]}"
fi
