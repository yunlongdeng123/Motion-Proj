#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/autodl-tmp/_wsjob/streetworld_recam_20261212
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=passive
export PYTHONPATH="$PWD:$base/loop:$base/official:$base/official/repo"
py=$base/official/venv/bin/python
if [[ $# == 0 ]]; then
  set -- eng_rgb113 live_rgb17 live_rgb_guard17 live_native17 live_native_guard17
fi
"$py" -Bu "$PWD/cpu_live.py" "$@"
if [[ -s live_rgb17/done.json && -s live_native17/done.json && -s live_rgb_guard17/done.json && -s live_native_guard17/done.json ]]; then
  (cd ../wosac && bash vision_bundle.sh cases_live live_rgb17 live_rgb_guard17 live_native17 live_native_guard17)
  "$py" -Bu "$PWD/joint_summary.py"
fi
