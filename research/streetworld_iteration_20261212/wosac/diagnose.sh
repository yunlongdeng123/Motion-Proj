#!/usr/bin/env bash
# After run.sh [base] all. Optional flags require the corresponding cases to exist.
set -euo pipefail
cd "$(dirname "$0")"
base=${1:-reproduction}
shift || true
E=${E:-/root/autodl-tmp/_wsjob/streetworld_recam_20261212/eval}
py=${PYTHON:-/root/autodl-tmp/envs/dggt_data_cpu/bin/python}
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1
export PYTHONPATH="$E/waymo_167:$E/tf213"
runner=(taskset -c "${CPUSET:-24-27}" nice -n 12 "$py" -B -u)
NPY_DISABLE_CPU_FEATURES='AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX2,FMA3,AVX' \
    "${runner[@]}" intervention.py "$base"
"${runner[@]}" forensics.py "$base" local065 womd637 womdee5
if [[ ! -s "$base/recheck.json" ]]; then
    "${runner[@]}" recheck.py "$base/recheck.json" "$base/s17/womd637/adaptive"
fi
for flag in "$@"; do
    if [[ "$flag" == --visual ]]; then
        "${runner[@]}" forensics.py "$base" local065 --vision
    fi
done
"${runner[@]}" compact.py "$base" "$@"
