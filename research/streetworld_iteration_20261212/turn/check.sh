#!/usr/bin/env bash
# Complete a fresh run or check individual results without overwriting trial data.
set -euo pipefail
cd "$(dirname "$0")"
base=$(realpath -m "${1:-replication}")
[[ "$base" == "$PWD/"* ]]
phase=${2:-all}
E=${E:-/root/autodl-tmp/_wsjob/streetworld_recam_20261212/eval}
py=${PYTHON:-/root/autodl-tmp/envs/dggt_data_cpu/bin/python}
W=$(realpath ../wosac)
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
export PYTHONPATH="$PWD:$W:$E/waymo_167:$E/tf213"
export NPY_DISABLE_CPU_FEATURES='AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX2,FMA3,AVX'
runner=(taskset -c "${CPUSET:-120-122}" nice -n 10 "$py" -Bu)
case "$phase" in
  all) bash run.sh "$base";;
  preview) "${runner[@]}" assess.py "$base" --access;;
  checks) bash run.sh "$base" summarize;;
  *) exit 2;;
esac
"${runner[@]}" probes.py "$base"
"${runner[@]}" diagram.py "$base"
if [[ "$phase" == preview ]]; then
  "${runner[@]}" compact.py "$base" --access
else
  "${runner[@]}" compact.py "$base"
fi
sha256sum --check --strict "$base/sources.sha"
