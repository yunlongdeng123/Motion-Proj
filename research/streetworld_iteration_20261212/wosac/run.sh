#!/usr/bin/env bash
# Usage: bash run.sh [output_dir] [prepare|development|external|all|replicate]
set -euo pipefail
cd "$(dirname "$0")"
E=${E:-/root/autodl-tmp/_wsjob/streetworld_recam_20261212/eval}
py=${PYTHON:-/root/autodl-tmp/envs/dggt_data_cpu/bin/python}
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1
export PYTHONPATH="$E/waymo_167:$E/tf213"
# Prevent allocation-dependent last-bit differences across independent sampler restarts.
export NPY_DISABLE_CPU_FEATURES='AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX2,FMA3,AVX'
base=${1:-reproduction}
phase=${2:-all}
mkdir -p "$base"
runner=(taskset -c "${CPUSET:-24-27}" nice -n 12 "$py" -B -u)
case "$phase" in
  all|prepare) "${runner[@]}" prepare.py ;;
  development|external|replicate) test -s sources.json ;;
  *) exit 2 ;;
esac
run_case() {
  local seed="$1" scene="$2" model="$3" folder
  folder="$base/s$seed/$scene/$model"
  mkdir -p "$folder"
  if [[ -s "$folder/score.json" ]]; then
    echo "existing score $folder"
    return
  fi
  for mode in sample resume; do
    if [[ ! -s "$folder/$mode.json" ]]; then
      extra=()
      if [[ "$mode" == resume ]]; then extra=(--resume); fi
      "${runner[@]}" simulate.py "inputs/$scene.json" "$folder" --model "$model" --seed "$seed" "${extra[@]}"
    fi
  done
  "${runner[@]}" score.py "$scene" "$folder" 2>&1 | tee "$folder/score.$(date +%s).log"
}
if [[ "$phase" == development || "$phase" == all ]]; then
  for m in kinematic idm adaptive; do run_case 17 local065 "$m"; done
fi
if [[ "$phase" != prepare ]]; then
  "${runner[@]}" freeze.py "$base"
fi
if [[ "$phase" == external || "$phase" == all ]]; then
  for scene in womd637 womdee5; do
    for m in kinematic idm adaptive; do run_case 17 "$scene" "$m"; done
  done
fi
if [[ "$phase" == replicate ]]; then
  for scene in local065 womd637 womdee5; do
    for m in kinematic idm adaptive; do run_case 113 "$scene" "$m"; done
  done
fi
