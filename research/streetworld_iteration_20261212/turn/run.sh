#!/usr/bin/env bash
# Run inside the new turn workspace. The original wosac workspace is read-only.
set -euo pipefail
cd "$(dirname "$0")"
E=${E:-/root/autodl-tmp/_wsjob/streetworld_recam_20261212/eval}
py=${PYTHON:-/root/autodl-tmp/envs/dggt_data_cpu/bin/python}
W=$(realpath ../wosac)
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
export PYTHONPATH="$PWD:$W:$E/waymo_167:$E/tf213"
export NPY_DISABLE_CPU_FEATURES='AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX2,FMA3,AVX'
runner=(taskset -c "${CPUSET:-120-122}" nice -n 10 "$py" -Bu)
base=$(realpath -m "${1:-replication}")
[[ "$base" == "$PWD/"* ]]
mkdir -p "$base"
if [ "${2:-all}" != 'summarize' ]; then
  test ! -f "$base/sources.sha"
  sha256sum sample.py edges.py maneuver.py run.sh "$W/"{dynamics,idm,adaptive,forensics,score}.py "$W/sources.json" >"$base/sources.sha"
  "${runner[@]}" edges.py "$base/edges"
  for model in access inertia; do
    for seed in 17 113; do
      for scene in womd637 womdee5 local065; do
        folder="$base/s$seed/$scene/$model"
        opts=("$W/inputs/$scene.json" "$folder" --seed "$seed" --model "$model" --edges "$base/edges/$scene.edges.json")
        "${runner[@]}" sample.py "${opts[@]}"
        "${runner[@]}" sample.py "${opts[@]}" --resume
        (cd "$W" && "${runner[@]}" score.py "$scene" "$folder") 2>&1 | tee "$folder/scoring.log"
      done
    done
  done
fi
sha256sum --check --strict "$base/sources.sha"
if [ -f assess.py ]; then
  "${runner[@]}" assess.py "$base"
fi
