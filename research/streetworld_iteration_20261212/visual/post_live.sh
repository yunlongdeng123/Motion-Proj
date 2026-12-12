#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/autodl-tmp/_wsjob/streetworld_recam_20261212
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$base/loop:$base/official:$base/official/repo"
py=$base/official/venv/bin/python
wait_for(){
    for i in $(seq 1 200); do
        if [[ -s "$1" ]]; then return; fi
        sleep 4
    done
    exit 1
}
wait_for "$1/receipt.json"
nice -n 9 "$py" -Bu media.py "$1"
nice -n 9 "$py" -Bu support.py "$1"
wait_for "$base/eval/vis_$1/eligibility.json"
nice -n 9 "$py" -Bu audit.py "$1"
echo COMPLETE
