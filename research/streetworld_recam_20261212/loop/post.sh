#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
r="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/../official:$PWD/../official/repo"
py=../official/venv/bin/python
"$py" diagnosis.py "$r"
"$py" ../official/score_cases.py --cases "$r/cases" --output "../official/loop_metrics_${r}.json"
(cd .. && unset PYTHONPATH && python3 -Bu eval/run_metrics.py "loop/$r" --expected recam native brake yield oracle blind) >"$r/metrics.log" 2>&1 &
metrics=$!
"$py" labels.py "$r"
"$py" publish_media.py "$r"
wait "$metrics"
tail -6 "$r/metrics.log"
