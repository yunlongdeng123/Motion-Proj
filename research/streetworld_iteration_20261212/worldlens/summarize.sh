#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while test -e /proc/337937; do sleep 3; done
bash cpu.sh - <<'PY'
import json
s=json.load(open('run1/status.json'))
assert s['n']==1008 and s['completed']=='mix'
PY
echo "Finished 1008" "$(date -Ins)"
methods=(actual s1 recam guard mix)
bash cpu.sh analysis.py run1 "${methods[@]}"
bash cpu.sh crosscheck.py run1
cp -np run1/{evaluation,status,smoke_ok}.json .
bash cpu.sh arena.py run1 "${methods[@]}"
echo "Recheck done" "$(date -Ins)"
