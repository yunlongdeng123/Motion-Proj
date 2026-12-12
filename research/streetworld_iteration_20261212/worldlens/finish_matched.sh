#!/bin/bash
# CPU follow-up for the existing match1 inference. Never rerun the historical GPU handoff.
set -euo pipefail
cd "$(dirname "$0")"
for f in precision_audit.json matched_summary.json check_match1.json blank_check.json validation.json; do
  if test -e "$f"; then cp -p "$f" "$f.bak_$(date +%s%N)"; fi
done
bash cpu.sh precision_check.py
bash cpu.sh match_verify.py
bash cpu.sh - <<'PY'
from inputs import *
assert read('precision_audit.json')['fp32_equal']
assert read('status.json')['completed']=='mix' and read('status.json')['n']==1008
assert read('matched_summary.json')['n']==243 and read('blank_check.json')['n']==81
assert read('check_match1.json')['crosscheck_abs_max']<1e-10
assert read('check_run1.json')['crosscheck_abs_max']<1e-10
assert all(read('weights.json')[k]==[] for k in ('missing','nonfinite','unequal'))
for k,v in read('sat_check.json')['runs'].items():
    assert abs(v['nc']-read('arena_run1.json')['runs'][k]['scores']['nc'])<1e-12
for k,v in read('window_live01.json')['runs'].items():
    assert v['2s']['scores']==read('closed_live01.json')['runs'][k]['scores']
record=dict(status='PASS',uniad=1251,matching=243,training=0,threshold=1e-10,
    scope='numerical reproducibility and input checks only, no scientific acceptance threshold',
    recovery='Matched FP32 source fully reproduced; CPU FP64 recomputation for comparison with scalar references',
    producer={p.name:sha(p) for p in [W/'precision_check.py',W/'crosscheck.py',W/'match_verify.py',W/'finish_matched.sh']})
write(W/'validation.json',record);print(record)
PY
