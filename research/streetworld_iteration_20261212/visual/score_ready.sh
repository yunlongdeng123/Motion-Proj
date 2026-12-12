#!/bin/bash
# Optional overlap of validation and rendering. The final bundle rechecks all expected signatures.
set -eu
cd "$(dirname "$0")"
main_pid="${1:?renderer pid required}"
for arm in live_rgb17; do
    until [[ -s "$arm/done.json" ]]; do
        [[ -r /proc/$main_pid/cmdline ]] && grep -q 'cpu_live.py' "/proc/$main_pid/cmdline" || exit 3
        sleep 12
    done
    (cd ../wosac && CPUSET=84-86 bash vision.sh cases_live "$arm")
done
