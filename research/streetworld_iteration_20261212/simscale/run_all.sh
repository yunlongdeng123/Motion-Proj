#!/bin/bash
# Start in a separate experiment directory with just the *.py and *.sh files.
set -eu
cd "$(dirname "$0")"
if [ -e preregistered.json ] || [ -e formal ] || [ -e prepared ]; then
    echo 'Already initialized. Use bash cpu.sh driver.py to resume an existing scoring queue.' >&2
    exit 2
fi
bash setup.sh
bash fetch.sh
bash cpu.sh prepare.py index mini recovery pdm
bash cpu.sh learn.py engineering --seeds 1009 --arms real,both --check
bash cpu.sh native.py smoke engineering smoke
bash cpu.sh parity.py
bash cpu.sh learn.py dev_v1 --seeds 1061,1069,1087 --check
bash cpu.sh variant.py dev_v2 --seeds 1061,1069,1087 --check
bash cpu.sh filter_fit.py dev_v3 --seeds 1061,1069,1087 --check
bash cpu.sh driver.py --freeze
bash cpu.sh driver.py
bash cpu.sh environment.py
bash cpu.sh summarize.py training
bash cpu.sh summarize.py screen
bash cpu.sh summarize.py full
bash cpu.sh adapt.py
bash cpu.sh error_analysis.py
python3 -B report.py --write
