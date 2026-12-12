#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
# Compile on the experiment host. No binary, checkpoint or GPU files are stored in this directory in Git.
grep -qw avx512f /proc/cpuinfo
bash ../cpuanchor/build.sh
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -fPIC -shared splat.cpp observation.cpp -o libsplat.so
