#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp
export TMPDIR="$PWD/tmp"
taskset -c 8,9 g++ -O3 -fno-math-errno -std=c++17 -ffp-contract=off -fPIC -shared -o tmp/receiver.so receiver.cpp
mv tmp/receiver.so receiver.so
