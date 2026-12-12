#!/bin/bash
set -eu
cd "$(dirname "$0")"
# Metadata only. The same fixed upstream checksums apply to either endpoint.
bash cpu.sh acquire.py --download --modelscope maps mini scenes test recovery pdm
