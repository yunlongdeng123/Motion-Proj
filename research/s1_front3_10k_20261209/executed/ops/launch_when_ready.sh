#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
runner=/root/autodl-tmp/envs/drivingeditor/bin/python
boot="$(cat /proc/sys/kernel/random/boot_id)"
gpu="$(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
while :; do
    limit="$(cat /sys/fs/cgroup/memory.max)"
    anonymous="$(awk '$1=="anon" {print $2}' /sys/fs/cgroup/memory.stat)"
    gpu_free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | xargs)"
    if (( limit - anonymous >= 24 * 1024**3 && gpu_free >= 20480 )); then
        break
    fi
    printf '{"status":"waiting_for_memory","stages":{},"launcher_pid":%s,"boot_id":"%s","gpu":"%s","memory_limit_bytes":%s,"anonymous_bytes":%s,"gpu_free_mib":%s}\n' \
        "$$" "$boot" "$gpu" "$limit" "$anonymous" "$gpu_free" > state.launch.tmp
    mv -f -- state.launch.tmp state.json
    sleep 12
done
exec "$runner" -u ops/run_front3.py "$@"
