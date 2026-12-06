#!/bin/bash
set -e
export CUDA_VISIBLE_DEVICES="$1"
exec /root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/mmlab_env/bin/python -Bu /root/autodl-tmp/_wsjob/hugsim_control_alignment_20261207/gpu_job/native_client_entry.py projects/configs/stage2_e2e/base_e2e.py /root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/weights/uniad_base_e2e_inference.pt --launcher none --eval bbox --tmpdir tmp --output "$2"
