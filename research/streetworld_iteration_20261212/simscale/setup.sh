#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BASE=../../closed_loop_hugsim_20261203/ltf_env/bin/python
SHA=07c3305c5cd4c4d517ce913749bb6f713b81e9b1
if [ ! -d upstream ]; then
    git -c http.version=HTTP/1.1 clone --filter=blob:none --no-checkout https://github.com/OpenDriveLab/SimScale.git upstream
    git -C upstream sparse-checkout init --cone
    git -C upstream sparse-checkout set navsim docs download
    git -C upstream checkout "$SHA"
fi
test "$(git -C upstream rev-parse HEAD)" = "$SHA"
test -z "$(git -C upstream status --porcelain)"
if [ ! -d deps ]; then
    PIP_CONFIG_FILE=/dev/null "$BASE" -mpip install -i https://pypi.tuna.tsinghua.edu.cn/simple --target deps --no-deps \
        pyogrio==0.10.0 pytest==8.3.5 iniconfig==2.1.0 rasterio==1.3.11 snuggs==1.4.7 affine==3.0.1 \
        retry==0.9.2 py==1.11.0 pyarrow==17.0.0 Rtree==1.3.0 SQLAlchemy==1.4.54 greenlet==3.2.5
fi
if [ ! -d add ]; then
    PIP_CONFIG_FILE=/dev/null "$BASE" -mpip install -i https://pypi.tuna.tsinghua.edu.cn/simple --target add aioboto3==13.4.0
fi
bash cpu.sh -c 'from navsim.planning.script.run_pdm_score import pdm_score; from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor; print("SimScale imports passed")'
