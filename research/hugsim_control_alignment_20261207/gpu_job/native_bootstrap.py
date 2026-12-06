"""Execute pristine closed_loop.py with passive diagnostics and isolated path setup."""
import os
from pathlib import Path
import random
import runpy
import sys

ROOT=Path(__file__).resolve().parent
REPO=ROOT/'vendor/HUGSIM'
sys.path[:0]=[str(REPO),str(REPO/'sim'),str(ROOT)]
os.chdir(REPO)
import numpy as np
import torch

seed=int(os.environ.get('HUGSIM_NATIVE_SEED','0'));random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
if os.environ.get('HUGSIM_NATIVE_MEMORY_CAP_MIB'):
    cap=int(os.environ['HUGSIM_NATIVE_MEMORY_CAP_MIB']);assert 4096<=cap<=16384
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
for name,value in [('float',float),('int',int),('bool',bool),('complex',complex),('object',object)]:
    if name not in np.__dict__:setattr(np,name,value)

import hugsim_env
if os.environ.get('HUGSIM_CONTROL_VARIANT')=='tangent_heading':
    from control_diagnostic import install as install_control_diagnostic
    install_control_diagnostic()
if os.environ.get('HUGSIM_UPSTREAM_RENDERER')=='s1':
    from upstream_proxy import install as install_upstream
    install_upstream()
from runtime_controller import install as install_aligned_controller
install_aligned_controller()
from native_trace import install,verify_restoration
install()
runpy.run_path(str(REPO/'closed_loop.py'),run_name='__main__')
verify_restoration()
