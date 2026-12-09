"""Bound allocator use during the shared-device engineering smoke only."""
import os
import runpy
from pathlib import Path
import sys

import torch

target=Path(sys.argv[1]).resolve(strict=True)
sys.argv=sys.argv[1:]
sys.path.insert(0,str(target.parent))
limit=int(os.environ.get('S1_SHARED_CUDA_LIMIT_MIB','11264'))*(1<<20)
total=torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(limit/total,0)
runpy.run_path(str(target),run_name='__main__')
