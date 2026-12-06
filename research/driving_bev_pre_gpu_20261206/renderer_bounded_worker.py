"""Run the frozen renderer with an optional process allocation ceiling."""
import os
import sys
from driving_lab.common import VENDOR

sys.path.insert(0,str(VENDOR))
if os.environ.get('DRIVING_RENDERER_CAP_MIB'):
    import torch
    cap=int(os.environ['DRIVING_RENDERER_CAP_MIB']);assert 4096<=cap<=12288
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
path=VENDOR/'renderer_worker.py'
exec(compile(path.read_text(encoding='utf-8'),str(path)+'[optional-memory-cap]','exec'),
     dict(__name__='__main__',__file__=str(path)))
