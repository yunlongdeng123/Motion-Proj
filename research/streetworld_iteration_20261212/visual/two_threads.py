"""Sensitivity run in the same 2-thread CPU configuration as the live GPU pipeline."""
from experiments import *
def entry2(name):
    bind_fast();w=World();cam=Fast()
    assert torch.get_num_threads()==2
    dest=ROOT/name;dest.mkdir(exist_ok=False)
    write(dest/'receipt.json',run(w,cam,dest,False,False))
    write(dest/'threads.json',dict(torch_threads=torch.get_num_threads(),driver=sha(ROOT/'two_threads.py')))
if __name__=='__main__':entry2(sys.argv[1])
