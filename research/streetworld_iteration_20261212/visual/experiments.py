"""Cross the image source, the detector history and the visual odometry guard.
Re-run the unmodified analysis jobs in their own output directories after completion.
"""
from rollout import *
from guardian import QueueDriver
from bridge_flow import Bridge
from capture import capture
import rollout
CASES=['raw','track','track_guard','native_track_guard','track_guard_brake','track_guard_off','track_guard_open']
def run(w,cam,dest,gpu,with_capture):
    info={}
    if with_capture:
        for c in ['recam','brake','yield']:
            info['capture_'+c]=capture(w,cam,c)
        write(dest/'captures.json',info)
    for case in CASES:
        rollout.Track=Bridge
        rollout.Driver=QueueDriver if 'guard' in case else Driver
        info[case]=loop(w,cam,dest,case,gpu)
        p=dest/f'cases/{case}.json'
        d=read(p)
        d['code'].update({n:sha(ROOT/n) for n in ['bridge_flow.py','guardian.py','experiments.py']})
        if 'guard' in case:d['policy_sha']=sha(ROOT/'guardian.py')
        write(p,d)
    return info
def entry():
    mode,name=sys.argv[1:]
    if mode=='gpu':guarded(lambda w,cam:run(w,cam,cam.dest,True,True),name)
    elif mode=='online':guarded(lambda w,cam:run(w,cam,cam.dest,True,False),name)
    else:
        assert mode=='cpu'
        bind_fast();w=World();cam=Fast()
        torch.set_num_threads(1);dest=ROOT/name;dest.mkdir(exist_ok=False)
        write(dest/'receipt.json',run(w,cam,dest,False,False))
if __name__=='__main__':entry()
