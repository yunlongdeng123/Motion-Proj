"""One bounded real-render policy feedback wiring probe; the long smoke stays queued."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from driving_lab.common import STAGE,read,write


def resources():
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    memory=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
    stats=dict((line.split()[0],int(line.split()[1])) for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    memory+=stats.get('inactive_file',0)
    return free,memory


def main():
    p=argparse.ArgumentParser();p.add_argument('--child');a=p.parse_args()
    if a.child:
        from driving_lab.live import run_episode
        path,_=run_episode('uniad','v1','idm_v2','native',a.child,duration=2.)
        print(str(path),flush=True);return
    free,host=resources();assert free>=24000 and host>32*(1<<30),(free,host)
    run='bounded_wiring_'+str(time.time_ns());out=STAGE/'bounded_wiring'/run;out.mkdir(parents=True)
    output='extension/driving_bev_pre_gpu_20261206/'+run+'/0'
    env=dict(os.environ,DRIVING_POLICY_CAP_MIB='3072',DRIVING_RENDERER_CAP_MIB='6144',
        DRIVING_RAW='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    with (out/'worker.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'-Bu',str(STAGE/'run_bounded_probe.py'),'--child',output],env=env,cwd=STAGE,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
        write(out/'launch.json',dict(pid=child.pid,policy_cap_mib=3072,renderer_cap_mib=6144,initial_free_gpu_mib=free,
             initial_available_host_bytes=host,mode='real_render_policy_feedback_wiring_only',long_smoke_replaced=False))
        started=time.time()
        try:
            while child.poll() is None:
                free,host=resources()
                if free<8192 or host<10*(1<<30) or time.time()-started>600:
                    raise RuntimeError('Own bounded probe resource/time guard requested exit: free_gpu_mib='+str(free)+',available_host_bytes='+str(host))
                time.sleep(1)
            if child.returncode:raise RuntimeError('Wiring child failed; retain worker.log')
            episode=Path('/root/autodl-tmp/_wsjob/hugsim_alignment_20261206')/output/'episode.json'
            data=read(episode);assert all(r['policy']['perception']['available'] for r in data['rows'])
            receipt=dict(status='PASSED',episode=str(episode),duration_s=data['duration_s'],policy_forwards=data['policy_forwards'],
                wall_s=time.time()-started,mode='real_render_policy_feedback_wiring_only',long_smoke_replaced=False,
                reconstruction_changes=0,perception_frames=len(data['rows']))
            write(out/'complete.json',receipt);write(STAGE/'bounded_wiring/latest.json',receipt);print(json.dumps(receipt),flush=True)
        except Exception as error:
            if child.poll() is None:
                assert str(STAGE/'run_bounded_probe.py').encode() in Path('/proc',str(child.pid),'cmdline').read_bytes()
                os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=20)
            write(out/'failure.json',dict(error=repr(error),wall_s=time.time()-started));raise


if __name__=='__main__':main()
