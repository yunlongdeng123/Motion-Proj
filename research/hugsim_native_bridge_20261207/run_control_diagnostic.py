"""Keep official results frozen; run separately labelled heading-consistency diagnostics."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent;PYTHON=str(ROOT/'env/bin/python')


def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')


def run(args):
    with (ROOT/'queue/control_diagnostic.log').open('a') as log:
        p=subprocess.run([PYTHON,'-Bu',str(ROOT/'run_native_episode.py'),'--control','tangent_heading']+args,stdout=log,stderr=subprocess.STDOUT)
    assert p.returncode==0
    return json.loads((ROOT/'latest_native_episode.json').read_text())


def main():
    write(ROOT/'control_diagnostic_state.json',dict(status='RUNNING',phase='CONTROL_COORDINATE_GPU_SMOKE',pid=os.getpid()))
    smoke=run(['--step-cap','8','--tag','control_wiring'])
    public=run(['--tag','control_diagnostic_public'])
    from run_native_episode import resources
    while resources()[1]<40*(1<<30):time.sleep(10)
    with (ROOT/'s1_service_control_diagnostic.log').open('w') as log:
        service=subprocess.Popen([str(ROOT.parent/'hugsim_alignment_20261206/env/bin/python'),'-Bu',str(ROOT/'s1_bridge_service.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
    start=time.time()
    while True:
        assert service.poll() is None
        if (ROOT/'s1_service_ready.json').exists() and json.loads((ROOT/'s1_service_ready.json').read_text())['pid']==service.pid:break
        assert time.time()-start<600
        time.sleep(5)
    episodes=[]
    for variant in ['native','delete_a9']:
        for renderer in ['hugsim','s1']:
            write(ROOT/'control_diagnostic_state.json',dict(status='RUNNING',phase='CONTROL_COORDINATE_PAIRED_DIAGNOSTIC',variant=variant,renderer=renderer,pid=os.getpid()))
            episodes.append(run(['--scene065',variant,'--renderer',renderer,'--tag','control_diagnostic_'+renderer+'_'+variant]))
            write(ROOT/'control_diagnostic_summary.json',dict(smoke=smoke,public_scene=public,episodes=episodes,diagnostic_only=True,original_native_outputs_preserved=True))
    from multiprocessing.connection import Client
    c=Client(str(ROOT/'s1_bridge.sock'),family='AF_UNIX',authkey=b'local-s1-native-renderer');c.send('shutdown');assert c.recv()['status']=='STOPPED';c.close();service.wait(timeout=60)
    write(ROOT/'control_diagnostic_state.json',dict(status='GPU_COMPLETE',phase='CPU_ANALYSIS_AND_DELIVERY',pid=os.getpid()))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write(ROOT/'control_diagnostic_state.json',dict(status='ENGINEERING_FAILED',error=repr(error),pid=os.getpid()));raise
