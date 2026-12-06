"""After the public native baseline, run scene-065 through the same native engine."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent
PYTHON=str(ROOT/'env/bin/python')


def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)


def run(command,name):
    with (ROOT/name).open('a') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        assert result.returncode==0,name
    return json.loads((ROOT/'latest_native_episode.json').read_text())


def main():
    write(ROOT/'bridge_state.json',dict(status='RUNNING',phase='WAIT_PUBLIC_NATIVE_BASELINE',pid=os.getpid()))
    while True:
        state=json.loads((ROOT/'queue/state.json').read_text())
        if state['status']=='ENGINEERING_FAILED':raise RuntimeError('Public native baseline requires repair')
        if state['status']=='GPU_NATIVE_COMPLETE':break
        time.sleep(10)
    write(ROOT/'bridge_state.json',dict(status='RUNNING',phase='SCENE065_NATIVE_WIRING',pid=os.getpid()))
    wiring=[]
    wiring.append(run([PYTHON,'-Bu',str(ROOT/'run_native_episode.py'),'--scene065','native','--step-cap','8','--tag','bridge_wiring_hugsim'],'queue/bridge_wiring.log'))
    # Shared host memory gate avoids loading two 30GiB S1 runtimes together.
    from run_native_episode import resources
    while resources()[1]<40*(1<<30):time.sleep(10)
    with (ROOT/'s1_service.log').open('a') as log:
        service=subprocess.Popen([str(ROOT.parent/'hugsim_alignment_20261206/env/bin/python'),'-Bu',str(ROOT/'s1_bridge_service.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
    write(ROOT/'s1_service_launch.json',dict(pid=service.pid,script=str(ROOT/'s1_bridge_service.py')))
    start=time.time()
    while not (ROOT/'s1_service_ready.json').exists():
        assert service.poll() is None,'S1 render service failed'
        assert time.time()-start<600,'S1 render service initialization timeout'
        time.sleep(5)
    wiring.append(run([PYTHON,'-Bu',str(ROOT/'run_native_episode.py'),'--scene065','native','--renderer','s1','--step-cap','8','--tag','bridge_wiring_s1'],'queue/bridge_wiring.log'))
    write(ROOT/'bridge_wiring_pass.json',dict(status='PASSED',episodes=wiring,native_simulation_rules_unchanged=True))
    formal=[]
    for variant in ['native','delete_a9']:
        for renderer in ['hugsim','s1']:
            write(ROOT/'bridge_state.json',dict(status='RUNNING',phase='SCENE065_NATIVE_FORMAL',variant=variant,renderer=renderer,pid=os.getpid(),completed=len(formal)))
            row=run([PYTHON,'-Bu',str(ROOT/'run_native_episode.py'),'--scene065',variant,'--renderer',renderer,'--tag','bridge_formal_'+renderer+'_'+variant],'queue/bridge_formal.log')
            formal.append(row);write(ROOT/'bridge_formal_summary.json',dict(episodes=formal,episode_count=len(formal),new_training_updates=0,fixed_physics=True))
    from multiprocessing.connection import Client
    connection=Client(str(ROOT/'s1_bridge.sock'),family='AF_UNIX',authkey=b'local-s1-native-renderer');connection.send('shutdown');assert connection.recv()['status']=='STOPPED';connection.close();service.wait(timeout=60)
    write(ROOT/'bridge_state.json',dict(status='GPU_COMPLETE',phase='CPU_ANALYSIS_AND_DELIVERY',pid=os.getpid(),formal_episodes=len(formal)))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write(ROOT/'bridge_state.json',dict(status='ENGINEERING_FAILED',phase='SCENE065_BRIDGE',pid=os.getpid(),error=repr(error)));raise
