"""Native engineering smoke then unchanged official benchmark presets, with receipts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
PYTHON=str(ROOT/'env/bin/python')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def run(command,log):
    with (ROOT/log).open('a') as f:
        child=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
        while child.poll() is None:
            time.sleep(5)
        if child.returncode:raise RuntimeError('Child failed: '+log)


def main():
    started=time.time();write(ROOT/'queue/state.json',dict(status='RUNNING',phase='GPU_NATIVE_SMOKE',pid=os.getpid(),created_unix=started))
    try:
        rows=[]
        wiring=sorted((ROOT/'experiments').glob('wiring_easy_*/complete.json'))
        assert wiring
        first=json.loads(wiring[-1].read_text());source=first['path']
        for off in [False,True]:
            cmd=[PYTHON,'-Bu',str(ROOT/'replay_native_client.py'),source]
            if off:cmd.append('--disable-tap')
            run(cmd,'queue/replay.log')
        replay_receipts=[json.loads(p.read_text()) for p in (ROOT/'replays').rglob('complete.json')]
        assert len(replay_receipts)>=2
        elapsed=sum(r['elapsed_wall_s'] for r in replay_receipts)
        index=0
        while elapsed<600:
            # A capped episode is engineering only; the formal preset has no cap.
            level='medium' if (ROOT/'assets/3DRealCar/2024_07_05_15_57_10/wlh.json').exists() and index%2 else 'easy'
            before=set((ROOT/'experiments').glob('*/complete.json'))
            run([PYTHON,'-Bu',str(ROOT/'run_native_episode.py'),'--level',level,'--step-cap','32','--tag','smoke','--timeout','1200'],'queue/smoke.log')
            created=set((ROOT/'experiments').glob('*/complete.json'))-before;assert len(created)==1
            row=json.loads(created.pop().read_text());rows.append(row);elapsed+=row['elapsed_wall_s'];index+=1
            write(ROOT/'queue/state.json',dict(status='RUNNING',phase='GPU_NATIVE_SMOKE',pid=os.getpid(),active_test_wall_s=elapsed,episodes=len(rows),policy_forwards=sum(r['policy_forwards'] for r in rows)+sum(r['forwards'] for r in replay_receipts)))
        receipt=dict(status='PASSED',minimum_required_s=600,active_test_wall_s=elapsed,episodes=rows,replays=replay_receipts,
                     simulator_resume='all native episodes verify saved mutable state and next real RGB',reconstruction_updates=0)
        write(ROOT/'queue/native_smoke_pass.json',receipt)
        formal=[]
        for level in ['easy','medium','hard','extreme']:
            required={'easy':[],'medium':['2024_07_05_15_57_10'],'hard':['2024_07_05_10_58_02','2024_07_05_16_10_02'],'extreme':['2024_07_02_14_20_29','2024_07_05_11_02_48']}[level]
            while not all((ROOT/'assets/3DRealCar'/asset/'gs.pth').exists() and (ROOT/'assets/3DRealCar'/asset/'wlh.json').exists() for asset in required):
                write(ROOT/'queue/state.json',dict(status='RUNNING',phase='WAIT_NATIVE_ASSET',level=level,pid=os.getpid()))
                time.sleep(10)
            write(ROOT/'queue/state.json',dict(status='RUNNING',phase='GPU_NATIVE_FORMAL',level=level,pid=os.getpid(),completed=len(formal)))
            before=set((ROOT/'experiments').glob('*/complete.json'))
            run([PYTHON,'-Bu',str(ROOT/'run_native_episode.py'),'--level',level,'--tag','formal','--timeout','2400'],'queue/formal.log')
            created=set((ROOT/'experiments').glob('*/complete.json'))-before;assert len(created)==1
            formal.append(json.loads(created.pop().read_text()))
            write(ROOT/'queue/formal_summary.json',dict(episodes=formal,episode_count=len(formal),native_rules=True))
        write(ROOT/'queue/state.json',dict(status='GPU_NATIVE_COMPLETE',phase='CPU_DELIVERY_AND_UPSTREAM_BRIDGE',pid=os.getpid(),formal_episodes=len(formal),power_actions=0))
    except BaseException as error:
        write(ROOT/'queue/state.json',dict(status='ENGINEERING_FAILED',phase='NATIVE_QUEUE',error=repr(error),pid=os.getpid()))
        raise


if __name__=='__main__':main()
