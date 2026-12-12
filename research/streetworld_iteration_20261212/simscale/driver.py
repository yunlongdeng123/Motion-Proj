"""Pre-register evaluation, then run only after the CPU smoke and parity checks."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor,as_completed

from native import INDEX,work
from prepare import emit,read,sha,DEST
from learn import ARMS,SEEDS,STEPS,BS
BASE=Path('formal')
CHECK=Path('smoke/completed.json')
OUT=Path('scores')
REG=Path('preregistered.json')
CODE=['prepare.py','learn.py','native.py','driver.py','parity.py','cpu.sh']
UTC8=dt.timezone(dt.timedelta(hours=8))
clock=lambda:dt.datetime.now(UTC8).isoformat(timespec='seconds')

def freeze():
    screens=INDEX['screen']
    left=[i for i in range(len(INDEX['groups'])) if i not in screens]
    # Longest groups first within each phase. No evaluation outcomes enter this order.
    order=lambda ids:sorted(ids,key=lambda i:-len(INDEX['groups'][i]['second']))
    reg=dict(model='learn.Planner',architecture='28-64-64-16, SiLU, integrated acceleration and yaw rate',
             arms={k:ARMS[k] for k in ('real','both')},seeds=SEEDS,steps=STEPS,batch_size=BS,
             decision='Fixed original architecture, unfiltered balanced sim-real mix, no test selection.',
             objective='Paired complete NAVSIM v2 combined EPDMS, equal mapping means then seed means.',
             secondary='Real and simulated trajectory errors on the independent audit recordings.',
             start=order(screens),remainder=order(left),
             screen_definition='One SHA-256-selected mapping per recording, unselected remainder fully retained.',
             development={k:sha(k+'/development.json') for k in ['dev_v1','dev_v2','dev_v3']},
             code={k:sha(k) for k in CODE},scene_index=sha(DEST/'navhard.json'),
             split=sha(DEST/'split.json'),upstream='07c3305c5cd4c4d517ce913749bb6f713b81e9b1',
             source={k:sha('data/'+k+'.json') for k in ('maps','mini','test','scenes','pdm','recovery')})
    assert len(set(reg['start']+reg['remainder']))==len(INDEX['groups'])==225
    if REG.exists():reg['frozen_at']=read(REG)['frozen_at']
    else:reg['frozen_at']=clock()
    emit(REG,reg)
    print('LOCKED',sha(REG),reg['frozen_at'],flush=True)
    return reg

def limits(maximum):
    # Keep up to 16 GiB headroom for other tasks. GPU is never used.
    cg=Path('/sys/fs/cgroup')
    mem={k:int(v) for k,v in (s.split() for s in (cg/'memory.stat').read_text().splitlines())}
    n=int((cg/'memory.max').read_text())
    disk=shutil.disk_usage('.').free
    safe=max(1,int(((n-mem['anon'])/2**30-16)//2))
    print('RESOURCE',clock(),'anon_GiB',round(mem['anon']/2**30,1),'disk_free_GiB',round(disk/2**30,1),
          'slots',min(safe,maximum),flush=True)
    assert disk>3*2**30
    return min(safe,maximum)

def run(args):
    reg=freeze()
    if args.freeze:return
    while args.wait and not CHECK.exists():
        if not Path('/proc/'+str(args.wait)).exists():
            raise RuntimeError('Smoke ended without a receipt')
        time.sleep(10)
    gate=read(CHECK)
    assert gate['active_seconds']>=600 and gate['status']=='PASS'
    assert gate['native_sha']==sha('native.py') and gate['learning_sha']==sha('learn.py')
    assert read('parity/receipt.json')['status']=='PASS'
    assert subprocess.check_output(['git','-C','upstream','rev-parse','HEAD'],text=True).strip()==reg['upstream']
    assert not subprocess.check_output(['git','-C','upstream','status','--porcelain'])
    if not BASE.exists():
        print('TRAINING',clock(),flush=True)
        subprocess.run([sys.executable,'-Bu','learn.py',str(BASE),'--arms','real,both'],check=True)
    choice=read(BASE/'selection.json')
    assert choice['seeds']==list(SEEDS) and choice['arms']==['real','both']
    assert read(BASE/'protocol.json')['training_script']==sha('learn.py')
    for report in read(BASE/'development.json'):
        key=report['arm']+'_'+str(report['seed'])
        assert report['checkpoint_sha']==sha(BASE/key/'end.pt')
        assert report['unique_anchor_ids']==1920 and report['steps']==STEPS and report['finite']
    contract=dict(preregistered_sha=sha(REG),gate_sha=sha(CHECK),choice_sha=sha(BASE/'selection.json'),
                  parity_sha=sha('parity/receipt.json'),training_sha=sha(BASE/'development.json'),
                  audit_sha=sha(BASE/'audit.json'))
    OUT.mkdir(exist_ok=True)
    emit(OUT/'contract.json',contract)
    digest=sha(OUT/'contract.json')
    n=0; tokens=0; active=0.
    for phase,maximum in [('start',6),('remainder',8)]:
        receipt=OUT/(phase+'.json')
        ids=reg[phase]
        pending=[]
        for i in ids:
            path=OUT/f'{i:03d}.json'
            if path.exists():
                r=read(path)
                assert r['contract']==digest and r['group']==i
                n+=1; tokens+=r['tokens']; active+=r['seconds']
            else:pending.append(i)
        if not pending and receipt.exists():continue
        if phase=='remainder':
            if clock() < '2026-12-12T14:26:00+08:00':maximum=6
            os.sched_setaffinity(0,range(120,128) if maximum==8 else range(122,128))
        jobs=limits(maximum)
        print('PHASE',phase,clock(),'jobs',jobs,'pending',len(pending),'affinity',os.sched_getaffinity(0),flush=True)
        t=time.monotonic()
        failed=[]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            fs={pool.submit(work,(BASE,i,OUT,digest,False)):i for i in pending}
            for f in as_completed(fs):
                try:idx,count,sec=f.result()
                except Exception:
                    failed.append(fs[f]);print('FAILED',fs[f],flush=True);continue
                n+=1; tokens+=count; active+=sec
                print('DONE',clock(),idx,n,tokens,'phase_wall_s',round(time.monotonic()-t,2),'active_s',round(active,2),flush=True)
        assert not failed,failed
        assert (n,tokens)==((34,844) if phase=='start' else (225,5912))
        emit(receipt,dict(phase=phase,completed=clock(),groups_cumulative=n,tokens_cumulative=tokens,
                          jobs=jobs,elapsed_s=time.monotonic()-t,worker_seconds_cumulative=active,contract=digest))
        print('MILESTONE',clock(),n,tokens,flush=True)
    print('COMPLETE',clock(),n,tokens,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--wait',type=int)
    args=p.parse_args()
    with Path('training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
