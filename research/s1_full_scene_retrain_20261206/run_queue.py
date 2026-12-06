from pathlib import Path
import subprocess,json,time,os,traceback,hashlib
R=Path(__file__).resolve().parent
C=json.loads((R/'gpu_commands.json').read_text())
def write(p,v):
 p=Path(p);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)
state=dict(status='RUNNING',pid=os.getpid(),stages={},started_unix=time.time(),formal_budget=5000,conditional_total=10000)
write(R/'RESOURCE_LEASE.json',dict(active=True,pid=os.getpid(),task='S1 whole-scene front3 refinement',power_policy='finish validation, archive and delivery before power decision',started_unix=time.time()))
env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
try:
 for name in ['remote_cpu','gpu_smoke','gpu_replay','accept_smoke','formal_added5k']:
  if name in ['gpu_smoke','gpu_replay','formal_added5k']:
   deadline=time.time()+45
   while True:
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if not apps:break
    if time.time()>deadline:raise RuntimeError('other GPU processes: '+apps)
    time.sleep(2)
  state['current']=name;state['stages'][name]=dict(status='RUNNING',started_unix=time.time(),argv=C[name]);write(R/'queue/live_state.json',state)
  with (R/'logs'/str(name+'.log')).open('w') as log:
   process=subprocess.Popen(C[name],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=R)
   state['stages'][name]['pid']=process.pid;write(R/'queue/live_state.json',state)
   code=process.wait()
  state['stages'][name].update(status='COMPLETE' if code==0 else 'FAILED',returncode=code,finished_unix=time.time());write(R/'queue/live_state.json',state)
  if code:raise RuntimeError(name+' failed: '+str(code))
 state['status']='ADDED5K_COMPLETE_AWAITING_SCIENTIFIC_GATE'
except Exception:
 state['status']='ENGINEERING_FAILURE';state['error']=traceback.format_exc()
finally:
 state['updated_unix']=time.time();write(R/'queue/live_state.json',state)
 write(R/'RESOURCE_LEASE.json',dict(active=False,pid=os.getpid(),status=state['status'],updated_unix=time.time(),pending='inspect/fix/5K gate and delivery',shutdown_allowed=False))
