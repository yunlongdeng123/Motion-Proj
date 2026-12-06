import json,os,time
from pathlib import Path
r=Path(__file__).resolve().parent
while not (r/'delivery_complete.json').exists():
 state=json.loads((r/'state.json').read_text()) if (r/'state.json').exists() else {'phase':'CPU_PREPARATION'}
 d=dict(active=True,pid=os.getpid(),task='HUGSIM native baseline and upstream bridge',phase=state.get('phase'),exclusive_gpu=False,power_dependency=True,updated_unix=time.time())
 for name in ['RESOURCE_LEASE.json','POWER_DEPENDENCY.json']:
  p=r/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
 time.sleep(10)
for name in ['RESOURCE_LEASE.json','POWER_DEPENDENCY.json']:
 p=r/name;d=json.loads(p.read_text());d.update(active=False,phase='DELIVERED');p.write_text(json.dumps(d,indent=2)+'\n')
