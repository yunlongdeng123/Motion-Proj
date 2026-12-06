"""Hold the remaining transfer/validation dependency until verified GPU delivery."""
import json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
while True:
    done=(ROOT/'gpu_delivery_complete.json').exists()
    state=json.loads((ROOT/'queue/state.json').read_text()) if (ROOT/'queue/state.json').exists() else {}
    gpu_active=state.get('status') in ['GPU_SMOKE','GPU_FORMAL']
    record=dict(task=ROOT.name,pid=os.getpid(),active=not done,power_dependency=not done,exclusive_gpu=False,
                phase='DELIVERED' if done else 'GPU_ACTIVE_THEN_CPU_DELIVERY' if gpu_active else 'CPU_TRANSFER_AND_VALIDATION',updated_unix=time.time())
    for path in [ROOT/'POWER_DEPENDENCY.json']+([] if gpu_active else [ROOT/'RESOURCE_LEASE.json']):
        tmp=path.with_suffix('.guard.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)
    if done:break
    time.sleep(5)
