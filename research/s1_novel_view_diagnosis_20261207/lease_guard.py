"""保护本轮远端诊断、取回与发布依赖；不管理其他任务或电源。"""
import json
import os
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
while True:
    done = (root / 'delivery_complete.json').exists()
    state = json.loads((root / 'state.json').read_text()) if (root / 'state.json').exists() else {}
    value = dict(active=not done, pid=os.getpid(), task='S1 unedited novel-view diagnosis and proposed 5K plan',
                 phase='DELIVERED' if done else state.get('phase', 'DIAGNOSTIC_PREPARATION'),
                 exclusive_gpu=False, power_dependency=not done, updated_unix=time.time())
    for name in ['RESOURCE_LEASE.json', 'POWER_DEPENDENCY.json']:
        path = root / name
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(value, indent=2) + '\n')
        tmp.replace(path)
    if done:
        break
    time.sleep(10)
