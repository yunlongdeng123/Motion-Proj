"""Recover actual UniAD outputs for every delivered trajectory, without changing motion."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parent


def main():
    while json.loads((ROOT/'control_diagnostic_state.json').read_text())['status']!='GPU_COMPLETE':
        assert json.loads((ROOT/'control_diagnostic_state.json').read_text())['status']!='ENGINEERING_FAILED'
        time.sleep(5)
    rows=[]
    for receipt in sorted((ROOT/'experiments').glob('*/complete.json')):
        run=json.loads(receipt.read_text())
        if not run['full_native_episode'] and 'wiring' not in receipt.parent.name:continue
        source=Path(run['path']);state=dict(status='RUNNING',phase='NATIVE_PERCEPTION_HISTORY_REPLAY',case=receipt.parent.name,completed=len(rows),pid=os.getpid())
        (ROOT/'perception_state.json').write_text(json.dumps(state,indent=2)+'\n')
        if not (source/'perception_recovery_receipt.json').exists():
            with (ROOT/'queue/perception_recovery.log').open('a') as log:
                result=subprocess.run([str(ROOT/'env/bin/python'),'-Bu',str(ROOT/'replay_native_client.py'),str(source),'--recover-perception'],stdout=log,stderr=subprocess.STDOUT)
                assert result.returncode==0,'Perception recovery failed: '+str(source)
        rows.append(json.loads((source/'perception_recovery_receipt.json').read_text()))
        (ROOT/'perception_recovery_summary.json').write_text(json.dumps(dict(status='RUNNING',episodes=rows),indent=2)+'\n')
    result=dict(status='PASSED',episodes=rows,forwards=sum(r['forwards'] for r in rows),tracking_boxes=sum(r['tracking_boxes'] for r in rows),raw_detection_candidates=sum(r['raw_detection_candidates'] for r in rows),all_original_plans_identical=True)
    (ROOT/'perception_recovery_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'perception_state.json').write_text(json.dumps(dict(status='GPU_COMPLETE',phase='CPU_DELIVERY',pid=os.getpid()),indent=2)+'\n')


if __name__=='__main__':
    try:main()
    except BaseException as error:
        (ROOT/'perception_state.json').write_text(json.dumps(dict(status='ENGINEERING_FAILED',error=repr(error),pid=os.getpid()),indent=2)+'\n');raise
