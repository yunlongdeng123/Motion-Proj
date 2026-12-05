"""Finish the full baseline first, then restore one scene for edit validation."""
import os,time
from pathlib import Path
from align_common import ROOT,write
from launch_job import launch

def main():
    while not (ROOT/'geometry/evaluation_baseline_full/metrics.json').exists():
        p=Path('/proc/45332/stat')
        if not p.exists() or p.read_text().split(') ')[1][0]=='Z':raise RuntimeError('full baseline evaluation ended without metrics')
        write(ROOT/'engineering/serial_readonly_status.json',dict(status='WAITING_BASELINE',pid=os.getpid(),power_policy='KEEP_ON'));time.sleep(10)
    launch('geometry_full_edits_serial_r4',ROOT/'env/bin/python','geometry_probes.py',['--quick','--checkpoint',str(ROOT/'geometry/smoke_joint_r1/complete.pt'),'--output','geometry/probes_smoke_full_edits_r4'],wait=True)
    write(ROOT/'engineering/serial_readonly_status.json',dict(status='COMPLETE',new_optimizer_updates=0,power_policy='KEEP_ON'))
if __name__=='__main__':main()
