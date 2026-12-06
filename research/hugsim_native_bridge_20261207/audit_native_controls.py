"""Read-only native-controller diagnostic; never changes benchmark controller or outputs."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent;REPO=ROOT/'vendor/HUGSIM';sys.path[:0]=[str(REPO),str(REPO/'sim')]
from sim.utils import sim_utils


def main():
    original=sim_utils.plan2control;captured={}
    def record(reference,initial):
        captured['reference']=np.asarray(reference).copy();captured['initial']=np.asarray(initial).copy()
        return original(reference,initial)
    sim_utils.plan2control=record
    cases=[]
    for name,raw,speed in [('straight_5mps',np.column_stack([np.zeros(6),np.arange(1,7)*2.5]),5.),
                           ('stop_from_5mps',np.zeros((6,2)),5.),
                           ('slight_right',np.column_stack([np.arange(1,7)*.1,np.arange(1,7)*2.5]),5.)]:
        command=sim_utils.traj2control(raw,dict(ego_velo=speed,ego_steer=0.))
        ref=captured['reference'];xy=ref[1:,:2];delta=np.diff(np.vstack([[0.,0.],xy]),axis=0);expected=np.arctan2(delta[:,1],delta[:,0])
        error=np.arctan2(np.sin(ref[1:,2]-expected),np.cos(ref[1:,2]-expected))
        cases.append(dict(name=name,raw_right_forward_m=raw.tolist(),official_reference=ref.tolist(),xy_tangent_heading_rad=expected.tolist(),reference_heading_difference_rad=error.tolist(),official_accel_mps2=float(command[0]),official_steer_rate_radps=float(command[1])))
    output=dict(status='READ_ONLY_DIAGNOSTIC_COMPLETE',cases=cases,
        observation='native traj2control swaps XY for reference positions, but derives reference headings from unswapped raw pairs; the discrepancy is measured here',
        baseline_controller_changed=False,source='sim/utils/sim_utils.py::traj2control and original sim/ilqr/lqr.py',
        interpretation='This is a coordinate-consistency issue to investigate before attributing executed trajectory errors solely to visual reconstruction. No corrected-controller benchmark is reported.')
    (ROOT/'native_control_audit.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(cases),flush=True)


if __name__=='__main__':main()
