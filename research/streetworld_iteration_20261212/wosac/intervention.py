"""Paired ego braking test. Only the frozen simulator and the past-only input are used."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from adaptive import Adaptive
from dynamics import Kinematic
from idm import IDM


def sha(b):
    return hashlib.sha256(b).hexdigest()


def test(base,name,model,history):
    m=model(json.loads(history),17,int(sha(history)[:8],16))
    originals=np.load(base/"s17"/"local065"/name/"sample.npz")
    assert np.array_equal(m.ids, originals["ids"])
    normal,brake=m.init(),m.init()
    all_delta=[]
    actual=[]
    reference=[]
    for t in range(80):
        normal=m.advance(normal,t)
        brake=m.advance(brake,t,True)
        actual.append(brake.copy())
        reference.append(normal.copy())
        all_delta.append(np.linalg.norm(normal[:,:,:2]-brake[:,:,:2],axis=-1))
    normal=np.stack(reference,axis=2)
    brake=np.stack(actual,axis=2)
    np.savez(base/"intervention"/(name+".npz"),normal=normal,brake=brake,ids=m.ids)
    d=np.stack(all_delta,axis=-1)
    assert np.array_equal(normal[:,:,:,:4].astype(np.float32),originals["states"].astype(np.float32))
    others=d[:,m.ids!=m.ids[m.ego]]
    assert others[:,:,:16].max()==0 and d[:,:,:15].max()==0
    response=d[:,np.flatnonzero(m.ids==40)[0]]
    active=(response>1e-9).any(axis=-1)
    if name=="kinematic":
        assert not active.any()
    else:
        assert active.all() and np.all(np.argmax(response>1e-9,axis=-1)==16)
    # Alter only the ego random stream. The very first world update must have no dependence
    # on this noise or on an independently sampled same-step ego motion.
    m2=model(json.loads(history),17,int(sha(history)[:8],16))
    m2.r[:,m.ego]=0.
    for key in ("headway","clearance","amax","comfort","desired","lane_bias","memory"):
        if hasattr(m2,key):
            getattr(m2,key)[:,m.ego]*=1.2
    y=m2.advance(m2.init(),0)
    diff=abs(y-normal[:,:,0])
    assert diff[:,m.ids!=0].max()==0 and diff[:,m.ego].max()>0
    return dict(perturbed_agent_id=0,accel_mps2=-5.5,first_action_s=1.5,first_ego_change_s=1.6,
                npc_max_change_through_1_6s_m=float(others[:,:,:16].max()),rear_id=40,
                rear_changed_rollouts=int(active.sum()),rear_first_change_s=1.7 if active.any() else None,
                rear_peak_m=float(response.max()),rear_median_peak_m=float(np.median(response.max(axis=-1))),
                new_ego_noise_same_step_other_change=float(diff[:,m.ids!=0].max()),
                paired_reference_matches_submitted_float32=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    base=p.parse_args().base
    (base/"intervention").mkdir(exist_ok=True)
    history=Path("inputs/local065.json").read_bytes()
    out={name:test(base,name,m,history) for name,m in [("kinematic",Kinematic),("idm",IDM),("adaptive",Adaptive)]}
    (base/"intervention"/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
