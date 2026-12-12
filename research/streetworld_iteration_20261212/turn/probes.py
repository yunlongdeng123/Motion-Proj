"""Counterfactual checks using only existing past histories, maps and paired samples."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import sys
import os
import numpy as np

import dynamics
from maneuver import Maneuver

W = Path("../wosac").resolve()


def pseudo(d):
    # Stable token is held externally. Neither object identifiers nor absolute coordinates
    # should be used to activate a branch.
    x = copy.deepcopy(d)
    x["sdc"] += 30000
    for tr in x["tracks"]:
        tr["id"] += 30000
    return x


def transformed(d,edges):
    x = copy.deepcopy(d)
    phi=.62
    R=np.array([[np.cos(phi),np.sin(phi)],[-np.sin(phi),np.cos(phi)]])
    offset=np.array([319.,-130.])
    for tr in x["tracks"]:
        for st in tr["states"]:
            if st is not None:
                st[:2]=(st[:2] @ R+offset).tolist()
                st[3]=float(dynamics.angle(st[3]+phi))
                st[4:6]=(st[4:6] @ R).tolist()
    for lane in x["lanes"]:
        p=np.array(lane["points"])
        p[:,:2]=p[:,:2] @ R+offset
        lane["points"]=p.tolist()
    for signal in x["signals"]:
        signal[-2:]=(signal[-2:] @ R + offset).tolist()
    return x,[(np.asarray(p) @ R + offset).tolist() for p in edges], R,offset


def samples(path):
    with np.load(path/"sample.npz",allow_pickle=False) as f:
        return f["states"]


def rollout(policy,intervene=False):
    x=policy.init()
    history=[]
    for t in range(80):
        x=policy.advance(x,t,intervene)
        history.append(x[:,:,:4])
    return np.stack(history,axis=2)


def alternate(policy):
    return [int(k) for k in policy.special]


def first_step(model):
    return model.advance(model.init(),0)


def gate_counterfactuals(d,edges,ref,seed,token):
    """Alter only the map, signal or observed heading, never the future track."""
    rows=[]
    for i in alternate(ref):
        info=next(g for g in ref.gates if g["id"]==ref.ids[i])
        mid,width=info["portal"]
        u=ref.routes[i,50]-ref.routes[i,20]
        u=u/np.linalg.norm(u)
        side=-np.sign(ref.w0[i])*np.array([-u[1],u[0]])
        center=ref.start[i,:2]+mid*u
        barrier=center+8*side+np.linspace(-width/2,width/2,41)[:,None]*u
        closed=Maneuver(d,seed,token,"access",edges+[barrier.tolist()])
        no_turn=copy.deepcopy(d)
        tr=no_turn["tracks"][i]
        for st in tr["states"][-6:]:
            st[3]=tr["states"][-1][3]
        settled=Maneuver(no_turn,seed,token,"access",edges)
        midpoint=ref.routes[i,30]
        k=min((l for l in d["lanes"] if l["kind"] in (1,2)),
              key=lambda l:np.linalg.norm(np.asarray(l["points"])[:,:2]-midpoint,axis=1).min())
        stopped=copy.deepcopy(d)
        stopped["signals"].append([k["id"],4,*midpoint])
        red=Maneuver(stopped,seed,token,"access",edges)
        assert red.red[i]<mid
        assert all(i not in alternate(plan) for plan in (closed,settled,red))
        rows.append(dict(index=i,blocked_by_edge=True,blocked_by_red=True,red_distance_m=float(red.red[i]),
                         removed_by_zero_yaw_rate=True))
    return rows


def check(base,seed,scene):
    payload=(W/"inputs"/(scene+".json")).read_bytes()
    d=json.loads(payload)
    token=int(sha256(payload).hexdigest()[:8],16)
    edges=json.loads((base/"edges"/(scene+".edges.json")).read_text())
    orig=samples(W / f"cases/s{seed}"/scene/"adaptive")
    ref=Maneuver(d,seed,token,"access",edges)
    ret={"scene":scene,"seed":seed,"selected_indices":alternate(ref)}
    x=first_step(ref)
    swap=first_step(Maneuver(pseudo(d),seed,token,"access",edges))
    assert np.array_equal(x,swap)
    ret["renamed_first_step_equal"]=True
    original=dynamics.random_streams
    first_diffs={}
    for target in ("ego","world"):
        def replacement(seed,token,ego,n):
            standard=original(seed,token,ego,n)
            changed=original(seed+101,token,ego,n)
            mask=np.arange(n)==ego
            if target=="world":
                mask=~mask
            standard[:,mask]=changed[:,mask]
            return standard
        try:
            dynamics.random_streams=replacement
            step=first_step(Maneuver(d,seed,token,"access",edges))
        finally:
            dynamics.random_streams=original
        unaffected=(np.arange(len(ref.ids))!=ref.ego)
        if target=="world":
            unaffected=~unaffected
        assert np.array_equal(step[:,unaffected],x[:,unaffected])
        delta=step[:,~unaffected]-x[:,~unaffected]
        first_diffs[target]=dict(other_population_max_diff=0.,
                            changed_population_max_xy_m=float(np.linalg.norm(delta[:,:,:2],axis=-1).max()),
                            changed_population_max_heading_rad=float(np.abs(dynamics.angle(delta[:,:,3])).max()))
    ret["swap_noise_first_step"]=first_diffs
    view,map_view,R,offset=transformed(d,edges)
    moved=Maneuver(view,seed,token,"access",map_view)
    assert alternate(moved)==alternate(ref)
    xy=(first_step(moved)[:,:,:2]-offset) @ R.T
    ret["rigid_first_xy_max_m"]=float(np.max(np.abs(xy-x[:,:,:2])))
    assert ret["rigid_first_xy_max_m"]<1e-8
    if ref.special:
        ret["gate_counterfactuals"]=gate_counterfactuals(d,edges,ref,seed,token)
        nominal=rollout(ref)
        assert np.array_equal(nominal,samples(base/f"s{seed}"/scene/"access"))
        restored=rollout(Maneuver(d,seed,token,"access",[]))
        assert np.array_equal(restored.astype(np.float32),orig.astype(np.float32))
        ret["remove_edges_max_internal_diff"]=float(np.max(np.abs(restored-orig)))
        ret["remove_edges_restores_baseline"]=True
        # Each perturbation shifts only road boundaries, retaining the same history token.
        offsets=[]
        for delta in ([.5,0],[-.5,0],[0,.5],[0,-.5]):
            other=Maneuver(d,seed,token,"access",[(np.asarray(p)+delta).tolist() for p in edges])
            offsets.append(dict(boundary_shift_m=delta,selected_indices=alternate(other)))
        ret["edge_sensitivity"]=offsets
        twice=Maneuver(d,seed,token,"access",[
            np.stack((np.asarray(e)[:-1],.5*(np.asarray(e)[1:]+np.asarray(e)[:-1])),axis=1).reshape(-1,2).tolist()+[e[-1]] for e in edges])
        assert alternate(twice)==alternate(ref)
        ret["edge_resampled_same_branch"]=True
    if scene=="local065":
        nominal=samples(base/f"s{seed}"/scene/"access")
        action=rollout(ref,True)
        idx=np.flatnonzero(ref.ids==json.loads((W/"sources.json").read_text())[scene]["eval_roles"]["rear"])[0]
        rear=np.linalg.norm(action[:,idx,:,:2]-nominal[:,idx,:,:2],axis=-1)
        assert not np.any(rear[:,:16]) and np.any(rear[:,16:])
        ret["brake_probe"]=dict(first_step=int(np.flatnonzero(rear.any(0))[0]+1),
                           count=int(rear.any(1).sum()),max_m=float(rear.max()),
                           median_peak_m=float(np.median(rear.max(axis=1))))
    print(ret,flush=True)
    return ret


def main():
    assert len(os.sched_getaffinity(0))<=3 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    base=Path(sys.argv[1]).resolve()
    assert Path.cwd() in base.parents
    out=[check(base,seed,scene) for seed in (17,113) for scene in ("womd637","womdee5","local065")]
    (base/"probes.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
