"""Read-only comparison against paired Adaptive samples. Write only under turn/."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from waymo_open_dataset.protos import scenario_pb2
from dynamics import angle, random_streams
from forensics import analyze, box_overlap

ROOT = Path(__file__).resolve().parent
W = (ROOT / "../wosac").resolve()
SCENES = ("womd637","womdee5","local065")
SEEDS = (17,113)
MODELS = ("adaptive","inertia","access")


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def sat_contact(states,dims):
    """Independent positive-overlap SAT for constant-size upright boxes at every sample."""
    n,j,t,_ = states.shape
    i,k = np.triu_indices(j,1)
    radius = .5*np.linalg.norm(dims[:,:2],axis=-1)
    cap = (radius[i]+radius[k]+.05)**2
    for r,poses in enumerate(states):
        possible = np.sum((poses[i,:,:2]-poses[k,:,:2])**2,axis=-1)
        pair,steps = np.where(possible<cap[:,None])
        if len(pair):
            a,b = i[pair],k[pair]
            box_a = np.column_stack([poses[a,steps],dims[a]])
            box_b = np.column_stack([poses[b,steps],dims[b]])
            xy,z = box_overlap(box_a,box_b)
            for m in np.flatnonzero((xy>0.) & (z>0.)):
                yield r,int(a[m]),int(b[m]),int(steps[m]),float(xy[m])


def physical(sample,dims,start,ids,eval_index,mask):
    initial = {(i,k) for _,i,k,*_ in sat_contact(start[None,:,None,:],dims)}
    bad = np.zeros(sample.shape[:3],bool)
    new = np.zeros_like(bad)
    depth = 0.
    impacted = set()
    for r,i,k,t,penetration in sat_contact(sample,dims):
        bad[r,i,t] = bad[r,k,t] = True
        if (i,k) not in initial:
            depth = max(depth,penetration)
            new[r,i,t] = new[r,k,t] = True
            impacted.add((r,ids[i],ids[k]))
    return dict(initial_pairs=sorted([ids[i],ids[k]] for i,k in initial),
                actors_hit=int(bad.any(-1).sum()),actors_new=int(new.any(-1).sum()),
                draws_new=int(new.any((1,2)).sum()),max_new_xy_penetration_m=depth,
                scored_actors_hit=int((bad[:,eval_index] & mask[eval_index]).any(-1).sum()),
                unique_draw_pairs=len(impacted),
                pair_counts=Counter(f"{a}/{b}" for _,a,b in impacted))


def target(rows,j,logged,valid,start,selected):
    """Endpoint in the final logged heading frame. Positive across is left."""
    ok = valid[j]
    last = np.flatnonzero(ok)[-1]
    ref = logged[j,last]
    q = rows[:,j,last]
    direction = np.array([np.cos(ref[3]),np.sin(ref[3])])
    lateral = np.array([-direction[1],direction[0]])
    final = q[:,:2]-ref[:2]
    err = np.linalg.norm(rows[:,j,ok,:3]-logged[j,ok,:3],axis=-1)
    complete = np.concatenate([np.broadcast_to(start[j],(32,1,4)),rows[:,j]],axis=1)
    speed = np.linalg.norm(np.diff(complete[:,:,:2],axis=1),axis=-1)*10.
    yaw_rate = angle(np.diff(complete[:,:,3],axis=1))*10.
    def details(ix):
        return dict(n=int(ix.sum()), ade_future_m=float(err[ix].mean()),fde_m=float(err[ix,-1].mean()),
                    end_within_5m=int((err[ix,-1] < 5.).sum()),
                    median_along_m=float(np.median(final[ix]@direction)),
                    median_across_m=float(np.median(final[ix]@lateral)),
                    mean_abs_across_m=float(np.abs(final[ix]@lateral).mean()),
                    median_abs_yaw_deg=float(np.median(abs(np.degrees(angle(q[ix,3]-ref[3]))))),
                    peak_yaw_rate_rad_s=float(np.abs(yaw_rate[ix]).max()),
                    peak_lateral_accel_mps2=float(np.abs(yaw_rate[ix]*speed[ix]).max()),
                    peak_long_accel_mps2=float(np.abs(np.diff(speed[ix],axis=1)*10.).max()))
    out = dict(joint=details(np.ones(32,dtype=bool)))
    if selected.any():
        out.update(alternate=details(selected),primary=details(~selected))
    return out


def assess(base,seed,scene):
    paths = [(W/"cases" if m=="adaptive" else base)/f"s{seed}"/scene/m for m in MODELS]
    src = read(W/"sources.json")[scene]
    d = read(W/"inputs"/(scene+".json"))
    ids = [tr["id"] for tr in d["tracks"]]
    z = np.array([tr["states"][-1][:4] for tr in d["tracks"]])
    dims = np.array([tr["dims"] for tr in d["tracks"]])
    ix = [ids.index(i) for i in src["evaluation_ids"]]
    ref_path = W/"reference"/(scene+".pb")
    s = scenario_pb2.Scenario.FromString(ref_path.read_bytes())
    track = {t.id:t.states[11:] for t in s.tracks}
    logs = np.array([[[v.center_x,v.center_y,v.center_z,v.heading] for v in track[i]] for i in ids])
    valid = np.array([[v.valid for v in track[i]] for i in ids])
    assert sha(ref_path)==src["reference_sha"]
    orig = read(paths[0]/"sample.json")
    score0 = read(paths[0]/"score.json")
    edges = read(base/"edges/audit.json")[scene]
    assert sha(base/"edges"/(scene+".edges.json"))==edges["edges_sha"]
    r = random_streams(seed,orig["token"],ids.index(d["sdc"]),len(ids))
    assert sha256(r.tobytes()).hexdigest()==orig["noise_sha"]
    output=base if "inertia" in MODELS else base/"preview"
    detail = analyze(output/f"s{seed}",scene,paths)
    assert list(detail["branches"])==list(MODELS)
    result = dict(seed=seed,scene=scene,initial_sdk_pairs=detail["initial_pairs"],
                  log_contacts=detail["reference"],methods={})
    with np.load(paths[0]/"sample.npz",allow_pickle=False) as f:
        unmodified=f["states"]
    for path in paths:
        model = path.name
        sample = read(path/"sample.json")
        resume = read(path/"resume.json")
        sc = read(path/"score.json")
        diag = sc["diagnostics"]
        assert sc["model"] == model and sc["seed"]==seed
        for field in ("sdk","sdk_sha","config_sha","reference_sha","tensorflow","objects","steps","n_joint"):
            assert sc[field]==score0[field]
        assert sc["restored_exact"] and sc["validator_pass"] and sc["n_joint"]==32 and sc["steps"]==80
        assert len(sc["validator_negative_tests"])==3 and not diag["matching_motion_tracks"]
        assert sc["rollouts_sha"]==sha(path/"rollouts.pb")
        assert sample["noise_sha"]==orig["noise_sha"] and sample["input_sha"]==orig["input_sha"]==edges["history_sha"]
        assert sample["unique_float32"]==32 and sample["trajectory_sha"]==resume["trajectory_sha"]
        assert sample["step41_sha"]==resume["step41_sha"]
        approved=[scene+".json"]
        if model=="access":
            approved.append(scene+".edges.json")
            assert sample["edges_sha"]==edges["edges_sha"]
        assert sorted(approved)==sample["reads"] and sorted(approved+["half.npz"])==resume["reads"]
        with np.load(path/"sample.npz",allow_pickle=False) as f:
            states=f["states"]
            assert f["ids"].tolist()==ids
            assert sha256(states.tobytes()).hexdigest()==sample["trajectory_sha"]
        # SDK serializes coordinates to float32. Audit both submitted differences and
        # smaller changes in internal states against previously archived trajectories.
        changed=np.any(states.astype(np.float32)!=unmodified.astype(np.float32),axis=(2,3))
        stable = np.abs(states-unmodified)[~changed]
        roundoff = float(np.max(stable)) if len(stable) else 0.
        gates=sample.get("gates",[])
        for g in gates:
            if g["alternate"]: assert changed[:,ids.index(g["id"])].sum()>=g["alternate"]
        if not any(g["alternate"] for g in gates):
            assert not changed.any() and sc["rollouts_sha"]==score0["rollouts_sha"] and roundoff<1e-9
        strict=physical(states,dims,z,ids,ix,valid)
        physics=detail["branches"][model]
        assert physics["eval_full_horizon"]==diag["full_horizon_n_collisions"]
        rec=dict(sdk=sc["buckets"],ade_m=sc["scores"]["average_displacement_error"],
                 diagnostics={k:diag[k] for k in ("n_collisions","n_offroad","incidence_denominator",
                              "full_horizon_n_collisions","full_horizon_n_offroad","matching_motion_tracks")},
                 events=physics, sharp=strict, gates=gates,
                 max_internal_diff_unaffected=roundoff, serialized_same=sc["rollouts_sha"]==score0["rollouts_sha"],
                 changed_agents={str(ids[i]):int(changed[:,i].sum()) for i in np.flatnonzero(changed.any(0))},
                 noise_sha=sample["noise_sha"],rollouts_sha=sc["rollouts_sha"],
                 score_sha=sha(path/"score.json"),reads=sample["reads"],
                 score_elapsed_s=sc["elapsed_s"],rss_mib=sc["rss_mib"])
        if scene=="womd637":
            j=ids.index(1675)
            selected=np.zeros(32,dtype=bool)
            if any(g["id"]==ids[j] and g["alternate"] for g in gates):
                selected[np.argsort(r[:,j,7])[:16]]=True
            rec["target_1675"]=target(states,j,logs,valid,z,selected)
            rec["target_events"]={oid:[v["n_collision"],v["n_offroad"]] for oid,v in diag["targets"].items()}
        result["methods"][model]=rec
    return result


def main():
    global MODELS
    base = Path(sys.argv[1]).resolve()
    preview=len(sys.argv)>2 and sys.argv[2]=="--access"
    if preview:
        MODELS=("adaptive","access")
    assert ROOT in base.parents and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert len(os.sched_getaffinity(0))<=3
    os.chdir(W)
    data = [assess(base,seed,scene) for seed in SEEDS for scene in SCENES]
    grouped = {}
    for scene in SCENES:
        grouped[scene]={}
        for m in MODELS:
            rows=[x["methods"][m] for x in data if x["scene"]==scene]
            grouped[scene][m] = {k:float(np.mean([r["sdk"][k] for r in rows])) for k in rows[0]["sdk"]}
            grouped[scene][m].update(ade_m=float(np.mean([r["ade_m"] for r in rows])),
                                      new_actors=[r["events"]["actors_hit_new_pair"] for r in rows],
                                      sat_new_actors=[r["sharp"]["actors_new"] for r in rows])
        print(scene,grouped[scene],flush=True)
    source=read(W/"cases/s17/womd637/adaptive/score.json")
    receipt=dict(sdk=source["sdk"],tensorflow=source["tensorflow"],config_sha=source["config_sha"],
                 sdk_sha=source["sdk_sha"],candidate_scores=6*(len(MODELS)-1),paired_baselines=6,
                 validated_unique_per_case=32,checkpoints_verified=6*len(MODELS),
                 simulator_cpu_only=True, affinity=sorted(os.sched_getaffinity(0)),
                 inputs=read(base/"edges/audit.json"),summary=grouped,details=data)
    (base/("access_summary.json" if preview else "assessment.json")).write_text(json.dumps(receipt,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
