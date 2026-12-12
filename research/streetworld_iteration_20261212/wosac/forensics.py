"""Post-score diagnostics. No function in this module is called from a policy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2
from waymo_open_dataset.wdl_limited.sim_agents_metrics import interaction_features as sdk_dist


def pair_distance(a,b):
    """Each column is a two-object world. All box-distance operations are official."""
    pair=np.stack([a,b]).astype(np.float32)
    fields=[tf.constant(pair[:,:,i]) for i in (0,1,2,4,5,6,3)]
    d=sdk_dist.compute_distance_to_nearest_object(
        center_x=fields[0],center_y=fields[1],center_z=fields[2],length=fields[3],width=fields[4],
        height=fields[5],heading=fields[6],valid=tf.ones(pair.shape[:2],tf.bool),
        evaluated_object_mask=tf.constant([True,False]))
    return d.numpy()[0]


def box_overlap(a,b):
    """Independent sharp-corner rectangles (SAT). Return projected penetration and z overlap."""
    delta=b[:,:2]-a[:,:2]
    ca=np.abs(np.cos(a[:,3]-b[:,3]))
    sa=np.abs(np.sin(a[:,3]-b[:,3]))
    depth=[]
    for p,q in ((a,b),(b,a)):
        x=np.cos(p[:,3])*delta[:,0]+np.sin(p[:,3])*delta[:,1]
        y=-np.sin(p[:,3])*delta[:,0]+np.cos(p[:,3])*delta[:,1]
        depth.append((p[:,4]+ca*q[:,4]+sa*q[:,5])*.5-np.abs(x))
        depth.append((p[:,5]+ca*q[:,5]+sa*q[:,4])*.5-np.abs(y))
    return np.min(depth,axis=0), .5*(a[:,6]+b[:,6])-abs(a[:,2]-b[:,2])


def contacts(states,dims,valid):
    """All initially valid actors. Conservative circle bound only filters impossible pairs."""
    n,j,t,_=states.shape
    i,k=np.triu_indices(j,1)
    radius=.5*np.linalg.norm(dims[:,:2],axis=-1)
    cap=(radius[i]+radius[k]+.1)**2
    blocks=[]
    for r in range(n):
        poses=states[r]
        ds=np.sum((poses[i,:,:2]-poses[k,:,:2])**2,axis=2)
        pair,steps=np.where((ds<cap[:,None]) & valid[i] & valid[k])
        if not len(pair):continue
        a,b=i[pair],k[pair]
        obj_a=np.column_stack((poses[a,steps],dims[a]))
        obj_b=np.column_stack((poses[b,steps],dims[b]))
        blocks.append(np.column_stack([np.full(len(a),r),a,b,steps,obj_a,obj_b]))
    if not blocks:return np.zeros((0,5))
    blocks=np.concatenate(blocks)
    dist=np.concatenate([pair_distance(chunk[:,4:11],chunk[:,11:18])
                         for chunk in np.array_split(blocks,1+len(blocks)//30000)])
    out=np.column_stack([blocks[:,:4],dist])
    return out[dist<sdk_dist.COLLISION_DISTANCE_THRESHOLD]


def lanes(history):
    ps,ids,angles=[],[],[]
    for lane in history["lanes"]:
        if lane["kind"] not in (1,2):
            continue
        p=np.array(lane["points"])[:,:2]
        dy=np.gradient(p,axis=0)
        ps.append(p)
        angles.append(np.arctan2(dy[:,1],dy[:,0]))
        ids.extend([lane["id"]]*len(p))
    points=np.concatenate(ps)
    tree=cKDTree(points)
    ids=np.array(ids)
    angles=np.concatenate(angles)
    def closest(st):
        d,i=tree.query(st[:,:2],k=48)
        dyaw=angles[i]-st[:,3,None]
        e=np.arctan2(np.sin(dyaw),np.cos(dyaw))
        k=np.argmin(d**2+12.*e**2,axis=1)
        row=np.arange(len(st))
        return ids[i[row,k]], d[row,k], e[row,k]
    return closest


def lane_report(start,ref,pred,ok,closest):
    j=np.flatnonzero(ok)[-1]
    obs=np.vstack([start,ref[ok]])
    positions=pred[:,j]
    log_lid,log_dist,_=closest(obs)
    lid,dist,angle=closest(positions)
    err=positions[:,:2]-obs[-1,:2]
    heading=obs[-1,3]
    along=err[:,0]*np.cos(heading)+err[:,1]*np.sin(heading)
    across=err[:,1]*np.cos(heading)-err[:,0]*np.sin(heading)
    dyaw=positions[:,3]-heading
    seq=np.asarray([0,1+np.count_nonzero(ok)//2,len(obs)-1])
    return dict(last_step=int(j+1),log_lane_start_mid_end=log_lid[seq].tolist(),
                log_lane_final_dist_m=float(log_dist[-1]),pred_final_lanes=Counter(map(str,lid.tolist())),
                median_pred_lane_dist_m=float(np.median(dist)), median_final_along_m=float(np.median(along)),
                median_final_across_m=float(np.median(across)),
                median_final_abs_heading_deg=float(np.median(abs(np.rad2deg(np.arctan2(np.sin(dyaw),np.cos(dyaw)))))),
                same_lane_count=int(np.sum(lid==log_lid[-1])))


def summarize_case(case,ids,eval_indices,dims,logged,actual_dims,ok,start,closest,folder,initial):
    if (case/"sample.npz").is_file():
        path=case/"sample.npz"
    else:
        path=Path("../visual")/case.name/"sample.npz"
    with np.load(path,allow_pickle=False) as data:
        assert np.array_equal(ids,data["ids"])
        states=data["states"].astype(np.float32)
    scored=json.loads((case/"score.json").read_text())
    targets=scored["diagnostics"]["targets"]
    pair=contacts(states,dims,np.ones_like(ok))
    np.save(folder/(case.name+".npy"),pair)
    times={}
    mask=np.zeros(states.shape[:3],bool)
    newmask=np.zeros_like(mask)
    initial_partners={tuple(q) for q in initial[:,1:3].astype(int)}
    if len(pair):
        r,i,k,t=pair[:,:4].astype(int).T
        mask[r,i,t]=mask[r,k,t]=True
        new=np.array([(a,b) not in initial_partners for a,b in zip(i,k)])
        newmask[r[new],i[new],t[new]]=newmask[r[new],k[new],t[new]]=True
    for j in eval_indices:
        oid=str(ids[j])
        row=targets[oid]
        hit=mask[:,j]&ok[j]
        assert hit.any(-1).sum()==row["n_collision"],(case,j,hit.any(-1).sum(),row)
        diag={}
        if hit.any():
            aa=pair[(pair[:,1]==j) | (pair[:,2]==j)]
            aa=aa[ok[j,aa[:,3].astype(int)]]
            first=[]
            partners=[]
            times_by_actor={}
            for r in np.unique(aa[:,0]):
                c=aa[aa[:,0]==r]
                f=c[c[:,3].argmin()]
                partner=int(f[1] if f[2]==j else f[2])
                first.append(int(f[3]+1))
                partners.append(str(ids[partner]))
                for event in c:
                    other=int(event[1] if event[2]==j else event[2])
                    key=str(ids[other])
                    times_by_actor.setdefault(key,set()).add((int(event[0]),int(event[3])+1))
            diag.update(first_step_min_median_max=[min(first),float(np.median(first)),max(first)],
                        first_partners=Counter(partners),deepest_signed_distance_m=float(aa[:,4].min()))
            diag["_times_by_partner"]=times_by_actor
        if row["mean_final_error_m"]>2 or row["n_offroad"]:
            diag["lane"]=lane_report(start[j],logged[j],states[:,j],ok[j],closest)
        if diag:
            times[oid]=diag
    return dict(all_actors_hit=int(mask.any(-1).sum()),all_actors_n=int(np.prod(mask.shape[:2])),
                actors_hit_new_pair=int(newmask.any(-1).sum()),rollouts_new_pair=int(newmask.any((1,2)).sum()),
                all_actors_rollouts_any=int(mask.any((1,2)).sum()),
                eval_full_horizon=int(mask[:,eval_indices].any(-1).sum()),targets=times)


def analyze(base,scene,folders):
    hist=json.loads(Path("inputs",scene+".json").read_text())
    ids=np.array([tr["id"] for tr in hist["tracks"]])
    dims=np.array([tr["dims"] for tr in hist["tracks"]])
    start=np.array([tr["states"][-1][:4] for tr in hist["tracks"]])
    closest=lanes(hist)
    s=scenario_pb2.Scenario.FromString(Path("reference",scene+".pb").read_bytes())
    meta=json.loads(Path("sources.json").read_text())[scene]
    targets=meta["evaluation_ids"]
    ix=[list(ids).index(i) for i in targets]
    trmap={tr.id:tr for tr in s.tracks}
    obs=[trmap[i].states[11:] for i in ids]
    logged=np.array([[[p.center_x,p.center_y,p.center_z,p.heading] for p in tr] for tr in obs],np.float32)
    actual_dims=np.array([[[p.length,p.width,p.height] for p in tr] for tr in obs],np.float32)
    valid=np.array([[p.valid for p in tr] for tr in obs])
    reference=contacts(logged[None],dims,valid)
    initial=contacts(start[None,:,None,:].astype(np.float32),dims,np.ones((len(ids),1),bool))
    label={}
    seen={}
    contributors={int(min(i,k)) for _,i,k,_,_ in reference}
    for j in sorted(contributors | set(ix)):
        hits=reference[(reference[:,1]==j) | (reference[:,2]==j)]
        other=np.array([int(i) if k==j else int(k) for r,i,k,t,d in hits])
        for p in np.unique(other):
            if j not in ix and (p in ix or p<j):continue
            a=hits[other==p]
            t=a[:,3].astype(int)
            b1=np.column_stack([logged[j,t],actual_dims[j,t]])
            b2=np.column_stack([logged[p,t],actual_dims[p,t]])
            dd=pair_distance(b1,b2)
            xy,z=box_overlap(b1,b2)
            label.setdefault(str(ids[j]),{})[str(ids[p])]=dict(
                sdk_overlap_steps=(np.sort(t)+1).tolist(),min_sdk_distance_m=float(a[:,4].min()),
                per_frame_rounded_overlap_steps=(np.sort(t[dd<0])+1).tolist(),
                per_frame_upright_obb_overlap_steps=(np.sort(t[(xy>0)&(z>0)])+1).tolist(),
                max_obb_depth_xy_m=float(xy.max()), min_vertical_overlap_m=float(z.min()),
                min_center_distance_xy_m=float(np.linalg.norm(b1[:,:2]-b2[:,:2],axis=-1).min()))
    dest=base/"forensics"/scene
    dest.mkdir(parents=True,exist_ok=True)
    np.save(dest/"log.npy",reference)
    for case in folders:
        if not (case/"score.json").is_file():
            continue
        item=summarize_case(case,ids,ix,dims,logged,actual_dims,valid,start,closest,dest,initial)
        for oid,data in item["targets"].items():
            by_partner=data.pop("_times_by_partner",{})
            for other,hits in by_partner.items():
                matched=label.get(oid,{}).get(other,{}).get("sdk_overlap_steps",[])
                same_step={r for r,t in hits if t in matched}
                onset={r:min(t for j,t in hits if j==r) for r,t in hits}
                data.setdefault("matched_log_contacts",{})[other]=dict(
                    any_hit_rollouts=len(onset),same_pair_overlapping_step=len(same_step),
                    same_pair_same_onset=sum(v==min(matched) for v in onset.values()) if matched else 0)
        seen[case.name]=item
        print(scene,case.name,item["all_actors_hit"],"/",item["all_actors_n"],flush=True)
    return dict(initial_pairs=[[int(ids[int(i)]),int(ids[int(k)])] for _,i,k,_,_ in initial],
                reference=label,branches=seen)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("scenes",nargs="+")
    p.add_argument("--vision",action="store_true")
    args=p.parse_args()
    for scene in args.scenes:
        if args.vision:
            paths=sorted((args.base/"vision").glob("*"))
        else:
            paths=[args.base/"s17"/scene/m for m in ("kinematic","idm","adaptive")]
        detail=analyze(args.base,scene,paths)
        dest=args.base/"forensics"/(("visual" if args.vision else scene)+".json")
        dest.write_text(json.dumps(detail,allow_nan=False,indent=2)+"\n")
