"""Independent, single-anchor evaluation. Trackers see only RGB and SSDLite boxes."""
import os
os.environ["OMP_THREAD_LIMIT"]="2"
os.environ["OMP_WAIT_POLICY"]="passive"
from candidate_rgb import OUT,VIS,HERE,read,write,sha,np,cv2
from cpu_live import Sensor,Adaptive,WOS,TAGS,matrix,digest,predictions,rgbsha,assess,project_box
from driver import side_box
from appearance_check import Confirm,Texture
from rgb_visibility import Visibility
from score_visibility import plan
from score_rgb import clean_pool
from copy import deepcopy
from pathlib import Path
import torch
import time,sys


def owners(sensor,views):
    tags=[cv2.remap(f.tag,sensor.xx,sensor.yy,cv2.INTER_NEAREST) for f in sensor.rig]
    for o,v in zip(tags,views):
        assert int((o==4).sum())==v["controlled_pixels"]["4"]
        assert int((o==10).sum())==v["controlled_pixels"]["10"]
    return tags


def projection(sensor,m,x,negative=False):
    D=matrix(x[0])@sensor.inverse[0]
    cameras=[]
    for f in sensor.rig:
        M=f.A@np.linalg.inv(D@f.T)[:3]
        table={}
        for tag,j in sensor.slot.items():
            if (negative and tag==4) or not m.car[j]:continue
            L,W,H=m.dims[j]
            a,b,c,yaw=x[j,:4]
            visit=dict(length=L,width=W,height=H,x=a,y=b,z=c,yaw=yaw)
            projected=project_box(visit,M)
            if projected is not None:table[f"A{tag-1}"]=projected
        cameras.append(table)
    return cameras


def score(detections,projection,tags):
    scored=assess(detections,projection)
    near=[d for d in scored if side_box(d)]
    hits={k:False for k in ("A3","A9","near","any_unpaired","side_A3","side_unpaired","pixel_A3")}
    boxes=[]
    mask=tags[2]==4
    for d in scored:
        if d["track"] in ("A3","A9"):hits[d["track"]]=True
        if d["track"] is None:hits["any_unpaired"]=True
        x,y,r,b=np.rint(d["xyxy"]).astype(int)
        if d["cam"]!=2:continue
        pixels=int(mask[y:b,x:r].sum())
        frac=pixels/max(1,int(mask.sum()))
        if frac>=.50 and pixels>=20:hits["pixel_A3"]=True
        side=side_box(d)
        if side:
            hits["near"]=True
            hits["side_A3"]|=d["track"]=="A3"
            hits["side_unpaired"]|=d["track"] is None
        boxes.append(dict(near=side,track=d["track"],iou=d["iou"],score=d["score"],
                          xyxy=d["xyxy"],via=d.get("via"),overlap_pixels=pixels,coverage=frac))
    return dict(flags=hits,right=boxes)


def run_episode(sensor,m,j,source):
    start=time.monotonic()
    config=read(source/"config.json")
    tag=f"anchor113_{j:02d}"
    archive=source/f"episode_{j:02d}.npy"
    event_file=archive.with_suffix(".json")
    record=read(event_file)
    assert record["npy_sha"]==sha(archive) and record["config_sha"]==sha(source/"config.json")
    assert record["summary"]["episode"]==j and len(record["events"])==80
    assert config["detector"]==sensor.model_hash and config["noise_sha"]==digest(m.r)
    assert config["seed"]==113 and config["anchor_only"] and config["anchor"]==70
    assert config["tag_join"]=={str(k):v for k,v in TAGS.items()}
    traj=np.load(archive)
    assert traj.shape==(27,80,4) and np.isfinite(traj).all()
    initial=m.init()[j,:,:4]
    states=np.concatenate([initial[None],traj.transpose(1,0,2)])
    assert np.array_equal(states[1:,0,0],np.asarray([v["x"] for v in record["events"]]))
    sensor.reset_scene(m)
    observers=dict(confirm=Confirm(),texture=Texture(),visibility=Visibility())
    series=[]
    hard=[]
    paths=OUT/"recognition"/tag
    paths.mkdir(parents=True,exist_ok=False)
    for t,x in enumerate(states[:-1]):
        img,v=sensor.shoot(x,"rgb")
        key=rgbsha(img)
        assert key==record["events"][t]["rgb"],(j,t,key,record["events"][t]["rgb"])
        pos_owner=owners(sensor,v)
        cams=np.hsplit(img,3)
        boxes=predictions(sensor.net,cams)
        result=dict(t=t,rgb=key,raw=70+t,a3_pixels=[int((o==4).sum()) for o in pos_owner],positive={})
        if t>=30:
            if t==30:sustained=deepcopy(observers)
            single=deepcopy(observers)
            removed,nv=sensor.shoot(x,"rgb",remove=[4])
            neg_owner=owners(sensor,nv)
            assert all((o!=4).all() for o in neg_owner)
            diff=np.any(img!=removed,axis=2)
            result["removed_rgb"]=rgbsha(removed)
            result["altered"]=[int(m.sum()) for m in np.hsplit(diff,3)]
            views=np.hsplit(removed,3)
            candidates=predictions(sensor.net,views)
            for group,tracks in (("single",single),("sustained",sustained)):
                result[group]={}
                for name,tracker in tracks.items():
                    ds=tracker.update(views,clean_pool(candidates))
                    # Geometry enters only after the RGB prediction completed.
                    result[group][name]=score(ds,projection(sensor,m,x,True),neg_owner)
                    if name=="visibility":
                        result[group][name]["diagnostics"]=tracker.audit
        for name,tr in observers.items():
            ds=tr.update(cams,clean_pool(boxes))
            result["positive"][name]=score(ds,projection(sensor,m,x),pos_owner)
            if name=="visibility":result["positive"][name]["diagnostics"]=tr.audit
        series.append(result)
        if t>=30:
            baseline=result["single"]["confirm"]["flags"]["near"]
            proposed=result["single"]["visibility"]["flags"]["near"]
            missed=not result["positive"]["visibility"]["flags"]["A3"]
            if baseline or proposed or missed or t in (30,50,79):
                pair=np.hstack([img[:,-416:],removed[:,-416:]])
                assert cv2.imwrite(str(paths/f"{t:02d}.jpg"),pair,[cv2.IMWRITE_JPEG_QUALITY,94])
                hard.append(t)
        if t%10==9:
            print("checkpoint",j,t,round(time.monotonic()-start,2),flush=True)
    write(paths/"rows.json",series)
    return summarize_case(series,paths,source,event_file,archive,tag,sensor,j,start,hard)


def summarize_case(rows,path,source,event_file,archive,tag,sensor,j,start,examples):
    def counts(group,sel):
        selected=[r for r in rows if group in r and sel(r)]
        info=dict(n=len(selected))
        for mode in ("confirm","texture","visibility"):
            flags=[r[group][mode]["flags"] for r in selected]
            if not flags:continue
            info[mode]={k:sum(v[k] for v in flags) for k in flags[0]}
            info[mode]["near_t"]=[r["t"] for r in selected if r[group][mode]["flags"]["near"]]
            if group=="positive":info[mode]["missed_A3_t"]=[r["t"] for r in selected if not r[group][mode]["flags"]["A3"]]
        return info
    vals=np.array([r["a3_pixels"] for r in rows])
    whole=lambda r:True
    late=lambda r:r["t"]>=30
    vis=lambda r:r["a3_pixels"][2]>=20
    data=dict(episode=j,seed=113,anchor=70,rgb_match=len(rows),positive=counts("positive",whole),
              positive_late=counts("positive",late),positive_visible=counts("positive",vis),
              single=counts("single",whole),sustained=counts("sustained",whole),
              single_visible=counts("single",vis),sustained_visible=counts("sustained",vis),
              right_pixel_range=[int(vals[:,2].min()),int(vals[:,2].max())],
              late_pixel_range=[int(vals[30:,2].min()),int(vals[30:,2].max())],
              all_views_visible=int((vals.sum(axis=1)>0).sum()),negative_pixels=0,
              changed_triplets=sum(sum(r["altered"])>0 for r in rows[30:]),
              examples_t=examples,seconds=time.monotonic()-start,threads=2,
              audit_sha={str(p.name):sha(p) for p in (OUT/"recognition_lock.json",path/"rows.json",
                event_file,archive,source/"config.json",Path(__file__),VIS/"cpu_live.py",VIS/"libsplat.so")})
    write(OUT/f"{tag}.json",data)
    print("verified",j,data["right_pixel_range"],data["positive"]["visibility"],data["single"]["visibility"],flush=True)
    return data


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and not torch.cuda.is_available()
    assert len(os.sched_getaffinity(0))<=2
    assert plan()==read(OUT/"recognition_lock.json")
    inp=WOS/"inputs/local065.json"
    source=VIS/"eng_rgb113"
    config=read(source/"config.json")
    assert sha(inp)==config["input_sha"]
    m=Adaptive(read(inp),113,int(sha(inp)[:8],16))
    sensor=Sensor()
    for rig in sensor.rig:rig.threads=2
    for j in map(int,sys.argv[1:]):
        run_episode(sensor,m,j,source)


if __name__=="__main__":
    main()
