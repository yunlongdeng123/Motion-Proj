"""Targeted S1 attribution at fixed poses. GPU use only after the exclusive slot is granted."""
import contextlib
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import cv2
import numpy as np

OUT=Path(__file__).resolve().parent
JOBS=OUT.parents[1]
LOOP=JOBS/"streetworld_recam_20261212/loop"
VISUAL=OUT.parent/"visual/live01"
DATA=JOBS/"hugsim_alignment_20261206/data"
LOCK=JOBS/"S1_front3_recam199_20261211/queue/gpu.lock"
BOOT=os.environ["EXPECTED_BOOT_ID"]
UUID=os.environ["EXPECTED_GPU_UUID"]
CASES=("recam","brake","yield")
K=2
W,H=416,240
cv2.setNumThreads(1)


def read(p):
    return json.loads(p.read_text())


def write(p,x):
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(x,allow_nan=False,indent=1)+"\n")
    tmp.replace(p)


def sha(x):
    if isinstance(x,Path):x=x.read_bytes()
    if isinstance(x,np.ndarray):x=x.tobytes()
    return hashlib.sha256(x).hexdigest()


def rgbsha(bgr):
    return sha(np.ascontiguousarray(bgr[:,:,::-1]))


def pose(v):
    c,s=math.cos(v["yaw"]),math.sin(v["yaw"])
    return np.array([[c,-s,0,v["x"]],[s,c,0,v["y"]],[0,0,1,v["z"]],[0,0,0,1]])


def physical_data():
    f=DATA/"physics/map_tracks.json.gz"
    assert sha(f)=="e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
    frames=json.loads(gzip.decompress(f.read_bytes()))["frames"]
    mapping=read(DATA/"actor_mapping.json")["track_to_owner"]
    logs={}
    for raw in range(101,151):
        frame=frames[raw]
        off=np.array(frame["map_offset"])
        objs={}
        for q in frame["boxes"]:
            tag=mapping.get(q["track_id"])
            if q["type"] not in (1,2,4) or not tag:continue
            center=np.array(q["xyz"])+off
            angle=math.atan2(np.sin(q["yaw"]),np.cos(q["yaw"]))
            objs[tag]=dict(x=center[0],y=center[1],z=center[2],yaw=angle)
        logs[raw]=(off,objs)
    return logs


def request(log,s,deleted,output):
    # Same world-space changes as NativeSensors.render, with all uncontrolled actors unmodified.
    raw=s["raw"]
    offset,objs=log[raw]
    controlled=[v for v in s["agents"] if v["id"] in s["controlled"] and v["tag"] is not None]
    assert 4 in objs and any(v["tag"]==4 and v["id"]=="A3" for v in controlled)
    motions={v["tag"]:(pose(v)@np.linalg.inv(pose(objs[v["tag"]]))).tolist()
             for v in controlled if not (deleted and v["tag"]==4)}
    delta=pose(s["ego"])@np.linalg.inv(pose(s["ref_ego"]))
    return dict(raw=raw,delta=delta.tolist(),offset=offset.tolist(),motions=motions,
                allowed=[k for k in objs if not (deleted and k==4)],kind="rgb",output=str(output))


def verify_inputs():
    logs=physical_data()
    inputs={}
    for case in CASES:
        seq=read(LOOP/f"r2/cases/{case}.json")["states"]
        rows=[s for s in seq if 101<=s["raw"]<=150]
        assert [s["raw"] for s in rows]==list(range(101,151))
        for s in rows:
            raw=s["raw"]
            source=VISUAL/f"{case}/{raw:03d}.png"
            native=cv2.imread(str(source))
            assert native.shape==(H,3*W,3)
            for image,view in zip(np.hsplit(native,3),s["vision"]["views"]):
                assert sha(image)==view["native_rgb_sha"]
            pose_img=cv2.imread(str(LOOP/f"r2/frames/{case}/raw{raw:03d}.png"))
            assert rgbsha(pose_img)==s["rgb_sha"]
            if case=="recam":
                assert (VISUAL/f"{case}/{raw:03d}_absent.png").exists()
            for deleted in (False,True):
                req=request(logs,s,deleted,OUT/"unused.npy")
                assert (4 not in req["allowed"])==deleted
                assert (4 not in req["motions"])==deleted
        inputs[case]=rows
    return logs,inputs


def summarize_transfer(source,target,motions,delta,K,T,reference):
    # Exact image-space replay for independent cross-check of native_worker.apply.
    sr,sz,so=source
    rgb,z,o=target
    y,x=np.meshgrid(np.arange(H),np.arange(W),indexing="ij")
    ray=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T
    xyz=ray*z[...,None]
    def project(M,p):return p@M[:3,:3].T+M[:3,3]
    p0=project(np.linalg.inv(T)@delta@T,xyz)
    for tag,motion in motions.items():
        m=o==int(tag)
        if m.any():p0[m]=project(np.linalg.inv(T)@np.linalg.inv(motion)@delta@T,xyz[m])
    uv=p0@K.T
    d=uv[:,:,2]
    u,v=np.moveaxis((uv[:,:,:2]/np.maximum(d[:,:,None],.1)).astype("float32"),2,0)
    def get(a,mode=cv2.INTER_NEAREST):return cv2.remap(a,u,v,mode,borderMode=cv2.BORDER_CONSTANT)
    m=(u>=0)&(u<W-1)&(v>=0)&(v<H-1)&(d>.2)&(get(so)==o)&(np.abs(d-get(sz))<.28+.06*d)
    w=cv2.GaussianBlur(m.astype("float32"),(5,5),.9)*m
    prior=get(reference,cv2.INTER_LINEAR)
    out=np.rint((1.-w[...,None])*rgb+w[...,None]*prior).astype("uint8")
    return out,dict(w=w,u=u,v=v,prior=prior,src_tag=so,src_z=sz,src_native=sr,
                    native=rgb,z=z,tag=o)


def diagnostics(renderer,cam):
    import torch
    from components import rotation
    from gaussian_renderer import merge_kwargs
    b=renderer.b
    pos,quat,vis=b.bank.pose(cam.timestamp)
    j=b.bank.index[4]
    assert not bool(vis[j]) and b.handoff is None
    # All arrays in this routine are read-only derivations of the native checkpoint.
    p=b.render(cam,aux=False)
    off=b.render(cam,aux=True,shadow_override=False)
    s,d=b.states(cam)
    merged=merge_kwargs(s,d)
    n=len(s["means3D"])
    scale=b.scale
    local=(s["means3D"]-pos[j])@rotation(quat[j])/scale
    hd=b.bank.half_dims[j]/scale
    bottom=local[:,2]+hd[2]
    foot=(local[:,:2].abs()<hd[:2]+.15).all(dim=-1)
    inside=foot & (bottom>.12) & (bottom<2*hd[2]+.15)
    ground=foot & (bottom>-.45) & (bottom<=.12)
    shell=(local[:,:2].abs()<hd[:2]+.60).all(dim=-1) & (bottom>.06) & (bottom<2*hd[2]+.40)
    vicinity=(local[:,0].abs()<8.) & (local[:,1].abs()<5.)
    elevated=vicinity & (bottom>.18) & (bottom<2.4)
    deck=vicinity & (bottom.abs()<=.18)
    broad=(s["scales"].amax(dim=1)/scale>.3)
    receivers=torch.zeros_like(foot)
    receivers[b.receivers]=True
    buckets=dict(body=inside,foot_ground=ground,shell=shell,large=broad,
                 receiver=receivers,under=foot & (bottom<=-.45),
                 above=foot & (bottom>=2*hd[2]+.15),road_near=foot & (bottom.abs()<.15),
                 elevated=elevated,deck=deck,below=vicinity & (bottom<-.18))
    features=merged["features"].clone()
    fields=list(buckets)
    features[:,:len(fields)]=0
    for k,name in enumerate(fields):
        features[:n,k]=buckets[name].float()
    rgb,f,z,alpha,*_=b._pass(cam,dict(merged,features=features))
    assert torch.equal(p["raw_rgb"],rgb) and torch.equal(alpha,p["alpha"])
    env=p["env_rgb"]
    def to_bgr(t):
        return renderer.standard.rgb(t)[:,:,::-1].copy()
    def crop(a,mode=cv2.INTER_LINEAR):
        xx=((renderer.x+.5)*480/W-.5).astype("float32")
        yy=(((renderer.y+.5)*2+38)*320/555-.5).astype("float32")
        return cv2.remap(a,xx,yy,mode)
    def weight(t):return crop(t.detach().cpu().numpy())
    def cut(remove):
        mask=merged["mask"].clone()
        mask[:n]=mask[:n]&~remove
        im,_,dz,a,*_=b._pass(cam,dict(merged,mask=mask))
        z=dz[0]/a[0].clamp_min(1e-6)/scale
        return crop(to_bgr(im+(1-a)*env)),weight(a[0]),weight(z)
    layers=dict(alpha=weight(p["alpha"][0]),static=weight(p["feature"][4]),
                off=crop(to_bgr(off["render"])),static_off=crop(to_bgr(off["render_s"])),
                dynamic_alpha=weight(off["dynamic_alpha"][0]),depth_std=weight(p["depth_variance"][0].sqrt()/scale))
    assert torch.isfinite(p["depth"]).all()
    assert float(p["feature"][4+list(renderer.tags).index(4)].abs().max())==0.
    for k,name in enumerate(fields):
        layers[name]=weight(f[k])
    layers["cut"],layers["cut_alpha"],layers["cut_depth"]=cut(inside)
    layers["shell_cut"],layers["shell_alpha"],layers["shell_depth"]=cut(shell)
    layers["high_cut"],layers["high_alpha"],layers["high_depth"]=cut(elevated)
    meta=dict(static_count=int(n),removed_body=int(inside.sum()),removed_shell=int(shell.sum()),
              half_dimensions_m=hd.detach().cpu().tolist(),caster_enabled=bool(vis[j]),
              shadow_strength=float(b.shadow.strength[j]),a3_visible_mass=0.)
    return layers,meta


def launch(logs,inputs):
    # Queue behind existing work without loading CUDA. Re-check GPU identity and occupancy
    # under the lock. A non-cooperating process never causes us to launch into a busy GPU.
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==BOOT
    assert len(os.sched_getaffinity(0))<=2
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0"
    with LOCK.open("r") as lease, tempfile.TemporaryDirectory(dir=OUT) as stage:
        print("queued",os.getpid(),time.ctime(),flush=True)
        while True:
            fcntl.flock(lease,fcntl.LOCK_EX)
            card=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],text=True).strip()
            assert card.split(",")[0]==UUID
            jobs=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
            if not jobs and int(card.split(",")[-1])>24000:
                break
            fcntl.flock(lease,fcntl.LOCK_UN)
            time.sleep(3)
        import torch
        torch.set_num_threads(2)
        sys.path.insert(0,str(LOOP))
        import native_worker as native
        class Probe(native.Renderer):
            def render(self,cam):
                result=super().render(cam)
                if self.allowed is not None:self.targets.append((cam,result[:3]))
                return result
        tmp=Path(stage)
        (tmp/"cache").symlink_to(LOOP/"cache",target_is_directory=True)
        native.HERE=tmp
        t0=time.monotonic()
        print("lease",card,time.ctime(),flush=True)
        renderer=Probe(tmp)
        print("ready",renderer.b.scale,renderer.tags.tolist(),flush=True)
        rows=[]
        def replay(s,deleted):
            req=request(logs,s,deleted,tmp/"frame.npy")
            renderer.targets=[]
            info=renderer.apply(req)
            assert len(renderer.targets)==3
            if deleted:
                assert all(v["controlled_pixels"]["4"]==0 for v in info["views"])
            else:
                assert all(a["native_rgb_sha"]==b["native_rgb_sha"] for a,b in zip(info["views"],s["vision"]["views"]))
            img=np.load(tmp/"frame.npy")
            return img,info,req
        with torch.no_grad():
            # Prioritize the requested holdout outputs. Diagnostics run on the same poses.
            for case in ("brake","yield","recam"):
                dest=OUT/"holdout"/case
                dest.mkdir(exist_ok=True,parents=True)
                for s in inputs[case]:
                    raw=s["raw"]
                    positive,_,_=replay(s,False)
                    assert rgbsha(positive)==s["rgb_sha"],(case,raw)
                    absent,info,req=replay(s,True)
                    assert not np.array_equal(positive,absent)
                    if case=="recam":
                        old=cv2.imread(str(VISUAL/f"recam/{raw:03d}_absent.png"))
                        assert np.array_equal(absent,old),raw
                    out=dest/f"{raw:03d}_absent.png"
                    if out.exists():
                        assert np.array_equal(cv2.imread(str(out)),absent)
                    else:
                        assert cv2.imwrite(str(out),absent,[cv2.IMWRITE_PNG_COMPRESSION,2])
                    rec=dict(case=case,raw=raw,file_sha=sha(out),absent_rgb_sha=rgbsha(absent),
                             present_rgb_sha=s["rgb_sha"],positive_reproduced=True,
                             a3_pixels_after=[v["controlled_pixels"]["4"] for v in info["views"]])
                    rows.append(rec)
                    if raw%10==0:print(case,raw,"captured",round(time.monotonic()-t0,2),flush=True)
                write(dest/"done.json",dict(images=50,records=rows[-50:]))
            for case in CASES:
                dest=OUT/"layers"/case
                dest.mkdir(exist_ok=True,parents=True)
                for s in inputs[case]:
                    raw=s["raw"]
                    absent,info,req=replay(s,True)
                    old=cv2.imread(str(OUT/f"holdout/{case}/{raw:03d}_absent.png"))
                    assert np.array_equal(absent,old)
                    cp,target=renderer.targets[K]
                    source=renderer.src[(raw,K)]
                    with np.load(LOOP/f"cache/{raw:03d}.npz") as cache:
                        k,t,prior=(cache[f"{name}{K}"] for name in ("K","T","rgb"))
                    out,pack=summarize_transfer(source,target,req["motions"],np.array(req["delta"]),k,t,prior)
                    assert np.array_equal(out,absent[:,2*W:])
                    extra,meta=diagnostics(renderer,cp)
                    np.savez(dest/f"{raw:03d}.npz",**pack,**extra)
                    rec=next(v for v in rows if v["case"]==case and v["raw"]==raw)
                    rec.update(meta,transfer_matches=True,layer_sha=sha(dest/f"{raw:03d}.npz"))
                    if raw%10==0:print(case,raw,"layers",round(time.monotonic()-t0,2),flush=True)
            torch.cuda.synchronize()
            receipt=dict(records=rows,step=35000,checkpoint_sha=native.SHA,gpu=UUID,
                         boot=BOOT,seconds=time.monotonic()-t0,source_views=len(renderer.src),
                         base_render_calls=renderer.calls,peak_reserved=int(torch.cuda.max_memory_reserved()),
                         train_updates=0,code={p.name:sha(p) for p in [Path(__file__),LOOP/"native_worker.py",
                              LOOP/"online.py",native.S/"code/rendering.py",native.S/"code/components.py"]})
            write(OUT/"capture.json",receipt)
            print("complete",len(rows),round(receipt["seconds"],2),receipt["peak_reserved"],flush=True)


if __name__=="__main__":
    logs,inputs=verify_inputs()
    print("verified",sum(len(v) for v in inputs.values()),"positive pose inputs",flush=True)
    if sys.argv[1:]==["--gpu"]:
        launch(logs,inputs)
    else:
        assert sys.argv[1:]==["--check"]
