"""CPU-only local road references for scene-065, built from historical returns only."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
from capture_negative import OUT, JOBS, LOOP, VISUAL, W, H, pose, physical_data, read, write, sha
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt

S=JOBS/"S1_front3_vehicle_box_only_20261210"
VIEWS=Path(read(S/"config_C.json")["front3_views"])
SOURCE=read(VIEWS)
X0,Y0,STEP=2308.,1353.,.04
NX,NY=600,400
M,N=np.meshgrid(np.arange(NX,dtype=float),np.arange(NY,dtype=float))
ATLAS=OUT/"history_020_100.npz"


def samples(lo,hi):
    """Unproject valid static LiDAR returns at pixel centers. Depth source indexes by floor."""
    for v in SOURCE:
        if not lo<=v["raw"]<=hi or v["camera"] not in ("CAM_FRONT","CAM_FRONT_RIGHT"):continue
        T=np.asarray(v["T_source_world_from_camera"])
        dep=np.load(v["depth"])["depth"]
        road=(np.load(v["semantic"])==0)&(cv2.imread(v["valid"],0)>0)
        clean=cv2.erode(road.astype("uint8"),np.ones((5,5),"uint8"))
        y,x=np.where((dep>.2)&(clean>0))
        rays=np.column_stack([x+.5,y+.5,np.ones(len(x))])@np.linalg.inv(v["K"]).T
        xyz=(rays*dep[y,x,None])@T[:3,:3].T+T[:3,3]
        u,vv=cell(xyz)
        ok=(u>=0)&(u<NX-1)&(vv>=0)&(vv<NY-1)&(abs(xyz[:,2]+20.8)<.45)
        if not np.any(ok):continue
        rgb=cv2.imread(v["image"])[y[ok],x[ok]]
        yield xyz[ok],rgb,np.full(ok.sum(),v["raw"],dtype="int16")


def cell(p):
    return (p[...,0]-X0)/STEP,(p[...,1]-Y0)/STEP


def sample(grid,pts):
    u,v=cell(pts)
    u=np.array(u,dtype="float32").reshape(-1,1)
    v=np.array(v,dtype="float32").reshape(-1,1)
    # OpenCV remap accepts image dimensions below 32767.
    out=[cv2.remap(grid,u[i:i+32000],v[i:i+32000],cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)[:,0] for i in range(0,len(u),32000)]
    return np.concatenate(out,axis=0)


def design(x,y):
    x=x-2320.
    y=y-1361.
    return np.stack([x,y,x*y,x*x,y*y,np.ones_like(x)],axis=-1)


def bins(x):
    a,b=cell(x)
    return np.rint(b).astype(int)*NX+np.rint(a).astype(int)


def aggregate(idx,val=None,sigma=0.):
    g=np.bincount(idx,weights=val,minlength=NX*NY).reshape(NY,NX).astype(float)
    return gaussian_filter(g,sigma,mode="constant") if sigma else g


def ground(xyz):
    # Robust low-order road surface and a local correction smooth over 0.4 m.
    A=design(xyz[:,0],xyz[:,1])
    valid=np.ones(len(A),dtype=bool)
    for threshold in (.14,.1,.08,.07):
        c=np.linalg.lstsq(A[valid],xyz[valid,2],rcond=None)[0]
        residual=xyz[:,2]-A@c
        valid=abs(residual)<threshold
    base=design(M*STEP+X0,N*STEP+Y0)@c
    idx=bins(xyz[valid])
    norm=aggregate(idx,sigma=10)
    delta=aggregate(idx,residual[valid],sigma=10)/(norm+.003)
    return base+delta,c


def splat(xyz,bgr,frame,height):
    good=abs(xyz[:,2]-sample(height,xyz))<.07
    idx=bins(xyz[good])
    bgr=bgr[good].astype(float)
    frames=frame[good]
    nearest=distance_transform_edt(aggregate(idx)==0)*STEP
    # Cap each frame's influence in a cell to avoid duplicate cameras or returns
    # being counted as independent timestamps.
    _,inv,count=np.unique((frames.astype("int64")-20)*NY*NX+idx,return_inverse=True,return_counts=True)
    wt=1/count[inv]
    # Compute support from distinct times with a measured return within 12 cm.
    votes=np.zeros((NY,NX),"uint8")
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    for i in np.unique(frames):
        votes+=cv2.dilate((aggregate(idx[frames==i])>0).astype("uint8"),kernel)
    def colors(w):
        mass=aggregate(idx,w,2.)+1.e-12
        return np.dstack([aggregate(idx,c*w,2.)/mass for c in bgr.T])
    first=colors(wt)
    error=abs(first.reshape(-1,3)[idx]-bgr).mean(axis=-1)
    robust=wt*np.minimum(1.,18./np.maximum(.01,error))
    rgb=colors(robust)
    dispersion=aggregate(idx,error*wt,2.)/(aggregate(idx,wt,2.)+1.e-12)
    return dict(color=rgb.astype("float32"),support=votes,distance=nearest.astype("float32"),
                dispersion=dispersion.astype("float32")),good


def project(case,s,offset,atlas):
    k=s["raw"]
    with np.load(LOOP/f"cache/{k:03d}.npz") as c:
        K=c["K2"]
        T=pose(s["ego"])@np.linalg.inv(pose(s["ref_ego"]))@c["T2"]
    T[:3,3]-=offset
    owners=cv2.imread(str(VISUAL/f"{case}/{k:03d}_id.png"),0)[:,-W:]
    y,x=np.where(owners==4)
    ray=np.column_stack([x,y,np.ones_like(x)])@np.linalg.inv(K).T@T[:3,:3].T
    assert np.all(ray[:,2]<0)
    z=-20.8
    for _ in range(5):
        d=(z-T[2,3])/ray[:,2]
        p=T[:3,3]+d[:,None]*ray
        z=sample(atlas["height"],p)
    u,v=cell(p)
    valid=(u>=1)&(u<NX-2)&(v>=1)&(v<NY-2)&(abs(z-p[:,2])<.015)&(d>3)&(d<23)
    r={k:sample(atlas[k],p) for k in ("color","support","distance","dispersion")}
    r.update(x=x,y=y,p=p,d=d,T=T,K=K)
    r["valid"]=valid&(r["support"]>=3)&(r["dispersion"]<=14.)&(r["distance"]<=.12)
    return r


def history():
    xyz,bgr,frames=[np.concatenate(p) for p in zip(*samples(20,100))]
    height,poly=ground(xyz)
    layers,used=splat(xyz,bgr,frames,height)
    np.savez(ATLAS,height=height,poly=poly,**layers)
    note=dict(source_view_sha=sha(VIEWS),file_sha=sha(ATLAS),code_sha=sha(Path(__file__)),
              input_window=[20,100],distinct_raw=int(np.unique(frames[used]).size),
              references=["CAM_FRONT","CAM_FRONT_RIGHT"],semantic_road=0,erosion_px=2,
              origin_m=[X0,Y0],step_m=STEP,grid=[NX,NY],samples=len(xyz),used=int(used.sum()),
              poly=poly.tolist(),height_fit_abs_quantile_m=np.quantile(abs(xyz[used,2]-
                sample(height,xyz[used])),[.5,.9,.99]).tolist())
    write(OUT/"history.json",note)
    print(note)


def test_ground():
    """Visible, static, measured road in unmodified original cameras. Never used for repair."""
    with np.load(ATLAS) as z:atlas=dict(z)
    xyz,bgr,frames=[np.concatenate(p) for p in zip(*samples(101,150))]
    dz=abs(xyz[:,2]-sample(atlas["height"],xyz))
    q=(dz<.07)&(sample(atlas["support"],xyz)>=3)&(sample(atlas["dispersion"],xyz)<=14.)&(
        sample(atlas["distance"],xyz)<=.12)
    err=abs(sample(atlas["color"],xyz[q])-bgr[q].astype(float)).mean(axis=-1)
    summary=dict(reference="separate raw101..150 measured visible road observations",
                 measured=len(xyz),usable=int(q.sum()),distinct_raw=int(np.unique(frames[q]).size),
                 all_height_abs_quantile_m=np.quantile(dz,[.5,.9,.99]).tolist(),
                 color_abs_quantile=np.quantile(err,[.5,.9,.99]).tolist(),
                 mean_rgb_mae=float(err.mean()),history_file_sha=sha(ATLAS))
    np.savez(OUT/"validation_101_150.npz",xyz=xyz[q],color=bgr[q],frame=frames[q])
    write(OUT/"validation.json",summary)
    print(summary)


if __name__=="__main__":
    history()
    test_ground()
