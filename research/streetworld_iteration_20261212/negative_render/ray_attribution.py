"""CPU audit of the S1 static branch using localized Gaussian support and ordered alpha."""
from static_source import *
from analysis_road import gray,mae,extend,project,FULL
import runpy
import argparse
SH=runpy.run_path(str(S/"engine/utils/sh_utils.py"))["eval_sh"]


def prepare(d,T,K,uv,calibrated):
    world=d["world"]
    xyz=(world-T[:3,3])@T[:3,:3]
    k=np.flatnonzero((xyz[:,2]>.2)&(d["opacity"]>=1/255.))
    p=xyz[k]
    z=p[:,2]
    ratio=p[:,:2]/z[:,None]
    f=K.diagonal()[:2]
    center=ratio*f+K[:2,2]-.5
    radial=np.max(d["sigma"][k],axis=-1)/z*max(f)*7.+20
    box=((center+radial[:,None]>=uv.min(0))&(center-radial[:,None]<=uv.max(0))).all(axis=1)
    k=k[box]
    center,z,ratio=center[box],z[box],ratio[box]
    R=d["norm"][:3,:3]/np.linalg.norm(d["norm"][:3,0])
    q=d["quats"][k]
    U=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()*d["sigma"][k,None,:]
    A=(T[:3,:3].T@R.T)@U
    half=np.array([240.,160.])
    tan=half/f if calibrated else np.full(2,np.tan(-.5))
    lim=1.3*tan
    ratio=np.minimum(lim,np.maximum(-lim,ratio))
    J=(A[:,:2]-ratio[:,:,None]*A[:,2:])*((half/tan)/z[:,None])[:,:,None]
    cov=J@J.transpose(0,2,1)+np.eye(2)*.3
    aa=cov[:,0,0]
    bb=cov[:,0,1]
    cc=cov[:,1,1]
    det=aa*cc-bb**2
    tr=.5*(aa+cc)
    radius=np.ceil(3*np.sqrt(tr+np.sqrt(np.maximum(tr*tr-det,.1))))
    prec=np.column_stack((cc,-bb,aa))/det[:,None]
    tl=np.maximum(np.trunc((center-radius[:,None])/16),0)
    br=np.trunc((center+radius[:,None]+15)/16)
    select=np.flatnonzero(((uv.max(0)//16>=tl)&(uv.min(0)//16<br)).all(axis=1))
    i=select[np.argsort(z[select],kind="stable")]
    k=k[i]
    direction=(world[k]-T[:3,3])@R.T
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    colors=[]
    for degree in (3,0,1,2):
        colors.append(np.maximum(SH(degree,d["coeffs"][k],direction)+.5,0)[:,::-1])
    return dict(k=k,center=center[i],prec=prec[i],top=tl[i],bot=br[i],z=z[i],
                o=d["opacity"][k],rgb=np.hstack(colors))


def render(state,uv,omit=None):
    out=np.zeros((len(uv),state["rgb"].shape[1]))
    alpha=np.zeros(len(uv))
    mass=np.zeros(len(state["k"]))
    tiles,j=np.unique(uv//16,axis=0,return_inverse=True)
    for t,tile in enumerate(tiles):
        sel=(state["top"]<=tile).all(axis=1)&(state["bot"]>tile).all(axis=1)
        if omit is not None:sel&=~omit
        idx=np.flatnonzero(sel)
        if not len(idx):continue
        a,b,c=state["prec"][idx].T
        x0,y0=state["center"][idx].T
        points=np.flatnonzero(j==t)
        for start in range(0,len(points),48):
            points_ij=points[start:start+48]
            x,y=uv[points_ij].T
            dx,dy=x[:,None]-x0,y[:,None]-y0
            power=-.5*(a*dx*dx+2*b*dx*dy+c*dy*dy)
            q=np.minimum(.99,state["o"][idx]*np.exp(power))
            q[q<1./255.]=0
            tail=np.cumprod(1.-q,axis=1)
            vis=q.copy()
            vis[:,1:]*=tail[:,:-1]
            vis[tail<1.e-4]=0.
            alpha[points_ij]=vis.sum(axis=1)
            out[points_ij]=vis@state["rgb"][idx]
            mass[idx]+=vis.sum(axis=0)
    return out,alpha,mass


def weighted(p,w,qs=(.1,.5,.9)):
    k=np.argsort(p)
    return np.interp(qs,np.cumsum(w[k])/w.sum(),p[k]).round(6).tolist()


def pixels(raw,case,atlas,logs):
    s=read(LOOP/f"r2/cases/{case}.json")["states"][raw-70]
    assert s["raw"]==raw
    r=extend(project(case,s,logs[raw][0],atlas),atlas)
    img=VISUAL/f"{case}/{raw:03d}_absent.png"
    if not img.exists():img=OUT/f"holdout/{case}/{raw:03d}_absent.png"
    bgr=cv2.imread(str(img))[:,-W:]
    core=gray(bgr)[r["y"],r["x"]]<40
    assert core.sum()>0
    x,y=r["x"][core],r["y"][core]
    px=(x+.5)*480/W-.5
    py=((y+.5)*2+38)*320/555-.5
    i,j=np.floor(px).astype(int),np.floor(py).astype(int)
    native=np.vstack([np.column_stack((i+a,j+b)) for a in (0,1) for b in (0,1)])
    uv=np.unique(native,axis=0)
    return r,bgr[y,x],uv,(y,x),px.astype("float32")[:,None],py.astype("float32")[:,None]


def probe(d,atlas,logs,case,raw):
    r,bgr,uv,xy,px,py=pixels(raw,case,atlas,logs)
    K=np.asarray(next(x for x in SOURCE if x["raw"]==raw and x["camera"]=="CAM_FRONT_RIGHT")["K"])
    rec=dict(case=case,raw=raw,n=len(px),native_neighbours=len(uv))
    images={}
    for cal in (False,True):
        p=prepare(d,r["T"],K,uv,cal)
        color,a,mass=render(p,uv)
        assert a.min()>=0 and a.max()<=1.00001
        w=mass/mass.sum()
        center=d["world"][p["k"]]
        h=center[:,2]-sample(atlas["height"],center)
        distances=np.linalg.norm(center[:,:2]-(pose(logs[raw][1][4])[:2,3]-logs[raw][0][:2]),axis=1)
        sigma=d["sigma"][p["k"]].max(axis=-1)
        peak=np.argsort(-w)
        row=dict(n=len(w),alpha=float(a.mean()),x=weighted(center[:,0],w),y=weighted(center[:,1],w),
              height=weighted(h,w),sigma=weighted(sigma,w),optical_z=weighted(p["z"],w),
              distance_source_a3=weighted(distances,w),top100_mass=float(w[peak[:100]].sum()),
              rows_50pct=int(np.searchsorted(np.cumsum(w[peak]),.5)+1),
              mass_under_road_15cm=float(w[h<-.15].sum()),mass_within_15cm=float(w[abs(h)<=.15].sum()),
              mass_above_road_15cm=float(w[h>.15].sum()),mass_above_road_50cm=float(w[h>.50].sum()),
              top_rows=d["row"][p["k"][peak[:10]]].tolist())
        # Reproduce the display crop exactly. Color is quantized before resampling.
        def crop(values):
            image=np.zeros((320,480)+values.shape[1:],values.dtype)
            image[uv[:,1],uv[:,0]]=values
            return cv2.remap(image,px,py,cv2.INTER_LINEAR)[:,0]
        if not cal:images["alpha"]=crop(a)
        arr=[]
        for degree,rgb in zip((3,0,1,2),np.hsplit(color,4)):
            out=crop(np.rint(rgb*255).clip(0,255).astype("uint8"))
            row[f"luma_sh{degree}"]=float(gray(out).mean())
            row[f"dark40_sh{degree}"]=float((gray(out)<40).mean())
            if degree==3:
                row["mae_vs_visible"]=float(mae(out,bgr).mean())
                arr.append(out)
        mode="calibrated" if cal else "native"
        rec[mode]=row
        images[mode]=arr[0]
    dest=OUT/"rays";dest.mkdir(exist_ok=True)
    np.savez(dest/f"{case}_{raw}.npz",x=xy[1],y=xy[0],**images)
    print(case,raw,rec["native"],rec["calibrated"]["luma_sh3"],flush=True)
    return rec


def compare():
    records=read(OUT/"ray_stats.json")
    for row in records:
        raw=row["raw"]
        case=row["case"]
        with np.load(OUT/f"rays/{case}_{raw}.npz") as p,np.load(OUT/f"layers/{case}/{raw:03d}.npz") as l:
            xyz=(p["y"],p["x"])
            gt=l["static_off"][xyz]
            high=p["alpha"]>.99
            row["gpu"]=dict(mae=float(mae(p["native"],gt).mean()),luma=float(gray(gt).mean()),
                 high_alpha_n=int(high.sum()),high_alpha_mae=float(mae(p["native"][high],gt[high]).mean()),
                 calibrated_mae=float(mae(p["calibrated"],gt).mean()),p90=float(np.quantile(mae(p["native"],gt),.9)))
    write(OUT/"ray_check.json",records)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--compare",action="store_true")
    args=ap.parse_args()
    if args.compare:
        compare()
    else:
        with np.load(STATIC) as f:d=dict(f)
        with np.load(FULL) as f:atlas=dict(f)
        logs=physical_data()
        rows=[probe(d,atlas,logs,"recam",raw) for raw in (101,125,150)]
        write(OUT/"ray_stats.json",rows)
