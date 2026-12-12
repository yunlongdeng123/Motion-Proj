"""Prepare a denser historical road reference with explicit measured support bounds."""
from road_atlas import *
from capture_negative import CASES

FULL=OUT/"history_visible.npz"


def observations(lo,hi,height):
    xyz=np.stack([X0+M*STEP,Y0+N*STEP,height],axis=2).reshape(-1,3)
    for raw in range(lo,hi+1):
        # Combine front and right photos, one vote per timestamp.
        cost=np.full(len(xyz),np.inf)
        color=np.zeros((len(xyz),3),"uint8")
        for v in SOURCE:
            if v["raw"]!=raw or v["camera"] not in ("CAM_FRONT","CAM_FRONT_RIGHT"):continue
            T=np.asarray(v["T_source_world_from_camera"])
            p=(xyz-T[:3,3])@T[:3,:3]@np.array(v["K"]).T
            d=p[:,2]
            pix=(p[:,:2]/d.clip(.1)[:,None]-.5).astype("float32")
            x,y=pix.T
            ix=np.flatnonzero((x>=3)&(x<v["W"]-4)&(y>=3)&(y<v["H"]-4)&(d>=3)&(d<=50)&(d<cost))
            if not len(ix):continue
            road=(np.load(v["semantic"])==0)&(cv2.imread(v["valid"],0)>0)
            good=cv2.erode(road.astype("uint8"),np.ones((5,5),"uint8"))
            a,b=np.rint(pix[ix]).astype(int).T
            ix=ix[good[b,a]>0]
            if not len(ix):continue
            # Visibility support from a nearby static, ground-aligned laser return.
            dep=np.load(v["depth"])["depth"]
            py,px=np.where((dep>0)&(good>0))
            r=np.column_stack([px+.5,py+.5,np.ones(len(px))])
            points=(r@np.linalg.inv(v["K"]).T)*dep[py,px,None]@T[:3,:3].T+T[:3,3]
            u,w=cell(points)
            valid=(u>=0)&(u<NX-1)&(w>=0)&(w<NY-1)&(abs(points[:,2]-sample(height,points))<.07)
            if not valid.any():continue
            near=distance_transform_edt(aggregate(bins(points[valid]))==0).ravel()*STEP
            ix=ix[near[ix]<=.5]
            if not len(ix):continue
            cost[ix]=d[ix]
            img=cv2.imread(v["image"])
            for chunk in range(0,len(ix),30000):
                ids=ix[chunk:chunk+30000]
                color[ids]=cv2.remap(img,pix[ids,None],None,cv2.INTER_LINEAR)[:,0]
        if np.isfinite(cost).any():
            yield raw,color,np.isfinite(cost)


def visible():
    with np.load(ATLAS) as a:atlas=dict(a)
    first=np.zeros((NY*NX,3),float)
    count=np.zeros(NY*NX,int)
    records=[]
    for raw,rgb,mask in observations(20,100,atlas["height"]):
        first[mask]+=rgb[mask]
        count[mask]+=1
        records.append((raw,np.flatnonzero(mask),rgb[mask]))
    first/=np.maximum(count,1)[:,None]
    mass=np.zeros(NY*NX)
    avg=np.zeros((NY*NX,3))
    spread=np.zeros(NY*NX)
    for raw,idx,rgb in records:
        err=abs(first[idx]-rgb).mean(axis=-1)
        wt=np.minimum(1.,14/np.maximum(.001,err))
        mass[idx]+=wt
        avg[idx]+=wt[:,None]*rgb
        spread[idx]+=err
    avg/=np.maximum(mass,.001)[:,None]
    spread/=np.maximum(count,1)
    measured=(atlas["support"]>=3)&(atlas["distance"]<=.12)&(atlas["dispersion"]<=14)
    photos=count.reshape(NY,NX)
    scatter=spread.reshape(NY,NX)
    visible=(photos>=3)&(scatter<=14)&(atlas["distance"]<=.5)
    # Prefer original direct measured estimate where available, and supplement with
    # observed photos supported by laser data within a half metre on the same surface.
    supported=measured|visible
    rgb=np.where(measured[:,:,None],atlas["color"],avg.reshape(NY,NX,3)).astype("float32")
    distance,nn=distance_transform_edt(~supported,return_indices=True)
    sep=distance*STEP
    # A tiny nearest supported margin suppresses aliasing at the confidence boundary.
    # The optional broader interpolation is evaluated separately and marked explicitly.
    rgb=rgb[nn[0],nn[1]]
    near_scatter=np.where(measured,atlas["dispersion"],scatter)[nn[0],nn[1]]
    np.savez(FULL,color=rgb,height=atlas["height"],measured=measured.astype("float32"),
             supported=supported.astype("float32"),support=np.maximum(photos,atlas["support"]).astype("float32"),
             distance=atlas["distance"],dispersion=near_scatter.astype("float32"),gap=sep.astype("float32"),
             photo_votes=photos.astype("float32"))
    info=dict(history_sha=sha(ATLAS),source_sha=sha(Path(__file__)),visible_sha=sha(FULL),
              input_range=[20,100],fully_measured_cells=int(measured.sum()),visible_cells=int(supported.sum()),
              contributing_raw=[int(r) for r,idx,_ in records if len(idx)])
    write(OUT/"support.json",info)
    print(len(info["contributing_raw"]),int(measured.sum()),int(supported.sum()))


def reference():
    with np.load(FULL) as db:a=dict(db)
    xyz,bgr,frames=[np.concatenate(p) for p in zip(*samples(101,150))]
    keep=abs(xyz[:,2]-sample(a["height"],xyz))<.07
    xyz,bgr,frames=xyz[keep],bgr[keep],frames[keep]
    e=abs(sample(a["color"],xyz)-bgr).mean(axis=-1)
    measured=sample(a["measured"],xyz)>.5
    visible=sample(a["supported"],xyz)>.5
    gap=sample(a["gap"],xyz)
    masks=dict(direct=measured,photos=visible&~measured,adjacent=~visible&(gap<=.5),
               supported=visible,all_including_adjacent=(gap<=.5))
    report={k:dict(n=int(q.sum()),mae=float(e[q].mean()),p90=float(np.quantile(e[q],.9))) for k,q in masks.items() if q.any()}
    print(report)
    write(OUT/"visible_validation.json",report)
    np.savez(OUT/"independent_returns.npz",xyz=xyz,color=bgr,frame=frames)


def extend(r,atlas):
    for name in ("gap","measured","supported","photo_votes"):
        r[name]=sample(atlas[name],r["p"])
    u,v=cell(r["p"])
    r["inside"]=(u>=1)&(u<NX-2)&(v>=1)&(v<NY-2)&(r["d"]>3)&(r["d"]<23)
    return r


if __name__=="__main__":
    visible()
    reference()
