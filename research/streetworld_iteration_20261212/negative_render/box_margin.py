"""Audit the original right-camera vehicle hull margin on real laser-supported road."""
from visibility import *
from itertools import product
from scipy.spatial.transform import Rotation,Slerp

MBASE=JOBS/"s1_multiview_a9_20261204"
CORNERS=np.array(list(product([-1,1],repeat=3)))


def camera_box(v,frames,actor):
    def world(frame,obj):
        E=np.array(frame["T_world_from_ego"])
        R=E[:3,:3]@Rotation.from_euler("z",obj["heading_vehicle"]).as_matrix()
        return R,E[:3,:3]@obj["center_vehicle"]+E[:3,3]
    raw=v["raw"]
    f=frames[raw]
    obj=next((x for x in f["objects"] if x["track_id"]==actor),None)
    if not obj:return None
    R,c=world(f,obj)
    if raw<198:
        fut=frames[raw+1]
        nxt=next((x for x in fut["objects"] if x["track_id"]==actor),None)
        if nxt is not None:
            dt=(fut["timestamp_us"]-f["timestamp_us"])*1.e-6
            u=np.clip((v["timestamp_s"]-f["timestamp_us"]*1.e-6)/dt,0,1)
            R2,c2=world(fut,nxt)
            R=Slerp([0,1],Rotation.from_matrix(np.stack((R,R2))))([u]).as_matrix()[0]
            c=(1-u)*c+u*c2
    return R,c,np.asarray(obj["dimensions"])/2


def hulls(v,b):
    if b is None:return {}
    R,c,half=b
    K=np.array(v["K"])
    T=np.array(v["T_source_world_from_camera"])
    results={}
    for margin in (.25,.10,.05,.0):
        pc=((CORNERS*(half+margin))@R.T+c-T[:3,3])@T[:3,:3]
        pts=list(pc[pc[:,2]>.2])
        for i in range(8):
            for bit in (1,2,4):
                j=i^bit
                if j<i:continue
                p,q=pc[i],pc[j]
                if (p[2]>.2)!=(q[2]>.2):pts.append(p+(.2-p[2])/(q[2]-p[2])*(q-p))
        mask=np.zeros((320,480),"uint8")
        if len(pts)>=3:
            uv=np.asarray(pts)@K.T
            pix=(uv[:,:2]/uv[:,2:]).clip(-20000,20000)
            poly=cv2.convexHull(pix.astype("float32")).astype(int)
            cv2.fillConvexPoly(mask,poly,1)
        results[margin]=mask
    return results


def run():
    frames=read(MBASE/"data/frames.json")
    actor=next(a["track_id"] for a in read(MBASE/"evidence/actor_map.json")["actors"] if a["actor_id"]==4)
    logs=physical_data()
    with np.load(FULL) as f:atlas=dict(f)
    pts=[]
    for raw in (101,125,150):
        seq=read(LOOP/"r2/cases/recam.json")["states"][raw-70]
        r=project("recam",seq,logs[raw][0],atlas)
        g=gray(cv2.imread(str(VISUAL/f"recam/{raw:03d}_absent.png"))[:,-W:])[r["y"],r["x"]]
        pts.append(r["p"][g<40])
    points=np.concatenate(pts)
    count=defaultdict(int)
    totals=defaultdict(int)
    for v in SOURCE:
        if v["camera"]!="CAM_FRONT_RIGHT" or v["raw"]%5==4:continue
        T=np.array(v["T_source_world_from_camera"])
        p=(points-T[:3,3])@T[:3,:3]@np.array(v["K"]).T
        d=p[:,2]
        x,y=np.floor(p[:,:2]/d.clip(.1)[:,None]).astype(int).T
        ix=np.flatnonzero((d>.2)&(x>=0)&(x<480)&(y>=0)&(y<320))
        if not len(ix):continue
        key=y[ix],x[ix]
        sem=np.load(v["semantic"])[key]
        box=cv2.imread(v["instance"],0)[key]
        dep=np.load(v["depth"])["depth"][key]
        good=cv2.imread(v["valid"],0)[key]>0
        roi=good&(box==4)
        lidar=roi&(sem==0)&(dep>0)&(abs(dep-d[ix])<(.35+.01*d[ix]))
        vehicle=roi&np.isin(sem,range(13,19))
        h=hulls(v,camera_box(v,frames,actor))
        if not roi.any():continue
        assert h and (h[.25][key][roi]==1).all()
        for name,m in dict(label4_road_measured=lidar,label4_vehicle_semantic=vehicle).items():
            totals[name]+=int(m.sum())
            for margin,mask in h.items():
                count[f"{name}_outside_{margin:.2f}m"]+=int((m&(mask[key]==0)).sum())
    print(dict(totals),dict(count))
    write(OUT/"mask_sensitivity.json",dict(totals=totals,outside=count,unique_target_pixels=len(points)))


if __name__=="__main__":
    run()
