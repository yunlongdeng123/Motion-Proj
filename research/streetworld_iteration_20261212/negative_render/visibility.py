"""Forensics only. Observe where the independent road hypothesis projects in side cameras."""
from analysis_road import *


def trace(points):
    # For diagnostic projection use the training split defined in code/common.py and the
    # physical right camera mask from base_code/front3_data.py. Do not train on these values.
    fields=("in_view","road","road_free","road_box4","vehicle4","measured_road","measured_free","measured_box4")
    count={k:np.zeros(len(points),int) for k in fields}
    lum=np.zeros(len(points))
    measured=[]
    for v in SOURCE:
        raw=v["raw"]
        if v["camera"]!="CAM_FRONT_RIGHT" or raw%5==4:continue
        T=np.asarray(v["T_source_world_from_camera"])
        p=(points-T[:3,3])@T[:3,:3]@np.array(v["K"]).T
        d=p[:,2]
        x,y=np.floor(p[:,:2]/d.clip(.1)[:,None]).astype(int).T
        ix=np.flatnonzero((d>.2)&(x>=0)&(x<480)&(y>=0)&(y<320))
        if not len(ix):continue
        valid=cv2.imread(v["valid"],0)[y[ix],x[ix]]>0
        ix=ix[valid]
        key=y[ix],x[ix]
        sem=np.load(v["semantic"])[key]
        box=cv2.imread(v["instance"],0)[key]
        dep=np.load(v["depth"])["depth"][key]
        road=sem==0
        lidar=road&(dep>0)&(abs(dep-d[ix])<(.35+.01*d[ix]))
        val=gray(cv2.imread(v["image"]))[key]
        lum[ix]+=val*lidar
        for name,mask in dict(in_view=np.ones(len(ix),bool),road=road,
             road_free=road&(box==0),road_box4=road&(box==4),vehicle4=np.isin(sem,range(13,19))&(box==4),
             measured_road=lidar,measured_free=lidar&(box==0),measured_box4=lidar&(box==4)).items():
            count[name][ix]+=mask
        measured.append(raw)
    return count,lum,measured


def compare(groups,count,lum):
    out={}
    for name,mask in groups.items():
        n=int(mask.sum())
        sub={k:int(v[mask].sum()) for k,v in count.items()}
        sub.update(target=n,median_free_observations=float(np.median(count["road_free"][mask])),
             never_free=float((count["road_free"][mask]==0).mean()),
             any_measured=float((count["measured_road"][mask]>0).mean()),
             any_measured_free=float((count["measured_free"][mask]>0).mean()),
             box4_fraction_if_measured=sub["measured_box4"]/max(1,sub["measured_road"]),
             free_fraction_if_measured=sub["measured_free"]/max(1,sub["measured_road"]),
             luma_if_measured=float(lum[mask].sum()/max(1,sub["measured_road"])))
        out[name]=sub
    return out


def main():
    with np.load(FULL) as f:atlas=dict(f)
    logs=physical_data()
    seq=read(LOOP/"r2/cases/recam.json")["states"]
    sets=[]
    for i in (101,125,150):
        r=extend(project("recam",seq[i-70],logs[i][0],atlas),atlas)
        g=gray(cv2.imread(str(VISUAL/f"recam/{i:03d}_absent.png"))[:,-W:])[r["y"],r["x"]]
        sets.append((r["p"],g,r["d"],np.full(len(g),i)))
    p,g,d,t=[np.concatenate(gp) for gp in zip(*sets)]
    count,lum,frames=trace(p)
    opts=dict(dark=g<40,bright=g>=50,bright_matching_depth=(g>=50)&(d>8.5)&(d<11.5))
    for i in (101,125,150):opts[f"dark_{i}"]=(t==i)&(g<40)
    summaries=compare(opts,count,lum)
    write(OUT/"visibility.json",dict(side="CAM_FRONT_RIGHT",frames_with_in_view=len(frames),
            target="recam raw101,125,150, road-projected former ownership",results=summaries))
    print(summaries["dark"])
    print(summaries["bright_matching_depth"])


if __name__=="__main__":
    main()
