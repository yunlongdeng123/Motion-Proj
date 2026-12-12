"""CPU-only forensic and counterfactual checks on the right camera, scene-065."""
from visible_road import *
import argparse
from collections import defaultdict


def gray(bgr):
    if bgr.ndim==2:return cv2.cvtColor(bgr[:,None],cv2.COLOR_BGR2GRAY)[:,0]
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)


def mae(a,b):
    return np.abs(a.astype("float32")-b.astype("float32")).mean(axis=-1)


def blend(a,b,w):
    return np.rint((1-w[:,None])*a+w[:,None]*b).clip(0,255).astype("uint8")


def correction(x,layer,r):
    """Use known deleted ownership and target geometry. No evaluation pixels or dark threshold."""
    safe=(layer["tag"]==0)&(layer["dynamic_alpha"]<.02)&(layer["w"]<.5)&r["inside"]
    # Preserve explicit shadow changes from other actors, regardless of which car was removed.
    safe&=mae(layer["native"],layer["off"])<3.
    difference=abs(layer["z"]-r["d"])>(.2+.035*r["d"])
    suspect=difference|(layer["elevated"]>.2)|(layer["alpha"]<.7)
    q=safe&suspect
    measured=q&(r["measured"]>.5)
    visible=q&(r["supported"]>.5)
    # The optional extension uses a locally uniform road patch and fades to zero
    # half a metre from direct support.
    floor=np.min(r["color"],axis=1)
    ceiling=np.max(r["color"],axis=1)
    near=(r["dispersion"]<8)&(ceiling<140)&(floor>60)
    shoulder=np.where(near,np.clip((.50-r["gap"])/.30,0.,1.),0.)
    broader=q*np.where(r["supported"]>.5,1.,shoulder)
    # CPU ray audit: most dark pixels were close to the road, so V1 misses dark
    # ground materials. V2 changes only road-like, unshadowed S1 pixels that disagree
    # with the historical reference. The intensity threshold for evaluation is unused.
    # Strict primary branch. Keep all partially visible non-target actors plus a
    # two-pixel guard band, explicit darkening, any transferred pixel and support holes.
    road=safe&~layer["protected"]&(layer["w"]==0)&(mae(layer["native"],layer["off"])==0)
    road&=(abs(layer["z"]-r["d"])<(.50+.14*r["d"]))&(layer["alpha"]>.7)
    delta=mae(x,r["color"])
    response=np.clip((delta-np.maximum(12.,2*r["dispersion"]))/18.,0.,1.)
    response=response*response*(3.-2.*response)
    conservative=road*response*(r["supported"]>=.99999)
    extension=road*response*np.where(r["supported"]>.5,1.,shoulder)
    weight={k:np.asarray(w,dtype="float32") for k,w in dict(
        direct=measured,visible=visible,broader=broader,without_depth=safe&(r["supported"]>.5),
        observed_v2=conservative,extended_v2=extension).items()}
    return {k:blend(x,r["color"],w) for k,w in weight.items()},weight


def project_points(pts,T,K):
    p=(pts-T[:3,3])@T[:3,:3]@K.T
    x,y=np.rint(p[:,:2]/p[:,2:].clip(.1)).astype(int).T
    q=(x>=0)&(x<W)&(y>=0)&(y<H)&(p[:,2]>.2)
    return q,y.clip(0,H-1),x.clip(0,W-1)


def truth(r,raw,ref):
    # Same-time visible static returns in the actual logged camera, reprojected into
    # the alternative camera. The candidate has already been frozen before this lookup.
    select=ref["frame"]==raw
    points=ref["xyz"][select]
    rgb=ref["color"][select]
    q,y,x=project_points(points,r["T"],r["K"])
    inverse=np.full((H,W),-1,dtype=int)
    inverse[r["y"],r["x"]]=np.arange(len(r["x"]))
    j=inverse[y,x]
    q&=(j>=0)&(np.linalg.norm(r["p"][j,:2]-points[:,:2],axis=-1)<.22)
    q&=r["eval"][j]
    # One comparison per target pixel and timestamp, even with multiple LiDAR returns.
    idx,inv=np.unique(j[q],return_inverse=True)
    sums=np.zeros((len(idx),3))
    np.add.at(sums,inv,rgb[q])
    return idx,sums/np.bincount(inv)[:,None]


def match(prev,cur):
    q,y,x=project_points(prev["p"],cur["T"],cur["K"])
    inverse=np.full((H,W),-1,dtype=int)
    inverse[cur["y"],cur["x"]]=np.arange(len(cur["x"]))
    j=inverse[y,x]
    q&=(j>=0)&(np.linalg.norm(prev["p"][:,:2]-cur["p"][j,:2],axis=-1)<.18)
    q&=prev["eval"]&cur["eval"][j]
    return np.flatnonzero(q),j[q]


def read_layers(case,raw,r):
    with np.load(OUT/f"layers/{case}/{raw:03d}.npz") as pack:
        key=(r["y"],r["x"])
        layer={k:pack[k][key] for k in pack.files if k not in ("src_native","src_tag","src_z")}
        u,v=layer["u"][:,None],layer["v"][:,None]
        cross=cv2.remap((pack["src_tag"]==4).astype("float32"),u,v,cv2.INTER_LINEAR)[:,0]
        layer["source4"]=cross
        positive=cv2.imread(str(VISUAL/f"{case}/{raw:03d}_id.png"),0)[:,-W:]
        keep=((positive!=0)&(positive!=4))|(pack["tag"]!=0)|(pack["dynamic_alpha"]>0)
        layer["protected"]=cv2.dilate(keep.astype("uint8"),np.ones((5,5),"uint8"))[key]>0
    assert np.isfinite(np.column_stack(list(layer.values()))).all()
    return layer


def preview(case,raw,r,layer,allpix,methods,done):
    if raw not in (101,125,150):return
    if case!="recam" and raw!=125:return
    key=(r["y"],r["x"])
    def fill(im,data):
        out=im.copy()
        out[key]=data
        return out
    rgb=cv2.imread(str(LOOP/f"r2/frames/{case}/raw{raw:03d}.png"))[:,-W:]
    with np.load(OUT/f"layers/{case}/{raw:03d}.npz") as pack:
        stack=[rgb,allpix[:,-W:],pack["native"],pack["off"],pack["cut"],pack["high_cut"]]
        stack.extend([fill(allpix[:,-W:],methods[k]) for k in ("observed_v2","extended_v2")])
        pts=np.zeros_like(rgb)
        pts[key]=np.column_stack((r["supported"]*240,r["measured"]*220,layer["w"]*240)).astype("uint8")
        stack.append(pts)
        alpha=np.zeros_like(rgb)
        alpha[key]=np.rint(np.clip(np.column_stack((layer["elevated"],layer["body"],layer["deck"])),0,1)*255).astype("uint8")
        stack.append(alpha)
        stack.append(fill(allpix[:,-W:],r["color"]))
        pred=np.zeros_like(rgb)
        pred[key]=np.rint(np.clip(np.column_stack((layer["large"],np.clip(abs(layer["z"]-r["d"])/5,0,1),
                                              layer["receiver"])),0,1)*255).astype("uint8")
        stack.append(pred)
        gallery=np.vstack([np.hstack([im[135:] for im in stack[i:i+3]]) for i in range(0,len(stack),3)])
        d=OUT/"evidence";d.mkdir(exist_ok=True)
        assert cv2.imwrite(str(d/f"{case}_{raw}.jpg"),gallery,[cv2.IMWRITE_JPEG_QUALITY,96])
        if case=="recam":
            for i,im in enumerate(stack):
                done[i].append(im[135:])


def montage(done):
    names=["A3 present","A3 removed","S1 native","No explicit shadows","No static near A3",
           "No elevated static","Observed road","With extrapolation","Evidence","Attribution","All road prior","Depth discrepancy"]
    show=[0,1,2,3,4,5,6,7]
    rows=[]
    for k in show:
        row=np.hstack(done[k])
        label=np.full((23,row.shape[1],3),[31,23,18],dtype="uint8")
        for i,raw in enumerate((101,125,150)):
            txt=names[k]+f"   {raw}" if not i else str(raw)
            cv2.putText(label,txt,(i*W+7,17),cv2.FONT_HERSHEY_SIMPLEX,.52,(239,228,209),1,cv2.LINE_AA)
        rows.extend([label,row])
    assert cv2.imwrite(str(OUT/"attribution.jpg"),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,94])


class Means:
    def __init__(self):
        self.count=defaultdict(int)
        self.value=defaultdict(lambda:defaultdict(float))

    def update(self,key,series,mask):
        n=int(mask.sum())
        if not n:return
        self.count[key]+=n
        for name,data in series.items():
            self.value[key][name]+=float(np.asarray(data)[mask].sum(dtype=float))

    def result(self):
        return {k:dict(n=self.count[k],**{m:round(s/self.count[k],7) for m,s in vals.items()})
                for k,vals in self.value.items()}


def analyze(case,atlas,ref,inputs,logs,done,dry):
    summary=Means()
    sequence=[]
    previous=None
    for s in inputs:
        raw=s["raw"]
        r=extend(project(case,s,logs[raw][0],atlas),atlas)
        key=(r["y"],r["x"])
        original=VISUAL/f"{case}/{raw:03d}_absent.png" if dry else OUT/f"holdout/{case}/{raw:03d}_absent.png"
        allpix=cv2.imread(str(original))
        x=allpix[:,-W:][key]
        if dry:
            # CPU-only preflight of evidence, matching and gates. Do not serialize synthetic scores.
            layer={k:np.zeros(len(x),"float32") for k in ("w","tag","dynamic_alpha","elevated","alpha","z",
                    "source4","body","receiver","deck","shell","below","large","foot_ground","depth_std")}
            layer.update({k:x for k in ("native","off","static_off","prior","cut","shell_cut","high_cut")})
            layer["protected"]=np.zeros(len(x),bool)
        else:
            layer=read_layers(case,raw,r)
            assert (layer["tag"]!=4).all()
            assert np.array_equal(blend(layer["native"],layer["prior"],layer["w"]),x)
        repaired,wt=correction(x,layer,r)
        methods=dict(recam=x,**{k:layer[k] for k in ("native","off","static_off","cut","shell_cut","high_cut")},**repaired)
        r["eval"]=(layer["tag"]==0)&(layer["dynamic_alpha"]<.02)&r["inside"]
        r["methods"]=methods
        changed={k:mae(x,img)>0 for k,img in repaired.items()}
        assert all(np.all(r["eval"][m]) for m in changed.values())
        edited=changed["observed_v2"]
        assert not np.any(edited&layer["protected"])
        assert not np.any(edited&(r["supported"]<.99999))
        assert not np.any(edited&(layer["w"]>0))
        row=dict(raw=raw,area=len(x),dark=int((gray(x)<40).sum()))
        if row["dark"]:
            m=gray(x)<40
            row.update(uv=[float(r[a][m].mean()) for a in ("x","y")],
                       ground_xyz=r["p"][m].mean(axis=0).tolist())
        if not dry:
            pred=allpix.copy()
            pred[:,-W:][key]=methods["observed_v2"]
            row.update(edited=int(edited.sum()),protected=int(layer["protected"].sum()))
            assert np.all(cv2.imread(str(VISUAL/f"{case}/{raw:03d}_id.png"),0)[:,-W:][np.any(
                allpix[:,-W:]!=pred[:,-W:],axis=-1)]==4)
            assert np.array_equal(pred[:,:2*W],allpix[:,:2*W])
            dest=OUT/f"corrected/{case}/{raw:03d}_absent.png"
            dest.parent.mkdir(exist_ok=True,parents=True)
            assert cv2.imwrite(str(dest),pred,[cv2.IMWRITE_PNG_COMPRESSION,2])
            row["corrected_sha"]=sha(dest)
            pred[:,-W:][key]=methods["extended_v2"]
            dest=OUT/f"extended/{case}/{raw:03d}_absent.png"
            dest.parent.mkdir(exist_ok=True,parents=True)
            assert cv2.imwrite(str(dest),pred,[cv2.IMWRITE_PNG_COMPRESSION,2])
            row["extended_sha"]=sha(dest)
            preview(case,raw,r,layer,allpix,methods,done)
        luminance={k:gray(v) for k,v in methods.items()}
        dep=layer["z"]
        surf=r["T"][:3,3]+(r["p"]-r["T"][:3,3])*(dep/r["d"])[:,None]
        height=surf[:,2]-sample(atlas["height"],surf)
        planes=dict(transfer_weight=layer["w"],transfer_used=layer["w"]>0,source4_overlap=(layer["source4"]>0)&(layer["w"]>0),
                    source4_weight=layer["source4"]*layer["w"],static_owner=layer["tag"]==0,
                    visible_support=r["supported"]>.5,measured_support=r["measured"]>.5,
                    z=dep,expected_z=r["d"],ray_height_m=height,depth_error_m=abs(dep-r["d"]),
                    **{k:layer[k] for k in ("alpha","dynamic_alpha","elevated","body","receiver","deck","shell",
                                             "below","large","foot_ground","depth_std")})
        if not dry:planes["static"]=layer["static"]
        effects=dict(no_transfer=mae(x,methods["native"]),no_shadow=mae(methods["native"],methods["off"]),
                     no_dynamic=mae(methods["off"],methods["static_off"]),no_body=mae(methods["native"],methods["cut"]),
                     no_shell=mae(methods["native"],methods["shell_cut"]),no_high=mae(methods["native"],methods["high_cut"]))
        masks=dict(former=np.ones(len(x),bool),dark40=luminance["recam"]<40,dark50=luminance["recam"]<50,
                   brighter=luminance["recam"]>=50)
        for name,m in masks.items():
            summary.update(f"layers_{name}",planes,m)
            summary.update(f"interventions_{name}",effects,m)
            summary.update(f"luma_{name}",luminance,m)
            if name!="brighter":
                summary.update(f"coverage_{name}",changed,m)
                summary.update(f"remaining40_{name}",{k:y<40 for k,y in luminance.items()},m)
                summary.update(f"remaining50_{name}",{k:y<50 for k,y in luminance.items()},m)
        j,t=truth(r,raw,ref)
        timeerr={k:mae(v[j],t) for k,v in methods.items()}
        summary.update("real_road_mae",timeerr,np.ones(len(j),bool))
        summary.update("real_dark_mae",timeerr,masks["dark40"][j])
        if raw%5==4:
            summary.update("s1_holdout_mae",timeerr,np.ones(len(j),bool))
            summary.update("s1_holdout_dark_mae",timeerr,masks["dark40"][j])
        for name,mask in changed.items():
            summary.update(f"real_{name}_edits_mae",timeerr,mask[j])
        row["reference_count"]=len(j)
        row["reference_mae"]={k:float(v.mean()) for k,v in timeerr.items()} if len(j) else {}
        if previous is not None:
            i,j=match(previous,r)
            err={k:mae(previous["methods"][k][i],v[j]) for k,v in methods.items()}
            summary.update("reprojected_mae",err,np.ones(len(j),bool))
        previous=r
        sequence.append(row)
    result=summary.result()
    if dry:
        print("preflight",result["coverage_dark40"],result["real_road_mae"]["n"])
        return
    d=OUT/"evidence";d.mkdir(exist_ok=True)
    write(d/f"{case}.json",sequence)
    for name in ("visible","broader","direct","without_depth","observed_v2","extended_v2"):
        diffs=np.array([r["reference_mae"][name]-r["reference_mae"]["recam"] for r in sequence if r["reference_count"]])
        result.setdefault("per_frame_reference",{})[name]=dict(frames=len(diffs),better=int((diffs<0).sum()),
            worse=int((diffs>0).sum()),delta_mean=float(diffs.mean()),delta_max=float(diffs.max()))
    result["seq_sha"]=sha(d/f"{case}.json")
    print(case,"dark",result["layers_dark40"]["n"],"road",result["real_road_mae"],flush=True)
    return result


def main(dry=False):
    with np.load(FULL) as f:atlas=dict(f)
    with np.load(OUT/"independent_returns.npz") as f:ref=dict(f)
    logs=physical_data()
    done=defaultdict(list)
    results={}
    for case in ("recam",) if dry else CASES:
        inputs=[s for s in read(LOOP/f"r2/cases/{case}.json")["states"] if 101<=s["raw"]<=150]
        assert len(inputs)==50
        results[case]=analyze(case,atlas,ref,inputs,logs,done,dry)
    if not dry:
        montage(done)
        write(OUT/"evidence.json",dict(results=results,sha={p.name:sha(p) for p in
            [OUT/"capture.json",OUT/"attribution.jpg",Path(__file__),FULL,OUT/"independent_returns.npz"]}))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--preflight",action="store_true")
    main(ap.parse_args().preflight)
