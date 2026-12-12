"""Offline sensitivity only. Add ten logged observations, then score the disjoint suffix."""
from smooth_road import *
from scipy.ndimage import distance_transform_edt


def augment(atlas):
    xyz,bgr,frames=[np.concatenate(p) for p in zip(*samples(101,110))]
    # Keep the old height exactly, and fill only cells lacking multi-view support.
    layer,used=splat(xyz,bgr,frames,atlas["height"])
    direct=(layer["support"]>=3)&(layer["distance"]<=.12)&(layer["dispersion"]<=14)
    hits=np.zeros(NX*NY,int)
    sums=np.zeros((NX*NY,3))
    rows=[]
    for raw,rgb,mask in observations(101,110,atlas["height"]):
        assert 101<=raw<=110
        sums[mask]+=rgb[mask]
        hits[mask]+=1
        rows.append((mask,rgb))
    sums/=np.maximum(1,hits)[:,None]
    err=np.zeros_like(hits,float)
    for mask,rgb in rows:
        err[mask]+=mae(sums[mask],rgb[mask])
    sigma=(err/np.maximum(1,hits)).reshape(NY,NX)
    photos=(hits.reshape(NY,NX)>=3)&(sigma<=14)&(layer["distance"]<=.50)
    supplement=direct|photos
    valid=atlas["supported"]>.5
    extra=supplement&~valid
    color=np.where(direct[:,:,None],layer["color"],sums.reshape(NY,NX,3))
    atlas["color"][extra]=color[extra]
    atlas["dispersion"][extra]=np.where(direct,layer["dispersion"],sigma)[extra]
    atlas["supported"][extra]=1.
    assert int((atlas["supported"]>.5).sum())==int(valid.sum()+extra.sum())
    return dict(extra_cells=int(extra.sum()),kept_cells=int(valid.sum()),height_refit=False,
                contributing_raw=np.unique(frames[used]).astype(int).tolist())


def evaluate(case,atlas,logs,ref,panels):
    sums=Means()
    prev=None
    seq=read(LOOP/f"r2/cases/{case}.json")["states"]
    meta=[]
    for i in range(111,151):
        raw=seq[i-70]
        assert i==raw["raw"]
        r=extend(project(case,raw,logs[i][0],atlas),atlas)
        key=r["y"],r["x"]
        layer=read_layers(case,i,r)
        r["eval"]=(layer["tag"]==0)&(layer["dynamic_alpha"]<.02)&r["inside"]
        source=cv2.imread(str(OUT/f"holdout/{case}/{i:03d}_absent.png"))
        x=source[:,-W:][key]
        v2=cv2.imread(str(OUT/f"corrected/{case}/{i:03d}_absent.png"))[:,-W:][key]
        y=correction(x,layer,r)[0]["observed_v2"]
        allowed=(r["supported"]>=.99999)&~layer["protected"]&r["eval"]&(layer["w"]==0)
        allowed&=(mae(layer["native"],layer["off"])==0)&r["inside"]&(layer["alpha"]>.7)
        allowed&=abs(layer["z"]-r["d"])<(.5+.14*r["d"])
        keep=np.zeros((H,W),"uint8")
        keep[key]=allowed
        dist=cv2.distanceTransform(keep,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[key]
        fade=ramp((dist-.5)/5.)
        z=blend(x,y,fade)
        r["methods"]=methods=dict(base=x,v2=v2,additional=y,soft=z)
        assert not np.any((mae(x,z)>0)&~allowed)
        assert not np.any((mae(x,y)>0)&~allowed)
        visible=np.ones(len(x),bool)
        sums.update("dark40",{k:gray(v)<40 for k,v in methods.items()},visible)
        sums.update("dark50",{k:gray(v)<50 for k,v in methods.items()},visible)
        j,t=truth(r,i,ref)
        e={k:mae(v[j],t) for k,v in methods.items()}
        sums.update("road_mae",e,np.ones(len(j),bool))
        sums.update("dark_mae",e,gray(x)[j]<40)
        sums.update("dark_coverage",dict(measured=r["supported"]>=.99999,allowed=allowed),gray(x)<40)
        if i%5==4:
            sums.update("s1_holdout_mae",e,np.ones(len(j),bool))
        if prev is not None:
            a,b=match(prev,r)
            sums.update("temporal",{k:mae(prev["methods"][k][a],v[b]) for k,v in methods.items()},np.ones(len(a),bool))
        prev=r
        im=source.copy()
        im[:,-W:][key]=z
        assert np.array_equal(source[:,:832],im[:,:832])
        owner=cv2.imread(str(VISUAL/f"{case}/{i:03d}_id.png"),0)[:,832:]
        changed=np.any(im[:,832:]!=source[:,832:],axis=2)
        assert (owner[changed]==4).all()
        p=OUT/f"offline110/{case}/{i:03d}_absent.png"
        p.parent.mkdir(exist_ok=True,parents=True)
        assert cv2.imwrite(str(p),im,[cv2.IMWRITE_PNG_COMPRESSION,2])
        assert np.array_equal(cv2.imread(str(p)),im)
        meta.append(dict(raw=i,file_sha=sha(p),edited=int(changed.sum()),dark_before=int((gray(x)<40).sum()),
                         dark_after=int((gray(z)<40).sum()),mae={k:float(v.mean()) for k,v in e.items()}))
        if case=="recam" and i in (111,125,150):
            for k,v in methods.items():
                frame=source[:,-W:].copy()
                frame[key]=v
                panels[k].append(frame[145:])
    data=sums.result()
    data["check"]=dict(n=len(meta),edits=int(sum(r["edited"] for r in meta)),
                  dark_before=sum(r["dark_before"] for r in meta),dark_after=sum(r["dark_after"] for r in meta),
                  improved_frames=sum(r["mae"]["base"]>r["mae"]["soft"] for r in meta),
                  protected_edits=0,unsupported_edits=0,transferred_edits=0,nonowner_edits=0)
    write(OUT/f"offline110/{case}/rows.json",meta)
    write(OUT/f"offline110/{case}/done.json",data)
    print(case,data["check"],data["road_mae"],data["temporal"],flush=True)
    return data


def run():
    with np.load(FULL) as f:atlas=dict(f)
    with np.load(OUT/"independent_returns.npz") as f:
        valid=f["frame"]>=111
        ref={k:f[k][valid] for k in f.files}
    assert ref["frame"].min()==111 and ref["frame"].max()==150
    notes=augment(atlas)
    np.savez(OUT/"prefix110.npz",**atlas)
    panels=defaultdict(list)
    logs=physical_data()
    stats={k:evaluate(k,atlas,logs,ref,panels) for k in CASES}
    sheet=[]
    for k,txt in (("base","A3 removed"),("v2","History through 100"),
                  ("additional","History through 110"),("soft","Smoothed inside support")):
        name=np.full((23,3*W,3),[31,23,18],"uint8")
        for j,i in enumerate((111,125,150)):
            cv2.putText(name,(txt+"   " if j==0 else "")+str(i),(j*W+7,17),cv2.FONT_HERSHEY_SIMPLEX,
                        .52,(239,228,209),1,cv2.LINE_AA)
        sheet.extend([name,np.hstack(panels[k])])
    assert cv2.imwrite(str(OUT/"offline110.jpg"),np.vstack(sheet),[cv2.IMWRITE_JPEG_QUALITY,96])
    write(OUT/"offline110.json",dict(offline_only=True,logged_support=[20,110],evaluation=[111,150],
           code_sha=sha(Path(__file__)),atlas_sha=sha(OUT/"prefix110.npz"),supplement=notes,results=stats))


if __name__=="__main__":
    run()
