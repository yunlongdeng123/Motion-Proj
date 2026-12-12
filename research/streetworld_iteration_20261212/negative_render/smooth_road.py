"""Additional appearance-preserving fade inside the primary edit set, all source frames fixed."""
from analysis_road import *


def ramp(x):
    t=np.clip(x,0,1)
    return t*t*(3.-2.*t)


def variants(x,r,layer,atlas):
    # v2 changed the correct areas, but a hard support edge can reveal the shape
    # of the measurement mask. Fade strictly inside that edge, never modify a
    # pixel that the more conservative v2 did not change.
    opt,w=correction(x,layer,r)
    v2=opt["observed_v2"]
    allowed=(r["supported"]>=.99999)&~layer["protected"]&(layer["tag"]==0)&(layer["w"]==0)
    allowed&=(mae(layer["native"],layer["off"])==0)&r["inside"]&(layer["alpha"]>.7)
    allowed&=abs(layer["z"]-r["d"])<(.5+.14*r["d"])
    key=r["y"],r["x"]
    keep=np.zeros((H,W),"uint8")
    keep[key]=allowed
    border=cv2.distanceTransform(keep,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[key]
    d=sample(atlas["interior"],r["p"])
    field=sample(atlas["blurred"],r["p"])
    w_screen=ramp((border-.5)/8.)
    w_world=np.minimum(ramp((border-.5)/5.),ramp((d-.02)/.18))
    w_soft=ramp((border-.5)/6.)*ramp((field-.40)/.55)
    results=dict(base=x,v2=v2,screen=blend(x,v2,w_screen),world=blend(x,v2,w_world),soft=blend(x,v2,w_soft))
    for name in ("screen","world","soft"):
        changed=mae(x,results[name])>0
        assert not np.any(changed&~allowed)
        assert not np.any(changed&(mae(v2,x)==0))
    return results


def evaluate(case,atlas,logs,ref,panels):
    prev=None
    sums=Means()
    outputs=[]
    seq=read(LOOP/f"r2/cases/{case}.json")["states"]
    for i in range(101,151):
        r=extend(project(case,seq[i-70],logs[i][0],atlas),atlas)
        layer=read_layers(case,i,r)
        key=r["y"],r["x"]
        r["eval"]=(layer["tag"]==0)&(layer["dynamic_alpha"]<.02)&r["inside"]
        source=cv2.imread(str(OUT/f"holdout/{case}/{i:03d}_absent.png"))
        target=cv2.imread(str(OUT/f"corrected/{case}/{i:03d}_absent.png"))
        x=source[:,-W:][key]
        r["methods"]=methods=variants(x,r,layer,atlas)
        assert np.array_equal(methods["v2"],target[:,-W:][key])
        j,t=truth(r,i,ref)
        allpx=np.ones(len(x),bool)
        visible=np.ones(len(j),bool)
        sums.update("dark40",{k:gray(v)<40 for k,v in methods.items()},allpx)
        sums.update("dark50",{k:gray(v)<50 for k,v in methods.items()},allpx)
        e={k:mae(v[j],t) for k,v in methods.items()}
        sums.update("road_mae",e,visible)
        sums.update("dark_mae",e,gray(x)[j]<40)
        if i%5==4:sums.update("s1_heldout_mae",e,visible)
        if prev is not None:
            a,b=match(prev,r)
            sums.update("temporal",{k:mae(prev["methods"][k][a],v[b]) for k,v in methods.items()},np.ones(len(a),bool))
        prev=r
        # The primary additional branch is screen. Retain all other scores.
        candidate=source.copy()
        candidate[:,-W:][key]=methods["screen"]
        changed=np.any(source!=candidate,axis=2)
        assert not np.any(changed&np.all(source==target,axis=2))
        p=OUT/f"smooth/{case}/{i:03d}_absent.png"
        p.parent.mkdir(parents=True,exist_ok=True)
        assert cv2.imwrite(str(p),candidate,[cv2.IMWRITE_PNG_COMPRESSION,2])
        assert np.array_equal(cv2.imread(str(p)),candidate)
        outputs.append(dict(raw=i,sha=sha(p),edits=int(changed.sum()),
                            dark_before=int((gray(x)<40).sum()),dark_after=int((gray(methods["screen"])<40).sum()),
                            road_mae={k:float(v.mean()) for k,v in e.items()}))
        if case=="recam" and i in (101,125,150):
            for name,v in methods.items():
                img=source[:,-W:].copy()
                img[key]=v
                panels[name].append(img[150:])
    write(OUT/f"smooth/{case}/rows.json",outputs)
    data=sums.result()
    data["outputs"]=dict(images=len(outputs),unchanged_outside_v2=True,
                         improved_frames=sum(r["road_mae"]["base"]>r["road_mae"]["screen"] for r in outputs),
                         dark_before=sum(t["dark_before"] for t in outputs),dark_after=sum(t["dark_after"] for t in outputs),
                         edits=sum(t["edits"] for t in outputs))
    print(case,data["outputs"],data["temporal"],data["road_mae"],flush=True)
    write(OUT/f"smooth/{case}/done.json",data)
    return data


def run():
    assert read(OUT/"integrity.json")["result"]=="PASS"
    with np.load(FULL) as f:atlas=dict(f)
    atlas["interior"]=distance_transform_edt(atlas["supported"]>.5)*STEP
    atlas["blurred"]=cv2.GaussianBlur(atlas["supported"],(13,13),2.)
    with np.load(OUT/"independent_returns.npz") as f:ref=dict(f)
    logs=physical_data()
    panels=defaultdict(list)
    results={k:evaluate(k,atlas,logs,ref,panels) for k in CASES}
    rows=[]
    for key,txt in (("base","Unchanged"),("v2","Observed road"),("screen","Smoothed inside support")):
        title=np.full((23,3*W,3),[31,23,18],"uint8")
        for j,i in enumerate((101,125,150)):
            cv2.putText(title,(txt+"   " if j==0 else "")+str(i),(j*W+7,17),cv2.FONT_HERSHEY_SIMPLEX,
                        .52,(239,228,209),1,cv2.LINE_AA)
        rows.extend([title,np.hstack(panels[key])])
    assert cv2.imwrite(str(OUT/"smooth.jpg"),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,96])
    write(OUT/"smooth.json",dict(code_sha=sha(Path(__file__)),input_sha=sha(OUT/"integrity.json"),results=results))


if __name__=="__main__":
    run()
