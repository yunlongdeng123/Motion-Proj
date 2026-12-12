"""Verify edited outputs by correcting native right-camera S1 before the unchanged transfer."""
from smooth_road import *


def replay():
    logs=physical_data()
    with np.load(FULL) as f:base=dict(f)
    with np.load(OUT/"prefix110.npz") as f:prefix=dict(f)
    reports={}
    for case in CASES:
        count=defaultdict(int)
        seq=read(LOOP/f"r2/cases/{case}.json")["states"]
        for i in range(101,151):
            with np.load(OUT/f"layers/{case}/{i:03d}.npz") as f:
                fields={k:f[k] for k in ("native","off","static_off","dynamic_alpha","z","alpha",
                                            "tag","prior","w")}
            native=fields["native"]
            src=fields["prior"]
            alpha=fields["w"][...,None]
            pos=cv2.imread(str(VISUAL/f"{case}/{i:03d}_id.png"),0)[:,-W:]
            guard=(fields["tag"]!=0)|(fields["dynamic_alpha"]>0)|((pos!=4)&(pos>0))
            guard=cv2.dilate(np.uint8(guard),np.ones((5,5),np.uint8))>0
            for name,atlas,width in (("corrected",base,0.),("smooth",base,8.),("offline110",prefix,5.)):
                if name=="offline110" and i<=110:continue
                r=extend(project(case,seq[i-70],logs[i][0],atlas),atlas)
                key=r["y"],r["x"]
                z=fields["z"][key]
                ok=(pos==4)&~guard&(fields["w"]==0)&np.all(fields["off"]==native,axis=2)
                ok&=fields["alpha"]>.7
                keep=np.zeros((H,W),"uint8")
                allowed=ok[key]&r["inside"]&(r["supported"]>=.99999)&(abs(z-r["d"])<(.50+.14*r["d"]))
                keep[key]=allowed
                # Only on native pixels which have zero dynamic contribution, no transfer
                # and no explicit shadow. Recompose the rest from original layer buffers.
                diff=np.abs(native[key].astype("float32")-r["color"]).mean(axis=1)
                t=np.clip((diff-np.maximum(12.,2*r["dispersion"]))/18.,0.,1.)
                w=(t*t*(3-2*t)*allowed).astype("float32")[:,None]
                repaired=np.rint((1-w)*native[key]+w*r["color"]).clip(0,255).astype("uint8")
                if width:
                    dist=cv2.distanceTransform(keep,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[key]
                    v=np.clip((dist-.5)/width,0.,1.)
                    v=(v*v*(3-2*v))[:,None]
                    repaired=np.rint((1-v)*native[key]+v*repaired).astype("uint8")
                change=np.any(repaired!=native[key],axis=1)
                assert allowed[change].all()
                assert np.array_equal(fields["static_off"][key][change],native[key][change])
                tmp=native.copy()
                tmp[key]=repaired
                rendered=np.rint((1-alpha)*tmp+alpha*src).astype("uint8")
                gold=cv2.imread(str(OUT/f"{name}/{case}/{i:03d}_absent.png"))[:,-W:]
                assert np.array_equal(rendered,gold),(case,i,name,int(np.count_nonzero(rendered!=gold)))
                count[name+"_frames"]+=1
                count[name+"_static_only_pixels"]+=int(change.sum())
        reports[case]=dict(count,png_rgb_difference=0,transfer_w_changed=0,dynamic_blend_edits=0)
        print(case,reports[case],flush=True)
    write(OUT/"replay.json",dict(source_sha=sha(Path(__file__)),outputs=reports))


if __name__=="__main__":
    replay()
