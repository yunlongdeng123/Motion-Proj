"""Reopen the emitted PNGs and independently audit preservation outside the edit."""
from analysis_road import *
from capture_negative import rgbsha


def main():
    receipt=read(OUT/"capture.json")
    rows=receipt["records"]
    assert len(rows)==150 and receipt["train_updates"]==0
    assert len(set((q["case"],q["raw"]) for q in rows))==150
    with np.load(FULL) as f:atlas=dict(f)
    logs=physical_data()
    audit={}
    for case in CASES:
        seq=read(LOOP/f"r2/cases/{case}.json")["states"]
        edits=read(OUT/f"evidence/{case}.json")
        count=defaultdict(int)
        for i in range(101,151):
            src=OUT/f"holdout/{case}/{i:03d}_absent.png"
            repaired=OUT/f"corrected/{case}/{i:03d}_absent.png"
            more=OUT/f"extended/{case}/{i:03d}_absent.png"
            ref=next(r for r in rows if r["case"]==case and r["raw"]==i)
            record=edits[i-101]
            assert record["raw"]==i
            assert sha(src)==ref["file_sha"] and sha(repaired)==record["corrected_sha"] and sha(more)==record["extended_sha"]
            assert ref["a3_pixels_after"]==[0,0,0] and not ref["caster_enabled"] and ref["a3_visible_mass"]==0
            assert ref["positive_reproduced"] and ref["transfer_matches"]
            assert ref["present_rgb_sha"]==seq[i-70]["rgb_sha"]
            original=cv2.imread(str(src))
            pred=cv2.imread(str(repaired))
            assert original.shape==pred.shape==(240,1248,3)
            assert rgbsha(original)==ref["absent_rgb_sha"]
            if case=="recam":
                assert np.array_equal(original,cv2.imread(str(VISUAL/f"recam/{i:03d}_absent.png")))
            layers=OUT/f"layers/{case}/{i:03d}.npz"
            assert sha(layers)==ref["layer_sha"]
            changed=np.any(pred!=original,axis=2)
            assert not changed[:,:832].any()
            m=changed[:,832:]
            owner=cv2.imread(str(VISUAL/f"{case}/{i:03d}_id.png"),0)[:,832:]
            with np.load(layers) as z:
                guard=(z["tag"]!=0)|(z["dynamic_alpha"]>0)|((owner>0)&(owner!=4))
                # Equivalent independent rectangular maximum filter via padded shifts.
                padded=np.pad(guard,2)
                keep=np.logical_or.reduce([padded[y:y+240,x:x+416] for y in range(5) for x in range(5)])
                assert not m[keep].any()
                assert (owner[m]==4).all()
                assert (z["tag"][m]==0).all()
                assert (z["w"][m]==0).all()
                assert np.array_equal(z["native"][m],z["off"][m])
                count["protected_with_margin"]+=int(keep.sum())
            r=extend(project(case,seq[i-70],logs[i][0],atlas),atlas)
            xy=r["y"],r["x"]
            selected=m[xy]
            assert (r["supported"][selected]>=.99999).all()
            assert int(m.sum())==record["edited"]
            count["images"]+=1
            count["edited"]+=int(m.sum())
            count["unsupported_former"]+=int(np.count_nonzero(r["supported"]<.99999))
            count["unchanged"]+=int((~changed).sum())
            count["dark40_before"]+=int((gray(original[:,832:])[xy]<40).sum())
            count["dark40_after"]+=int((gray(pred[:,832:])[xy]<40).sum())
        assert count["images"]==50 and count["edited"]+count["unchanged"]==50*1248*240
        audit[case]=dict(count,protected_edits=0,unsupported_edits=0,transferred_edits=0,
                         other_cameras_edits=0,shadow_edits=0,edited_outside_deleted_owner=0)
        write(OUT/f"corrected/{case}/done.json",audit[case])
        print(case,audit[case],flush=True)
    write(OUT/"integrity.json",dict(result="PASS",cases=audit,inputs_sha={
        p.name:sha(p) for p in (Path(__file__),OUT/"capture.json",OUT/"evidence.json",FULL)}))


if __name__=="__main__":
    main()
