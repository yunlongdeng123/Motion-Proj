"""Audit identical prefixes, isolated deletion and sustained deletion without crossing track state."""
from candidate_rgb import OUT,VIS,HERE,read,write,sha,np,cv2,CASES
from appearance_check import Texture,Confirm,deepcopy,mats,boxes_for,assess,side_box,rgbsha,summarize
from rgb_guard import RGBGuard
from pathlib import Path
import argparse
import time


def new(mode):
    if mode=="confirm":return Confirm()
    if mode=="texture":return Texture()
    if mode.startswith("extra"):
        from rgb_extra import ExtraGuard
        return ExtraGuard(mode)
    return RGBGuard(mode)


def clean_pool(pool):
    fields={"cam","xyxy","score","class_id"}
    assert all(set(d)==fields for d in pool)
    return [dict(d,xyxy=list(d["xyxy"])) for d in pool]


def record(boxes,outputs,tr):
    # Ground-truth projection only happens here after the tracker has returned.
    scored=assess(outputs,boxes)
    sides=[d for d in scored if side_box(d)]
    return scored,dict(side=[dict(track=d["track"],iou=d["iou"],via=d["via"],score=d["score"]) for d in sides],
                       events=[d for d in getattr(tr,"audit",[]) if d["cam"]==2])


def evaluate(batch,case,modes,folders,details):
    states=read(HERE/f"{batch}/cases/{case}.json")["states"]
    pools=read(VIS/f"pool_{batch}_{case}.json")
    assert len(states)==len(pools)==81
    positive={mode:new(mode) for mode in modes}
    negatives=folders if batch=="r2" and case in CASES else ()
    all_neg={k:read(OUT/f"pred/{k}_{case}.json")["frames"] for k in negatives}
    ongoing={k:{} for k in negatives}
    pos={mode:[] for mode in modes}
    stats={m:dict(near=[],target_side=[],neg={f:dict(n=0,once=[],persistent=[],any_once=[],any_persistent=[]) for f in negatives}) for m in modes}
    log=[]
    for idx,s in enumerate(states):
        raw=s["raw"]
        image=cv2.imread(str(HERE/f"{batch}/frames/{case}/raw{raw:03d}.png"))
        assert rgbsha(image)==s["rgb_sha"]
        views=np.hsplit(image,3)
        boxes=boxes_for(s["agents"],mats(s))
        frame=dict(raw=raw,present={},absent={})
        for f in negatives:
            neg=all_neg[f]
            if str(raw) not in neg:continue
            entry=neg[str(raw)]
            p=OUT/f"{f}/{case}/{raw:03d}_absent.png"
            assert sha(p)==entry["sha"]
            im=cv2.imread(str(p))
            assert im.shape==image.shape and not np.array_equal(im,image)
            cams=np.hsplit(im,3)
            reduced=[{k:b for k,b in plane.items() if k!="A3"} for plane in boxes]
            frame["absent"][f]={}
            for m,tr in positive.items():
                if m not in ongoing[f]:ongoing[f][m]=deepcopy(tr)
                r=stats[m]["neg"][f]
                r["n"]+=1
                row={}
                for label,branch in (("once",deepcopy(tr)),("persistent",ongoing[f][m])):
                    out=branch.update(cams,clean_pool(entry["detections"]))
                    _,row[label]=record(reduced,out,branch)
                    if row[label]["side"]:r["any_"+label].append(raw)
                    if any(d["track"] is None for d in row[label]["side"]):r[label].append(raw)
                frame["absent"][f][m]=row
        for m,tr in positive.items():
            out=tr.update(views,clean_pool(pools[idx]))
            scored,trace=record(boxes,out,tr)
            pos[m].append(scored)
            frame["present"][m]=trace
            if trace["side"]:stats[m]["near"].append(raw)
            if any(d["track"]=="A3" for d in trace["side"]):stats[m]["target_side"].append(raw)
        log.append(frame)
    for mode in modes:
        stats[mode].update(summarize(pos[mode]))
        stats[mode]["missed_A3"]=[r+70 for r,row in enumerate(pos[mode]) if all(d["track"]!="A3" for d in row)]
        for f in negatives:assert stats[mode]["neg"][f]["n"]==len(all_neg[f])
    if details:write(details/f"{batch}_{case}.json",log)
    return stats


def aggregate(rows,modes,folders):
    results={}
    for mode in modes:
        seq=list(rows.values())
        summary={k:sum(r[mode][k] for r in seq) for k in ("n","A3","A9","boxes","unpaired","ambiguous_A3")}
        summary.update({k:sum(len(r[mode][k]) for r in seq) for k in ("near","target_side")})
        tests={}
        for folder in folders:
            tests[folder]={}
            for group,names in (("recam",["recam"]),("brake_yield",["brake","yield"]),("all",CASES)):
                items=[rows["r2_"+k][mode]["neg"][folder] for k in names]
                tests[folder][group]=dict(n=sum(s["n"] for s in items),**{
                     k:sum(len(s[k]) for s in items) for k in ("once","persistent","any_once","any_persistent")})
        results[mode]=dict(positive=summary,negative=tests)
        print(mode,summary,[(f,tests[f]["all"]) for f in folders],flush=True)
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--modes",nargs="+",default=["confirm","texture","strip","patch"])
    p.add_argument("--folders",nargs="+",default=["holdout","corrected"])
    args=p.parse_args()
    dst=OUT/"recognition"/args.name
    dst.mkdir(exist_ok=False,parents=True)
    start=time.time()
    rows={}
    for batch in ("r2","r3"):
        for name in (*CASES,"native"):
            key=batch+"_"+name
            rows[key]=evaluate(batch,name,args.modes,args.folders,dst)
            print(key,[(m,rows[key][m]["A3"],[len(d["once"]) for d in rows[key][m]["neg"].values()]) for m in args.modes],flush=True)
    result=aggregate(rows,args.modes,args.folders)
    if "texture" in args.modes:
        for folder,baseline in (("holdout","veto.json"),("corrected","veto_patched.json")):
            if folder not in args.folders:continue
            reference=read(VIS/baseline)["results"]
            for name,target in reference.items():
                actual=rows[name]["texture"]
                assert all(actual[k]==target[k] for k in ("n","A3","A9","boxes","unpaired","ambiguous_A3"))
                if folder in actual["neg"]:
                    assert actual["neg"][folder]["once"]==target["unpaired_once"]
                    assert actual["neg"][folder]["persistent"]==target["unpaired_continuous"]
    sources=[OUT/f for f in ("candidate_rgb.py","rgb_guard.py","score_rgb.py","appearance_cpu.sh")]
    sources.extend(VIS/f for f in ("appearance_check.py","confirm.py","holdout.py","continuity.py","bridge_flow.py","driver.py","perception.py"))
    if any(m.startswith("extra") for m in args.modes):sources.append(OUT/"rgb_extra.py")
    code={p.name:sha(p) for p in sources}
    write(dst/"scores.json",rows)
    write(OUT/f"{args.name}.json",dict(results=result,source_sha=code,score_sha=sha(dst/"scores.json"),elapsed_seconds=time.time()-start))


if __name__=="__main__":
    main()
