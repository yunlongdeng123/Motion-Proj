"""Freeze the RGB policy before scoring additional counterfactual appearances."""
from score_rgb import *
import score_rgb
from rgb_visibility import Visibility


def plan():
    files=[OUT/f for f in ("candidate_rgb.py","score_rgb.py","rgb_guard.py","rgb_extra.py","rgb_visibility.py",
            "score_visibility.py","appearance_cpu.sh")]
    files.extend(VIS/f for f in ("appearance_check.py","confirm.py","holdout.py","bridge_flow.py","continuity.py","driver.py","perception.py"))
    return dict(sha={p.name:sha(p) for p in files},primary="visibility",development=["holdout","corrected"],
        checks=["smooth","offline110"],input="BGR images and frozen detector candidates only",
        negative="previous positive memory cloned for one frame, or single sustained branch",
        reference="driver.side_box and assessed IoU > .18 after outputs")


def run(stage):
    frozen=OUT/"recognition_lock.json"
    spec=plan()
    if stage=="final_dev":
        if frozen.exists():assert read(frozen)==spec
        else:write(frozen,spec)
    else:assert stage=="additional" and read(frozen)==spec
    dst=OUT/"recognition"/stage
    dst.mkdir(exist_ok=False,parents=True)
    # Reuse the identical, read-only baseline scorer; inject a new tracker
    # constructor, never touching the visual source or any stored candidate.
    original=score_rgb.new
    score_rgb.new=lambda mode: Visibility() if mode=="visibility" else original(mode)
    modes=["confirm","texture","visibility"]
    folders=spec["development" if stage=="final_dev" else "checks"]
    records={}
    start=time.monotonic()
    for batch in ("r2","r3"):
        for case in (*CASES,"native"):
            name=batch+"_"+case
            records[name]=score_rgb.evaluate(batch,case,modes,folders,dst)
            print(name,records[name]["visibility"]["A3"],flush=True)
    result=aggregate(records,modes,folders)
    write(dst/"scores.json",records)
    write(OUT/f"{stage}.json",dict(frozen_sha=sha(frozen),results=result,series_sha=sha(dst/"scores.json"),
                 seconds=time.monotonic()-start))


if __name__=="__main__":
    import sys
    run(sys.argv[1])
