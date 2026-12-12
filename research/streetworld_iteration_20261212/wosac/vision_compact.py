"""Standalone output collection for any completed group from the sibling RGB simulator."""
import argparse
import json
from pathlib import Path
from compact import load,save,sha,summarize


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("names",nargs="+")
    args=p.parse_args()
    base=args.out
    src=load(Path("sources.json"))["local065"]
    details=load(base/"forensics/visual.json")
    result={}
    for arm in args.names:
        scored=base/"vision"/arm
        summary=summarize(scored,src,details)
        original=Path("../visual")/arm
        assert sha(original/"sample.json")==summary["verification"]["sampler_sha"]
        assert sha(original/"events.json")==summary["verification"]["visual_event_sha"]
        assert summary["verification"]["equal_float32"]
        result[arm]=summary
        print(arm, json.dumps({k:summary[k] for k in ("realism","minADE_m","collision_n",
              "offroad_n","ego_collision_n","ego_first_collision_s","actors_hit_new_pair")}))
    # Write last. A consumer observing this file may rely on all named branches being complete.
    tmp=base/"vision_summary.json.tmp"
    save(tmp,result)
    tmp.replace(base/"vision_summary.json")


if __name__=="__main__":
    main()
