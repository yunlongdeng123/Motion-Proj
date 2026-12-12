"""Create the small report table from checked metrics only."""
from pathlib import Path
import json
import sys
from hashlib import sha256
import numpy as np


def main():
    base=Path(sys.argv[1]).resolve()
    assert Path.cwd() in base.parents
    preview=(len(sys.argv)>2 and sys.argv[2]=="--access")
    p=base/("access_summary.json" if preview else "assessment.json")
    data=json.loads(p.read_text())
    groups={}
    total_s=0.
    for row in data["details"]:
        scene=row["scene"]
        seed=str(row["seed"])
        group=groups.setdefault(scene,{})
        for model,metrics in row["methods"].items():
            if model!="adaptive":
                total_s+=metrics["score_elapsed_s"]
            vals=group.setdefault(model,{})
            r=metrics["sdk"]
            d=metrics["diagnostics"]
            c=metrics["events"]
            sharp=metrics["sharp"]
            vals[seed]=dict(realism=r["realism_meta_metric"],min_ade_m=r["min_ade"],ade_m=metrics["ade_m"],
                           collisions=d["n_collisions"],offroad=d["n_offroad"],eval_n=d["incidence_denominator"],
                           red_rate=r["simulated_traffic_light_violation_rate"],sdk_hit=c["all_actors_hit"],
                           sdk_new=c["actors_hit_new_pair"],sdk_n=c["all_actors_n"],obb_hit=sharp["actors_hit"],
                           obb_new=sharp["actors_new"],reproduces_adaptive_pb=metrics["serialized_same"],
                           n_changed_joint_agents=sum(metrics["changed_agents"].values()))
            if "target_1675" in metrics:
                t=metrics["target_1675"]["joint"]
                vals[seed].update(fde_1675_m=t["fde_m"],mean_abs_across_1675_m=t["mean_abs_across_m"],
                                  n_end_5m_1675=t["end_within_5m"])
                if model=="access":
                    a=metrics["target_1675"]["alternate"]
                    vals[seed].update(branch_fde_1675_m=a["fde_m"],branch_abs_across_1675_m=a["mean_abs_across_m"])
    averages={}
    for scene,group in groups.items():
        averages[scene]={}
        for m,rows in group.items():
            assert set(rows)=={"17","113"}
            metrics=["realism","min_ade_m","ade_m"]+[k for k in rows["17"] if k.endswith("_1675_m")]
            averages[scene][m]={k:float(np.mean([r[k] for r in rows.values()])) for k in metrics}
    brief=dict(overview=averages,scores=groups,sdk=data["sdk"],candidate_scores=data["candidate_scores"],
               candidate_sdk_compute_seconds=total_s, original_scores_reused=data["paired_baselines"],
               input_sha=sha256(p.read_bytes()).hexdigest())
    (base/("access_brief.json" if preview else "summary.json")).write_text(json.dumps(brief,indent=2,allow_nan=False)+"\n")
    print(json.dumps(averages,indent=2))


if __name__=="__main__":
    main()
