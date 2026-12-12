"""Check the delivered lightweight summaries. Does not require Waymo SDK or primary data."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check():
    source=read("sources.json")
    results=read("cases/metrics_summary.json")
    details=read("cases/target_summary.json")
    vision=read("cases/vision_summary.json")
    frozen=read("cases/frozen.json")
    models=frozen["policies"]
    assert frozen["external_scoring_artifacts_absent"] and frozen["selected"]=="adaptive"
    assert all(sha(f)==v for f,v in frozen["model_sha"].items())
    assert all(s["truncated_history_identical"] for s in source.values())
    assert results["first_restart_diagnostics"]["submitted_float32_unchanged"]
    assert results["direct_sdk_check"]["pb_exact"]
    assert set(results["seed_scores"])=={"17","113"} and len(vision)==4
    records=[]
    for seed,run in results["seed_scores"].items():
        assert set(run)==set(source)
        for scene,rows in run.items():
            assert list(rows)==models
            assert len({row["noise_sha"] for row in rows.values()})==1
            for model,row in rows.items():
                assert row["exact_restore"] and row["unique_joint"]==32
                records.append((f"s{seed}/{scene}/{model}",row,source[scene]))
    for arm,row in vision.items():
        check=row["verification"]
        assert check["equal_float32"] and check["npc_step_count"]==66560
        assert check["noise_sha"]==results["seed_scores"]["17"]["local065"]["adaptive"]["noise_sha"]
        records.append(("vision/"+arm,row,source["local065"]))
    assert len(records)==22 and len({a["rollouts_sha"] for _,a,_ in records})==22
    assert set(details)=={k for k,a,s in records}
    for key,row,src in records:
        m=details[key]["scores"]
        d=details[key]["diagnostics"]
        assert set(map(int,d["targets"]))==set(src["evaluation_ids"])
        assert d["matching_motion_tracks"]==0
        assert 0<=row["realism"]<=1 and row["minADE_m"]<=row["ADE_m"]
        assert row["realism"]==m["metametric"] and row["minADE_m"]==m["min_average_displacement_error"]
        assert row["denominator"]==32*len(d["targets"])
        for x in ("collision","offroad"):
            n=sum(t["n_"+x] for t in d["targets"].values())
            assert n==row[x+"_n"]
            assert abs(n/row["denominator"]-m["simulated_"+x+"_rate"])<1.e-6
        weights={"linear_speed":.05,"linear_acceleration":.05,"angular_speed":.05,
                 "angular_acceleration":.05,"distance_to_nearest_object":.1,
                 "collision_indication":.25,"time_to_collision":.1,"distance_to_road_edge":.05,
                 "offroad_indication":.25,"traffic_light_violation":.05}
        assert abs(sum(m[k+"_likelihood"]*w for k,w in weights.items())-row["realism"])<1.e-6
        assert all(math.isfinite(x) for x in m.values() if isinstance(x,float))
    for key in ("local065","womd637","womdee5","visual"):
        diag=read(f"cases/forensics/{key}.json")
        rows=vision if key=="visual" else results["seed_scores"]["17"][key]
        for model,row in rows.items():
            record=diag["branches"][model]
            assert row["all_agents_hit"]==record["all_actors_hit"]
            assert row["actors_hit_new_pair"]==record["actors_hit_new_pair"]
            assert row["initial_pairs"]==diag["initial_pairs"]
    return dict(verified_scores=len(records),joint_rollouts=len(records)*32,
                predicted_object_states=sum(src["sim_count"]*80*32 for _,_,src in records),
                checked_restarts=18,vision_npc_steps=4*66560,
                config_sha=results["config_sha"],source_count=len(source))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--emit",action="store_true")
    args=p.parse_args()
    meta=check()
    scripts=list(Path(".").glob("*.py"))+list(Path(".").glob("*.sh"))
    files=scripts+[Path(p) for p in ["sources.json","README.md","cases/metrics_summary.json",
          "cases/target_summary.json","cases/vision_summary.json","cases/frozen.json",
          "cases/forensics/local065.json","cases/forensics/womd637.json",
          "cases/forensics/womdee5.json","cases/forensics/visual.json"]]
    manifest={**meta,"artifacts":{p.as_posix():sha(p) for p in sorted(files)}}
    if args.emit:
        Path("integrity.json").write_text(json.dumps(manifest,indent=2)+"\n")
    else:
        assert manifest==read("integrity.json")
    print("PASS",meta,"files",len(files))
