"""Produce only small, validated receipts. Raw trajectories and references stay on the server."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def load(p):
    return json.loads(p.read_text())


def save(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(path,source,extra=None):
    d=load(path/"score.json")
    assert d["sdk"]=="1.6.7" and d["validator_pass"] and len(d["validator_negative_tests"])==3
    assert d["n_joint"]==32 and d["steps"]==80 and source["sim_count"]==d["objects"]
    assert d["reference_sha"]==source["reference_sha"] and sha(path/"rollouts.pb")==d["rollouts_sha"]
    s,diag=d["scores"],d["diagnostics"]
    assert diag["matching_motion_tracks"]==0
    ego=diag["targets"][str(source["sdc"])]
    first=ego.get("first_collision")
    result=dict(realism=s["metametric"],minADE_m=s["min_average_displacement_error"],
                ADE_m=s["average_displacement_error"],collision_n=diag["n_collisions"],
                offroad_n=diag["n_offroad"],denominator=diag["incidence_denominator"],
                ego_collision_n=ego["n_collision"],ego_offroad_n=ego["n_offroad"],
                ego_first_collision_s=None if first is None else first["step"]/10,
                ego_first_rollout=None if first is None else first["rollout"],
                ego_ADE_m=ego["ade_m"],ego_final_error_m=ego["mean_final_error_m"],
                ego_unique_trajectories=ego["unique_trajectories"],
                simulation_traffic_light_violation_rate=s["simulated_traffic_light_violation_rate"],
                independent_future_only_minADE_m=diag["independent_future_only_min_ade_m"],
                best_joint_index=diag["best_joint_index"],worst_joint_index=diag["worst_joint_index"],
                rollouts_sha=d["rollouts_sha"],wall_score_s=d["elapsed_s"],rss_MiB=d["rss_mib"])
    if extra is not None:
        assert d["model"] in extra["branches"]
        a=extra["branches"][d["model"]]
        row=a["targets"].get(str(source["sdc"]),{})
        result.update(all_agents_n=a["all_actors_n"],all_agents_hit=a["all_actors_hit"],
                      actors_hit_new_pair=a["actors_hit_new_pair"],rollouts_new_pair=a["rollouts_new_pair"],
                      initial_pairs=extra["initial_pairs"],ego_first_partners=row.get("first_partners",{}),
                      ego_first_step_min_median_max=row.get("first_step_min_median_max"))
    if "vision_audit" in d:
        result.update(verification=d["vision_audit"])
    else:
        sample=load(path/"sample.json")
        resume=load(path/"resume.json")
        assert d["restored_exact"] and sample["trajectory_sha"]==resume["trajectory_sha"]
        assert sample["step41_sha"]==resume["step41_sha"]
        assert sample["input_sha"]==source["history_sha"]
        assert all(sha(Path(f))==h for f,h in sample["code_sha"].items())
        assert sample["unique_float32"]==32 and sample["reads"]==[d["scene"]+".json"]
        result.update(exact_restore=True,unique_joint=sample["unique_float32"],noise_sha=sample["noise_sha"])
    return result


def restore_issue(base):
    f=base/"s17/womd637/idm_failed_restart"
    if not f.exists(): return None
    a=np.load(f/"sample.npz")["states"]
    b=np.load(f/"resume.npz")["states"]
    c=np.load(base/"s17/womd637/idm/sample.npz")["states"]
    assert np.array_equal(a.astype("float32"),b.astype("float32"))
    assert np.array_equal(a.astype("float32"),c.astype("float32"))
    return dict(failure=str(f),first_restart_max_double_difference=float(np.max(abs(a-b))),
                double_values_affected=int((a!=b).sum()),replay_max_double_difference=float(np.max(abs(a-c))),
                raw_first_sha=sha(f/"sample.npz"),raw_restart_sha=sha(f/"resume.npz"),
                submitted_float32_unchanged=True,restricted_simd_restart_exact=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--visual",action="store_true")
    p.add_argument("--replicate",action="store_true")
    args=p.parse_args()
    base=args.base
    src=load(Path("sources.json"))
    seeds=[17,113] if args.replicate else [17]
    models=("kinematic","idm","adaptive")
    frozen=load(base/"frozen.json")
    assert all(sha(Path(f))==v for f,v in frozen["model_sha"].items())
    rows={}
    trace={}
    config_hash=set()
    for seed in seeds:
        runs={}
        for scene,source in src.items():
            scores={}
            for model in models:
                folder=base/("s"+str(seed))/scene/model
                extra=load(base/"forensics"/(scene+".json")) if seed==17 else None
                scores[model]=summarize(folder,source,extra)
                data=load(folder/"score.json")
                trace[str(folder.relative_to(base))]={k:data[k] for k in ("scores","buckets","diagnostics")}
                config_hash.add(data["config_sha"])
            assert len(set(x["noise_sha"] for x in scores.values()))==1
            assert len(set(x["rollouts_sha"] for x in scores.values()))==len(models)
            runs[scene]=scores
        rows[str(seed)]=runs
    if args.visual:
        visual={}
        details=load(base/"forensics/visual.json")
        for arm in ("rgb17","native17","rgb_guard17","native_guard17"):
            f=base/"vision"/arm
            visual[arm]=summarize(f,src["local065"],details)
            data=load(f/"score.json")
            trace[str(f.relative_to(base))]={k:data[k] for k in ("scores","buckets","diagnostics")}
            config_hash.add(data["config_sha"])
            assert visual[arm]["verification"]["noise_sha"]==rows["17"]["local065"]["adaptive"]["noise_sha"]
        save(base/"vision_summary.json",visual)
    assert len(config_hash)==1
    first=load(base/"s17/local065/kinematic/score.json")
    results=dict(seed_scores=rows,config_sha=config_hash.pop(),sdk_sha=first["sdk_sha"],
                 official_version=first["sdk"],tensorflow=first["tensorflow"],
                 validator_negative_tests=first["validator_negative_tests"],nontraining=True,
                 intervention=load(base/"intervention/results.json"),first_restart_diagnostics=restore_issue(base))
    if (base/"recheck.json").exists():results["direct_sdk_check"]=load(base/"recheck.json")
    save(base/"metrics_summary.json",results)
    save(base/"target_summary.json",trace)
    print("validated",len(trace),"scores",flush=True)
