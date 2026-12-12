"""Official WOSAC 2025 SDK validation, scoring and auditable per-agent diagnostics."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2, sim_agents_submission_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs as spec
from waymo_open_dataset.wdl_limited.sim_agents_metrics import metrics, metric_features

KIND = spec.ChallengeType.SIM_AGENTS
SDK = Path(metrics.__file__).resolve().parents[3]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def proto_dict(message):
    return {field.name: getattr(message,field.name) for field in message.DESCRIPTOR.fields}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def config():
    cwd = Path.cwd()
    try:
        os.chdir(SDK)
        return metrics.load_metrics_config(KIND)
    finally:
        os.chdir(cwd)


def validate(s, ids, states):
    expected = set(spec.get_sim_agent_ids(s, KIND))
    assert len(ids) == len(expected) and set(ids) == expected
    assert states.shape == (32, len(ids), 80, 4) and np.isfinite(states).all()
    r = sim_agents_submission_pb2.ScenarioRollouts(scenario_id=s.scenario_id)
    for joint in states:
        js = r.joint_scenes.add()
        for oid, values in zip(ids, joint):
            x,y,z,yaw = values.T
            js.simulated_trajectories.add(object_id=int(oid),center_x=x,center_y=y,center_z=z,heading=yaw)
    spec.validate_scenario_rollouts(r,s,KIND)
    unique = {sha(j.SerializeToString(deterministic=True)) for j in r.joint_scenes}
    assert len(unique) == 32
    invalid = {}
    for fault in ("missing_agent","truncated_x","missing_rollout"):
        bad = copy.deepcopy(r)
        traj = bad.joint_scenes[0].simulated_trajectories
        if fault == "missing_agent":
            del traj[-1]
        elif fault == "truncated_x":
            del traj[0].center_x[-1]
        else:
            del bad.joint_scenes[-1]
        try:
            spec.validate_scenario_rollouts(bad,s,KIND)
        except ValueError as e:
            invalid[fault] = str(e)[:200]
    assert len(invalid) == 3
    return r, invalid


def diagnostics(s,ids,states,log,sim,report):
    eval_ids = sim.object_id.numpy().tolist()
    logged = {x.id:x for x in s.tracks}
    rows = {}
    exact = 0
    mobile_exact = 0
    for k,oid in enumerate(ids):
        tr = logged[oid]
        # Float32 protobuf equivalence. A truly parked track can legitimately hold position.
        ref = np.array([[st.center_x,st.center_y,st.center_z,st.heading] for st in tr.states[11:]],np.float32)
        valid = np.array([st.valid for st in tr.states[11:]])
        if valid.sum()<2:
            continue
        equal = (states[:,k,valid,:] == ref[valid]).all(axis=(1,2))
        exact += int(equal.sum())
        if np.ptp(ref[valid,:2],axis=0).max()>.1:
            mobile_exact += int(equal.sum())
    assert mobile_exact == 0
    ade = sim.average_displacement_error.numpy()
    mask = log.valid.numpy()
    c = sim.collision_per_step.numpy() & mask
    o = sim.offroad_per_step.numpy() & mask
    assert abs(c.any(-1).mean()-report["simulated_collision_rate"])<1e-6
    assert abs(o.any(-1).mean()-report["simulated_offroad_rate"])<1e-6
    future_only = []
    for j,oid in enumerate(eval_ids):
        idx = ids.index(oid)
        tr = logged[oid]
        ref = np.array([[x.center_x,x.center_y,x.center_z] for x in tr.states[11:]], np.float32)
        valid_history = sum(x.valid for x in tr.states[:11])
        ok = mask[0,j]
        assert ok.any()
        dist = np.linalg.norm(states[:,idx,:,:3]-ref, axis=-1)
        d = dist[:,ok]
        # The SDK uses all valid steps (including matching historical states) as denominator.
        recomputed = d.sum(axis=1)/(valid_history+ok.sum())
        assert np.allclose(recomputed,ade[:,j], atol=2e-5)
        future_only.append(d.mean(axis=1))
        moved = np.linalg.norm(ref[ok][-1,:2]-np.array([tr.states[10].center_x,tr.states[10].center_y]))
        pred = np.linalg.norm(states[:,idx,ok,:2][:,-1,:]-np.array([tr.states[10].center_x,tr.states[10].center_y]),axis=-1)
        row = dict(valid_history=valid_history, valid_future=int(ok.sum()), ade_m=float(ade[:,j].mean()),
                   last_valid_index=int(np.flatnonzero(ok)[-1]+1), logged_displacement_m=float(moved),
                   mean_predicted_displacement_m=float(pred.mean()), mean_final_error_m=float(d[:,-1].mean()),
                   n_collision=int(c[:,j].any(axis=1).sum()), n_offroad=int(o[:,j].any(axis=1).sum()),
                   unique_trajectories=len({sha(b.tobytes()) for b in states[:,idx]}),
                   log_collision=bool(np.any(log.collision_per_step.numpy()[0,j] & ok)),
                   log_offroad=bool(np.any(log.offroad_per_step.numpy()[0,j] & ok)))
        for name,arr in (("collision",c), ("offroad",o)):
            if arr[:,j].any():
                step, rollout = np.argwhere(arr[:,j].T)[0].tolist()
                row["first_"+name] = dict(step=step+1,rollout=rollout)
        rows[str(oid)] = row
    assert np.isclose(ade.mean(axis=1).min(),report["min_average_displacement_error"])
    return dict(targets=rows, n_collisions=int(c.any(-1).sum()), n_offroad=int(o.any(-1).sum()),
                incidence_denominator=int(c.shape[0]*c.shape[1]),
                full_horizon_n_collisions=int(sim.collision_per_step.numpy().any(-1).sum()),
                full_horizon_n_offroad=int(sim.offroad_per_step.numpy().any(-1).sum()),
                matching_motion_tracks=mobile_exact, matching_stationary_tracks=exact-mobile_exact,
                independent_future_only_min_ade_m=float(np.array(future_only).mean(axis=0).min()),
                best_joint_index=int(ade.mean(axis=1).argmin()),
                worst_joint_index=int(ade.mean(axis=1).argmax()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    f = args.folder
    start = time.monotonic()
    assert not tf.config.list_physical_devices("GPU")
    assert len(os.sched_getaffinity(0)) <= 4
    version = importlib.metadata.version("waymo-open-dataset-tf-2-12-0")
    assert version == "1.6.7"
    source = json.loads(Path("sources.json").read_text())[args.scene]
    ref = Path("reference",args.scene+".pb").read_bytes()
    assert sha(ref) == source["reference_sha"]
    s = scenario_pb2.Scenario.FromString(ref)
    sample = json.loads((f/"sample.json").read_text())
    resume = json.loads((f/"resume.json").read_text())
    assert not sample["intervention"] and sample["input_sha"] == source["history_sha"]
    assert not sample["resume"] and resume["resume"] and resume["from_step"] == 40
    assert all(sample[k] == resume[k] for k in ("trajectory_sha","step41_sha","code_sha","noise_sha","seed","model"))
    with np.load(f/"sample.npz") as a, np.load(f/"resume.npz") as b:
        assert np.array_equal(a["states"], b["states"]) and np.array_equal(a["ids"], b["ids"])
        assert sample["trajectory_sha"] == sha(a["states"].tobytes())
        ids = a["ids"].tolist()
        states = a["states"].astype(np.float32)
    r, faults = validate(s,ids,states)
    pb = r.SerializeToString(deterministic=True)
    (f/"rollouts.pb").write_bytes(pb)
    cfg = config()
    code = {Path(m.__file__).name:sha(Path(m.__file__).read_bytes()) for m in (metrics,metric_features,spec)}
    validation = dict(scene=args.scene,scenario_id=s.scenario_id,seed=sample["seed"],model=sample["model"],
                      sdk=version, tensorflow=tf.__version__, sdk_sha=code, config_sha=sha(cfg.SerializeToString()),
                      validator_pass=True, validator_negative_tests=faults, restored_exact=True,
                      reference_sha=sha(ref), rollouts_sha=sha(pb), n_joint=32, objects=len(ids), steps=80)
    save(f/"validation.json", validation)
    print("validated", args.scene, sample["model"], len(ids), "agents", sha(pb)[:12], flush=True)
    # The same two calls as metrics.compute_scenario_metrics_for_bundle, retaining feature objects for auditing.
    log,sim = metric_features.compute_scenario_rollouts_features(s,r,KIND)
    m = metrics.compute_scenario_metrics_for_features_bundle(cfg,s.scenario_id,log,sim)
    (f/"metrics.pb").write_bytes(m.SerializeToString(deterministic=True))
    scores = proto_dict(m)
    buckets = proto_dict(metrics.aggregate_metrics_to_buckets(cfg,m))
    print("scored",args.scene,buckets,flush=True)
    diag = diagnostics(s,ids,states,log,sim,scores)
    result = dict(**validation, scores=scores,buckets=buckets, diagnostics=diag,
                  elapsed_s=time.monotonic()-start, rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    save(f/"score.json",result)
    print("audited", args.scene, round(result["elapsed_s"],1), "s", round(result["rss_mib"]), "MiB",flush=True)


if __name__=="__main__":
    main()
