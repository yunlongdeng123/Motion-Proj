"""Score separately generated RGB-ego joint samples, verifying simultaneous NPC evolution."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import tensorflow as tf
from waymo_open_dataset.protos import scenario_pb2
from waymo_open_dataset.wdl_limited.sim_agents_metrics import metrics, metric_features
from waymo_open_dataset.utils.sim_agents import submission_specs as spec

from adaptive import Adaptive
from score import sha,save,config,validate,diagnostics,proto_dict,KIND


def audit_traffic(folder, ids, states, sample):
    history = Path("inputs/local065.json").read_bytes()
    token = int(sha(history)[:8],16)
    assert sample["input_sha"] == sha(history) and sample["token"] == token
    assert sample["anchor_only"] and sample["anchor"] == 70
    assert sample["replayed_triplets"] == 40 and sample["unique_float32"] == 32
    assert sample["trajectory_sha"] == sha(states.tobytes())
    assert sample["step41_sha"] == sha(states[:,:,40].tobytes())
    assert sample["events_sha"] == sha((folder/"events.json").read_bytes())
    events = json.loads((folder/"events.json").read_text())
    speed = np.array([[e["speed"] for e in row] for row in events])
    assert speed.shape == (32,80) and np.isfinite(speed).all()
    assert np.allclose(states[:,0,:,0],[[e["x"] for e in row] for row in events],rtol=0,atol=1.e-9)
    agent = Adaptive(json.loads(history),sample["seed"],token)
    assert list(agent.ids) == ids and agent.ego == 0
    assert sha(agent.r.tobytes()) == sample["noise_sha"]
    assert all(sha(Path(f).read_bytes()) in sample["code_sha"].values() for f in ("adaptive.py","idm.py","dynamics.py"))
    x = agent.init()
    xyzh = np.empty_like(states)
    for t in range(80):
        # The updated ego enters the state only after all new NPC states have been computed.
        x = agent.advance(x,t)
        x[:,0,:4] = states[:,0,t]
        x[:,0,4] = speed[:,t]
        xyzh[:,:,t] = x[:,:,:4]
    max_error = float(np.max(abs(xyzh-states)))
    assert max_error < 1e-7 and np.array_equal(xyzh.astype(np.float32),states.astype(np.float32))
    return dict(npc_step_count=32*80*(len(ids)-1),max_error_float64=max_error,
                equal_float32=True,visual_replay_first_trajectory_steps=sample["replayed_triplets"],
                frozen_anchor_raw=sample["anchor"],sampler_sha=sha((folder/"sample.json").read_bytes()),
                visual_event_sha=sample["events_sha"],n_unique_ego_float32=len({sha(v.tobytes()) for v in states[:,0].astype(np.float32)}),
                noise_sha=sample["noise_sha"], original_model=sample["model"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    t0 = time.monotonic()
    folder,f = args.source,args.out
    assert not tf.config.list_physical_devices("GPU") and len(os.sched_getaffinity(0))<=4
    f.mkdir(exist_ok=True,parents=True)
    sample = json.loads((folder/"sample.json").read_text())
    if "guard" in folder.name or (folder/"done.json").is_file():
        done = json.loads((folder/"done.json").read_text())
        assert done["sample"] == sha((folder/"sample.json").read_bytes())
        assert done["states"] == sha((folder/"sample.npz").read_bytes())
    with np.load(folder/"sample.npz",allow_pickle=False) as a:
        ids = a["ids"].tolist()
        raw = a["states"].copy()
    verification = audit_traffic(folder,ids,raw,sample)
    states = raw.astype(np.float32)
    ref = Path("reference/local065.pb").read_bytes()
    source = json.loads(Path("sources.json").read_text())["local065"]
    assert sha(ref) == source["reference_sha"] and sample["input_sha"] == source["history_sha"]
    s = scenario_pb2.Scenario.FromString(ref)
    r,faults = validate(s,ids,states)
    pb = r.SerializeToString(deterministic=True)
    (f/"rollouts.pb").write_bytes(pb)
    cfg = config()
    code = {Path(m.__file__).name:sha(Path(m.__file__).read_bytes()) for m in (metrics,metric_features,spec)}
    version = importlib.metadata.version("waymo-open-dataset-tf-2-12-0")
    assert version == "1.6.7"
    validation = dict(scene="local065",scenario_id=s.scenario_id,seed=sample["seed"],model=folder.name,
                      sdk=version, tensorflow=tf.__version__, sdk_sha=code, config_sha=sha(cfg.SerializeToString()),
                      validator_pass=True, validator_negative_tests=faults, vision_audit=verification,
                      reference_sha=sha(ref),rollouts_sha=sha(pb),n_joint=32,objects=len(ids),steps=80)
    save(f/"validation.json",validation)
    print("validated",folder,sha(pb)[:12],"npc max",verification["max_error_float64"],flush=True)
    log,sim = metric_features.compute_scenario_rollouts_features(s,r,KIND)
    scores_pb = metrics.compute_scenario_metrics_for_features_bundle(cfg,s.scenario_id,log,sim)
    (f/"metrics.pb").write_bytes(scores_pb.SerializeToString(deterministic=True))
    scores=proto_dict(scores_pb)
    buckets=proto_dict(metrics.aggregate_metrics_to_buckets(cfg,scores_pb))
    print("scored",folder,buckets,flush=True)
    diag=diagnostics(s,ids,states,log,sim,scores)
    save(f/"score.json",dict(**validation,scores=scores,buckets=buckets,diagnostics=diag,
         elapsed_s=time.monotonic()-t0,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print("audited",folder,round(time.monotonic()-t0,1),"s",flush=True)


if __name__=="__main__":
    main()
