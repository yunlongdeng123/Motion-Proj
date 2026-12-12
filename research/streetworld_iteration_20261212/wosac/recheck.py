"""Fresh-process replay of the high-level official SDK entry from saved protobufs."""
import argparse
import json
from pathlib import Path
import time
from waymo_open_dataset.protos import scenario_pb2,sim_agents_submission_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs as spec
from waymo_open_dataset.wdl_limited.sim_agents_metrics import metrics
from score import config,KIND,sha,proto_dict,save


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("case",type=Path)
    args=p.parse_args()
    start=time.monotonic()
    d=json.loads((args.case/"score.json").read_text())
    ref=Path("reference",d["scene"]+".pb").read_bytes()
    joint=(args.case/"rollouts.pb").read_bytes()
    assert sha(joint)==d["rollouts_sha"] and sha(ref)==d["reference_sha"]
    s=scenario_pb2.Scenario.FromString(ref)
    r=sim_agents_submission_pb2.ScenarioRollouts.FromString(joint)
    spec.validate_scenario_rollouts(r,s,KIND)
    cfg=config()
    assert sha(cfg.SerializeToString())==d["config_sha"]
    m=metrics.compute_scenario_metrics_for_bundle(cfg,s,r,KIND)
    got=proto_dict(m)
    expected=d["scores"]
    errors={k:abs(got[k]-expected[k]) for k in expected if k!="scenario_id"}
    assert max(errors.values())<1.e-6
    result=dict(entry_point="metrics.compute_scenario_metrics_for_bundle",case=str(args.case),
                max_abs_error=max(errors.values()), n_floats=len(errors),
                pb_exact=m.SerializeToString(deterministic=True)==(args.case/"metrics.pb").read_bytes(),
                rollouts_sha=sha(joint),reference_sha=sha(ref),elapsed_s=time.monotonic()-start)
    save(args.out,result)
    print(result,flush=True)
