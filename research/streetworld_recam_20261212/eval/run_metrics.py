"""Run the CPU component tests for one completed scene-065 episode directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WS = Path("/root/autodl-tmp")
TF = WS / "envs/dggt_data_cpu/bin/python"
SIM = WS / "envs/motionproj/bin/python"
CLIP = WS / "_wsjob/NovelView_video_priors_20261209/env/bin/python"
FILES = ("summary.json", "wosac_features.json", "wosac_2025_features.json", "worldlens_loop.json")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def inventory(root):
    result = {}
    for p in sorted((root / "cases").glob("*.json")):
        c = read(p)
        key = c["case_id"]
        require(p.stem == key and key not in result, "unexpected case id")
        require(c["dt_s"] == .1 and c["rear_axle_to_center_m"] == 1.458 and
                c["wheelbase_m"] == 2.8, "vehicle or clock contract changed")
        rows = c["states"]
        require(c["reason"] in ("horizon", "collision"), "unexpected termination")
        require(5 <= len(rows) <= 81, "invalid duration")
        require(len(rows) == 81 or c["reason"] == "collision", "unexplained partial trajectory")
        require(not any(s["collision"] for s in rows[:-1]), "case continues after contact")
        require(rows[-1]["collision"] == (c["reason"] == "collision"), "termination mismatch")
        require(len(list((root / "frames" / key).glob("raw*.png"))) == len(rows), "incomplete RGB")
        result[key] = dict(sha256=sha(p), states=len(rows), reason=c["reason"], model_sha=c["model_sha"],
                           policy_sha=c["policy_sha"], cache_sha=c["cache_sha"],
                           controlled=rows[0]["controlled"], first_raw=rows[0]["raw"],
                           last_raw=rows[-1]["raw"], last_contact_s=rows[-1]["contact"]["time_s"]
                           if c["reason"] == "collision" else None)
    require(result, "no cases available")
    return result


def sdk_config():
    # The official wheel opens its config relative to CWD, not the module file.
    sys.path[:0] = [str(HERE / "waymo_167"), str(HERE / "tf213")]
    os.chdir(HERE / "waymo_167")
    from waymo_open_dataset.wdl_limited.sim_agents_metrics import metrics
    from waymo_open_dataset.utils.sim_agents import submission_specs
    kind = submission_specs.ChallengeType.SIM_AGENTS
    m = metrics.load_metrics_config(kind)
    weights = {x.name: round(float(y.metametric_weight), 6) for x, y in m.ListFields()}
    require(len(weights) == 10 and abs(sum(weights.values())-1) < 1e-6, "Waymo config changed")
    cfg = Path(metrics.__file__).with_name("challenge_2025_sim_agents_config.textproto")
    print(json.dumps(dict(weights=weights, config_sha256=sha(cfg), module_sha256=sha(metrics.__file__),
                          evaluator_imported=callable(metrics.compute_scenario_metrics_for_bundle))))


def audit(folder, snapshot, official_config):
    summary, first, current, images = [read(folder / file) for file in FILES]
    require(set(snapshot) and all(set(v["cases"]) == set(snapshot)
            for v in (summary, first, current, images)), "mismatched case sets")
    require(first["map_sha256"] == current["map_sha256"], "map mismatch")
    require(first["sdk"] == "1.6.1" and current["sdk"] == "1.6.7", "SDK versions")
    require(images["device"] == first["device"] == current["device"] == "cpu", "device")
    require(images["paired_ts"] is None and first["realism_meta_metric"] is None
            and current["realism_meta_metric"] is None and current["traffic_light_violations"] is None
            and all(x is None for x in summary["official_scores"].values()), "invalid aggregate")
    require(current["config"]["n_rollouts"] == 32 and current["config"]["n_simulation_steps"] == 80,
            "unexpected Waymo protocol")
    require(all(x["adapter_sha256"] == sha(HERE / "case_io.py") for x in (summary, first)),
            "case parser hash mismatch")
    require(images["adapter_sha256"] == sha(HERE / "worldlens.py")
            and images["case_io_sha256"] == sha(HERE / "case_io.py"), "image adapter hash mismatch")
    for src, data in (("evaluate.py", summary), ("worldlens_loop.py", images), ("wosac.py", first)):
        require(data["runner_sha256"] == sha(HERE / src), "runner changed " + src)
    for src, h in current["source_sha256"].items():
        require(sha(HERE / src) == h, "SDK adapter changed " + src)
    by_case = {}
    for case, ref in snapshot.items():
        a, b, c, d = [r["cases"][case] for r in (summary, first, current, images)]
        n = ref["states"]
        require(all(r["case_sha256"] == ref["sha256"] for r in (a, b, c, d)), "source identity")
        require(a["states"] == b["states"] == c["states"] == d["triplets_checked"] == n, "length")
        require(d["views_checked"] == n * 3, "camera count")
        require(a["environment"]["collision_checks"] == a["environment"]["road_checks"] == n,
                "missing contact or road checks")
        require(set(c["actors"]) == {"ego", *ref["controlled"]}, "controlled agent set")
        require(c["road_edges"] == b["ego_road"]["road_edges"] > 0, "road edge count")
        require(c["initial_ids"] == 1 + b["other_actors_at_start"], "actor count mismatch")
        require(c["initial_ids_missing_future"] == b["initial_actors_missing_future_steps"], "validity")
        ego = c["actors"]["ego"]
        require(ego["valid_ttc_steps"] == n-2 and ego["kinematics"]["accel_mps2"]["n"] == n-4,
                "central differences")
        contact = a["sampled_2d"]["closest"]
        old_gap = b["ego_interaction"]["min_signed_distance_m"]
        cross_gap = abs(contact["gap_m"] - max(old_gap, 0.0)) if contact else None
        require(cross_gap is None or cross_gap < 1e-4, "SDK 1.6.1 rectangle gap vs GEOS")
        comfort = a["simscale_comfort"]["full"]
        require(comfort["passed_count"] == sum(x["passed"] for x in comfort["measurements"].values()),
                "SimScale limits")
        by_case[case] = dict(
            case_sha256=ref["sha256"], states=n, future_steps=n-1, termination=ref["reason"],
            contact_time_s=ref["last_contact_s"], views=d["views_checked"], loop_clip=d["mean"],
            comfort_limits_passed=comfort["passed_count"], comfort_failures=comfort["failed"],
            reference_xy=a["closed_loop_ref_xy"],
            projected_fraction=a["route"]["progress_fraction_at_first_contact_or_end"],
            swept_or_static_contact_steps=a["environment"]["collision_steps"],
            sampled_rect_overlap_steps=a["sampled_2d"]["overlap_steps"],
            rectangular_gap_sdk_vs_geos_abs_m=cross_gap,
            rounded_box_overlap_steps=ego["collision_steps"], offroad_steps=ego["offroad_steps"],
            min_signed_rounded_gap_m=ego["min_signed_distance_m"], min_following_ttc_s=ego["min_following_ttc_s"],
            ttc_valid_steps=ego["valid_ttc_steps"], closest_road_edge_signed_m=ego["max_signed_road_edge_m"],
            initial_actors=c["initial_ids"], missing_future_actors=c["initial_ids_missing_future"],
            newly_observed_actors=b["newly_observed_actors"], complete_future_length=(n-1 == 80),
            joint_rollouts_for_policy=1,
            all_initial_actors_present_through_horizon=(n-1 == 80 and c["initial_ids_missing_future"] == 0))
    require(sum(r["views"] for r in by_case.values()) == images["views_checked"], "view count")
    return dict(verification="PASS", device="cpu", source_case_count=len(snapshot),
                future_steps=sum(r["future_steps"] for r in by_case.values()),
                views_checked=images["views_checked"], trajectory_windows_4s=sum(
                    len(v["simscale_comfort"]["windows_4s"]) for v in summary["cases"].values()),
                source_sha256=sha(__file__), cases=by_case, sdk_2025_config=official_config,
                official_scores=summary["official_scores"],
                eligibility={
                    "worldlens": dict(eligible=False, components=["CLIP temporal ACM", "TJI"],
                        missing=["DriveArena scenarios, planner and control protocol",
                                 "Real RGB matched to the changed poses for paired temporal TS"],
                        source="https://arxiv.org/html/2512.10958v1#S9"),
                    "wosac": dict(eligible=False, components=["kinematics", "distance", "overlap", "following TTC",
                                  "distance to road edge", "offroad"], version="1.6.7",
                        missing=["WOMD Scenario, prediction targets, history and traffic light states",
                                 "32 joint rollouts of 80 future samples under one policy"],
                        source="https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/utils/sim_agents/submission_specs.py"),
                    "simscale": dict(eligible=False, components=["ego_is_comfortable: six limits"],
                        missing=["NAVSIM v2 navtest/navhard scene and metric caches",
                                 "Human reference filter, past states and paired plans for HC/EC",
                                 "Linked second-stage scenes and aggregation for navhard"],
                        source="https://github.com/OpenDriveLab/SimScale/blob/main/docs/metrics.md")},
                sha256={f: sha(folder / f) for f in FILES})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Completed run folder containing cases/ and frames/")
    p.add_argument("--name", help="Fresh result directory name (defaults to run folder name)")
    p.add_argument("--expected", nargs="+", help="Exact case set to prevent running on a partial queue")
    a = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TF_NUM_INTRAOP_THREADS="2",
                      TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2")
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    root = a.root.resolve(strict=True)
    before = inventory(root)
    if a.expected:
        require(set(before) == set(a.expected), "case list differs from --expected")
    name = a.name or root.name
    require(name and name not in (".", "..") and all(c.isalnum() or c in "_.-" for c in name), "bad output name")
    out = HERE / name
    require(out.resolve().parent == HERE, "path outside evaluation directory")
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    records = {}
    for py, script, flag, arg, result in (
            (SIM, "evaluate.py", "--cases", root / "cases", FILES[0]),
            (TF, "wosac.py", "--cases", root / "cases", FILES[1]),
            (TF, "wosac_2025.py", "--cases", root / "cases", FILES[2]),
            (CLIP, "worldlens_loop.py", "--root", root, FILES[3])):
        print("Running", script, flush=True)
        step = time.monotonic()
        log = out / (script + ".log")
        with log.open("x", encoding="utf-8") as file:
            done = subprocess.run(["nice", "-n", "10", str(py), "-Bu", str(HERE / script), flag,
                                   str(arg), "--out", str(out / result)], cwd=HERE, stdout=file, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            raise RuntimeError(str(log) + "\n" + log.read_text(encoding="utf-8")[-2000:])
        records[script] = dict(wall_s=round(time.monotonic()-step, 3), sha256=sha(HERE / script))
    require(before == inventory(root), "cases changed while evaluating")
    cfg = json.loads(subprocess.check_output([str(TF), "-B", str(Path(__file__).resolve()), "--check-sdk-config"],
                                             cwd=HERE, text=True))
    receipt = audit(out, before, cfg)
    receipt.update(run=root.name, wall_s=round(time.monotonic()-started, 3), runs=records)
    write(out / "eligibility.json", receipt)
    print("PASS", out, len(before), "cases", receipt["views_checked"], "views", flush=True)
    for f in [*FILES, "eligibility.json"]:
        print(sha(out / f), f)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-sdk-config"]:
        sdk_config()
    else:
        main()
