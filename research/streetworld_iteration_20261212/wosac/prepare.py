"""Compile immutable 91-frame scoring references and disjoint 11-frame model inputs."""
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from google.protobuf.json_format import ParseDict
from waymo_open_dataset.protos import scenario_pb2, map_pb2
from waymo_open_dataset.utils.sim_agents import submission_specs as spec

KIND = spec.ChallengeType.SIM_AGENTS
SOURCE = Path("../../hugsim_alignment_20261206/data/physics/map_tracks.json.gz")
PIN = "99a4cb3ff07e2fe06c2ce73da001f850f628e45a"
BASE = "https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/" + PIN + "/src/waymo_open_dataset/utils/testdata/"
FILES = {
    "womd637": ("motion_data_one_scenario.tfrecord", "953f907b38e009ed5dfd34f8d33c3bfec3f815ddc66e68ac37eda6fec6510be3", "2d6d33709b25ca4a21186dc398f5e951206d0343"),
    "womdee5": ("womd_scenario_input.tfrecord", "a0a714e107038c20054b3d37655bb635da4bd8b542f61439db1de31aea7d4f3b", "f2f8a999085fdc432129112285712995022519f8"),
}
TARGETS = {"rear": "09WpZ3p-KpMBXDnhMFEY4w", "A3": "FDoqPvKui7wiOzIdTqqYiw", "A9": "NTjq-OhZ_97OMJ4xwJAxXg"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def local_scenario():
    data = SOURCE.read_bytes()
    assert sha(data) == "e211065e3cadec9fe153558391f30ac2641a534ad7fb8a9d255c8f57f0e8a04a"
    d = json.loads(gzip.decompress(data))
    frames = d["frames"][60:151]
    assert [x["raw"] for x in frames] == list(range(60, 151))
    s = scenario_pb2.Scenario(scenario_id="local-perception-065-raw070", current_time_index=10, sdc_track_index=0)
    for feat in d["features"]:
        ParseDict(feat, s.map_features.add())
    frame_boxes = []
    object_ids = {"ego": 0}
    types = {0: 1}
    for frame in frames:
        t = (frame["timestamp_us"] - frames[0]["timestamp_us"]) / 1e6
        s.timestamps_seconds.append(t)
        T = np.array(frame["ego"])
        offset = np.array(frame["map_offset"])
        center = T[:3, 3] + T[:3, :3] @ [1.458, 0, .9] + offset
        obs = {0: (center, math.atan2(T[1, 0], T[0, 0]), [5.224, 2.05, 1.8])}
        for box in frame["boxes"]:
            if box["type"] not in (1, 2, 4):
                continue  # static sign
            oid = box["track_index"] + 1
            obj_type = {1: 1, 2: 2, 4: 3}[box["type"]]
            assert object_ids.setdefault(box["track_id"], oid) == oid
            assert oid not in obs and types.setdefault(oid, obj_type) == obj_type
            obs[oid] = (np.array(box["xyz"]) + offset, box["yaw"], box["dimensions"])
        frame_boxes.append(obs)
    assert len(set(object_ids.values())) == len(object_ids)
    for object_id in sorted(types):
        track = s.tracks.add(id=object_id, object_type=types[object_id])
        for k, obs in enumerate(frame_boxes):
            if object_id not in obs:
                track.states.add(valid=False)
                continue
            xyz, yaw, dims = obs[object_id]
            vel = np.zeros(3)
            if k and object_id in frame_boxes[k-1]:
                vel = (xyz - frame_boxes[k-1][object_id][0]) / (s.timestamps_seconds[k]-s.timestamps_seconds[k-1])
            track.states.add(valid=True, center_x=xyz[0], center_y=xyz[1], center_z=xyz[2],
                             heading=yaw, length=dims[0], width=dims[1], height=dims[2],
                             velocity_x=vel[0], velocity_y=vel[1])
    roles = {"ego": 0}
    for name, key in TARGETS.items():
        roles[name] = oid = object_ids[key]
        s.tracks_to_predict.add(track_index=sorted(types).index(oid))
    return s, dict(source="Waymo Perception scene-065 / 15021599536622641101_556_150_576_150",
                   path=str(SOURCE), sha256=sha(data), eval_roles=roles)


def public(name):
    file, expect, blob = FILES[name]
    path = Path("public") / file
    if not path.exists():
        import urllib.request
        payload = urllib.request.urlopen(BASE+file, timeout=60).read()
        assert sha(payload) == expect
        path.write_bytes(payload)
    raw = path.read_bytes()
    assert sha(raw) == expect and hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() == blob
    assert int.from_bytes(raw[:8], "little") == len(raw)-16
    s = scenario_pb2.Scenario.FromString(raw[12:-4])
    return s, dict(source="Waymo published WOMD SDK test fixture", url=BASE+file,
                   git_blob=blob, sha256=expect)


def history(s):
    out = {"sdc": s.tracks[s.sdc_track_index].id, "time": list(s.timestamps_seconds[:11]),
           "tracks": [], "lanes": [], "signals": []}
    for tr in s.tracks:
        if not tr.states[10].valid:
            continue
        cur = tr.states[10]
        obs = [[st.center_x, st.center_y, st.center_z, st.heading, st.velocity_x, st.velocity_y]
               if st.valid else None for st in tr.states[:11]]
        out["tracks"].append(dict(id=tr.id, kind=int(tr.object_type), states=obs,
                                  dims=[cur.length, cur.width, cur.height]))
    for f in s.map_features:
        if f.HasField("lane") and len(f.lane.polyline) >= 2:
            lane = f.lane
            out["lanes"].append(dict(id=f.id, kind=int(lane.type), speed_mph=lane.speed_limit_mph,
                                     exits=list(lane.exit_lanes), points=[[p.x,p.y,p.z] for p in lane.polyline]))
    if len(s.dynamic_map_states) >= 11:
        for st in s.dynamic_map_states[10].lane_states:
            out["signals"].append([st.lane, int(st.state), st.stop_point.x, st.stop_point.y])
    return dump(out)


def build(name, item):
    s, provenance = item
    assert s.current_time_index == 10 and len(s.timestamps_seconds) == 91
    assert all(len(t.states) == 91 for t in s.tracks) and np.all(np.diff(s.timestamps_seconds)>0)
    sim = spec.get_sim_agent_ids(s, KIND)
    eva = spec.get_evaluation_sim_agent_ids(s, KIND)
    assert set(eva) <= set(sim)
    hist = history(s)
    # Destroy all future states, labels, signals, and the name. Model input must be identical.
    changed = copy.deepcopy(s)
    del changed.timestamps_seconds[11:]
    del changed.tracks_to_predict[:]
    del changed.objects_of_interest[:]
    del changed.dynamic_map_states[11:]
    changed.scenario_id = ""
    for tr in changed.tracks:
        del tr.states[11:]
    assert history(changed) == hist
    histories = [sum(st.valid for st in t.states[:11]) for t in s.tracks if t.id in sim]
    edges = sum(f.HasField("road_edge") for f in s.map_features)
    signals = [len(a.lane_states) for a in s.dynamic_map_states]
    pb = s.SerializeToString(deterministic=True)
    meta = dict(**provenance, scenario_id=s.scenario_id, sdc=s.tracks[s.sdc_track_index].id,
                n_tracks=len(s.tracks), sim_count=len(sim), evaluation_ids=eva, full_histories=histories.count(11),
                history_min=min(histories), valid_history_states=sum(histories), road_edge_count=edges,
                min_dt=min(np.diff(s.timestamps_seconds)), max_dt=max(np.diff(s.timestamps_seconds)),
                signal_records_history=sum(signals[:11]), signal_records_future=sum(signals[11:]),
                incomplete_future_count=sum(any(not x.valid for x in t.states[11:]) for t in s.tracks if t.id in sim),
                unseen_after_t0=sum(not any(x.valid for x in t.states[:11]) for t in s.tracks),
                reference_sha=sha(pb), history_sha=sha(hist), truncated_history_identical=True)
    Path("reference", name+".pb").write_bytes(pb)
    Path("inputs", name+".json").write_bytes(hist)
    print(name, len(sim), eva, "history", min(histories), histories.count(11), "signals", sum(signals), flush=True)
    return meta


if __name__ == "__main__":
    for folder in ["reference", "inputs", "public"]:
        Path(folder).mkdir(exist_ok=True)
    meta = {"local065": build("local065", local_scenario())}
    for name in FILES:
        meta[name] = build(name, public(name))
    Path("sources.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
