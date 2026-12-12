"""Derive an auxiliary input containing only static map geometry."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path

from waymo_open_dataset.protos import scenario_pb2


def geometry(s):
    edges = [[[v.x, v.y] for v in f.road_edge.polyline]
             for f in s.map_features if f.HasField("road_edge") and len(f.road_edge.polyline) > 1]
    return json.dumps(edges, allow_nan=False, separators=(",", ":")).encode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    dest = p.parse_args().dest.resolve()
    assert Path.cwd() in dest.parents
    dest.mkdir(parents=True, exist_ok=True)
    w = Path("../wosac")
    src = json.loads((w / "sources.json").read_text())
    info = {}
    for name in ("womd637", "womdee5", "local065"):
        b = (w / "reference" / (name+".pb")).read_bytes()
        assert sha256(b).hexdigest() == src[name]["reference_sha"]
        hist = (w / "inputs" / (name+".json")).read_bytes()
        assert sha256(hist).hexdigest() == src[name]["history_sha"]
        s = scenario_pb2.Scenario.FromString(b)
        only_map = scenario_pb2.Scenario()
        only_map.map_features.extend(s.map_features)
        g = geometry(only_map)
        assert g == geometry(s)
        assert all(len(x) == 2 for e in json.loads(g) for x in e)
        out = dest / (name+".edges.json")
        if out.exists():
            assert out.read_bytes() == g
        else:
            out.write_bytes(g)
        info[name] = dict(history_sha=sha256(hist).hexdigest(), edges_sha=sha256(g).hexdigest(),
                          static_only=True, lines=len(json.loads(g)))
    (dest / "audit.json").write_text(json.dumps(info, indent=2)+"\n")
    print(info, flush=True)


if __name__ == "__main__":
    main()
