"""Compare two actual milestones of the same filtered S1 run using the frozen frame viewer."""
import argparse
import json
from pathlib import Path
import statistics

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
KEYS = {(raw, camera) for raw in range(4, 199, 5) for camera in CAMERAS}


def read(path):
    return json.loads(path.read_bytes())


def put(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def build(parent, output, ten_k_sha, step):
    assert 10000 < step <= 20000
    for name, target in {"control": parent / "trial", "geometry_control.json": parent / "geometry_trial.json"}.items():
        local = output / name
        if not local.exists():
            local.symlink_to(target.resolve(strict=True), target_is_directory=target.is_dir())
        assert local.resolve(strict=True) == target.resolve(strict=True)
    arms = {k: read(output / k / "manifest.json") for k in ("control", "trial")}
    assert arms["control"]["binding"]["step"] == 10000
    assert arms["trial"]["binding"]["step"] == step
    assert arms["control"]["binding"]["source_checkpoint_sha256"] == ten_k_sha
    index = {k: {(r["raw"], r["camera"]): r for r in m["rows"]} for k, m in arms.items()}
    assert all(set(index[k]) == KEYS and len(arms[k]["rows"]) == 117 for k in arms)
    geometry = {}
    for k in arms:
        g = read(output / f"geometry_{k}.json")
        assert g["checkpoint_sha256"] == arms[k]["binding"]["source_checkpoint_sha256"]
        geometry[k] = g["regions"]["central"]
    rows = []
    for key in sorted(KEYS):
        a, b = (index[k][key] for k in ("control", "trial"))
        assert a["actual_sha256"] == b["actual_sha256"] and a["valid_pixels"] == b["valid_pixels"]
        row = dict(raw=key[0], camera=key[1], actual="trial/" + b["actual"],
                   control="control/" + a["image"], trial="trial/" + b["image"],
                   control_db=a["valid_psnr_db"], trial_db=b["valid_psnr_db"],
                   delta_db=b["valid_psnr_db"] - a["valid_psnr_db"],
                   control_region=a.get("artifact_region", a.get("background_region")),
                   trial_region=b.get("artifact_region", b.get("background_region")))
        assert all((output / row[k]).is_file() for k in ("actual", "control", "trial"))
        rows.append(row)
    summary = {}
    for group in ("all", *CAMERAS):
        items = [r for r in rows if group == "all" or r["camera"] == group]
        summary[group] = {k: statistics.mean(r[k] for r in items) for k in ("control_db", "trial_db", "delta_db")}
        summary[group].update(views=len(items), improved=sum(r["delta_db"] > 0 for r in items),
                              regressed=sum(r["delta_db"] < 0 for r in items))
    result = dict(step=step, reference_step=10000, comparison="same filtered run, later training step",
                  training_checkpoint={k: m["binding"]["source_checkpoint_sha256"] for k, m in arms.items()},
                  geometry=geometry, summary=summary, rows=rows)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    head, separator, script = (parent / "index.html").read_text(encoding="utf-8").partition("<script>const d=")
    old_data, tail_marker, tail = script.partition(",el=id=>document.getElementById(id);")
    assert separator and tail_marker and json.loads(old_data)["training_checkpoint"]["trial"] == ten_k_sha
    head_terms = {
        "<figcaption>三摄 S1 基线</figcaption>": "<figcaption>车辆框过滤版 · 10K</figcaption>",
        "<figcaption>仅增加采集帧车辆框过滤</figcaption>": f"<figcaption>车辆框过滤版 · {step:,} 步</figcaption>",
        "<th>基线</th><th>车辆框版</th>": f"<th>车辆框版 10K</th><th>车辆框版 {step:,} 步</th>",
        "<span>相同三摄日程</span>": "<span>10K 完整状态接续训练</span>",
    }
    for original, new in head_terms.items():
        assert head.count(original) == 1
        head = head.replace(original, new)
    title = "'三摄 S1 · '+d.step/1000+'K 逐帧对比'"
    assert tail.count(title) == 1
    tail = tail.replace(title, "'车辆框过滤版 · 10K 与 '+d.step.toLocaleString()+' 步'")
    put(output / "paired_scores.json", payload + "\n")
    put(output / "index.html", head + separator + payload + tail_marker + tail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ten-k-sha", required=True)
    p.add_argument("--step", type=int, required=True)
    args = p.parse_args()
    build(args.parent, args.output, args.ten_k_sha, args.step)
