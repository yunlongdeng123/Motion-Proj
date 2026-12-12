"""从已完成实验提取展示资产，不调用模型、不改动实验文件。"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    site = Path(__file__).resolve().parents[1]
    research = args.workspace / "deliverables/research"
    full = research / "S1_full_scene_retrain_20261206"
    fixed = research / "S1_fixed_reference_108_complete_20261205"
    loop = research / "hugsim_alignment_20261206"
    bev = research / "driving_bev_pre_gpu_20261206"
    sources = []

    def copy(source, destination, experiment):
        target = site / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        sources.append({"asset": destination, "experiment": experiment,
                        "source": str(source.relative_to(research)).replace("\\", "/")})
        return destination

    full_id = "S1_full_scene_retrain_20261206"
    examples = []
    selected = [(119, "CAM_FRONT", "s1", "路口 · 前视", "最佳 S1"),
                (194, "CAM_FRONT", "s1", "路口 · 后续时刻", "最佳 S1"),
                (119, "CAM_FRONT_LEFT", "added5k", "街景 · 左前视", "三前视联合 5K"),
                (194, "CAM_FRONT_RIGHT", "added5k", "街景 · 右前视", "三前视联合 5K")]
    for raw, camera, model, label, version in selected:
        filename = f"{raw:03d}_yaw+0_{camera}.png"
        stem = f"{raw:03d}-{camera.lower()}"
        examples.append({"id": stem, "label": label, "raw": raw, "camera": camera,
                         "version": version,
                         "ours": copy(full / "results" / model / filename,
                                      f"assets/comparison/{stem}-ours.png", full_id),
                         "baseline": copy(full / "results/hugsim" / filename,
                                          f"assets/comparison/{stem}-hugsim.png", full_id)})

    edits = []
    for raw in [29, 114, 119]:
        frame = {"raw": raw, "label": f"{raw:03d}"}
        for field in ["joint", "delete_a9"]:
            frame[field] = copy(fixed / f"frames/{raw:03d}/{field}.png",
                                f"assets/editing/{raw:03d}-{field}.png", fixed.name)
        frame["native"] = copy(fixed / f"native_frames/{raw:03d}/joint.png",
                               f"assets/editing/{raw:03d}-native.png", fixed.name)
        edits.append(frame)

    archive = json.loads((loop / "data.json").read_text("utf-8"))
    replay = {"model": "LTF", "scene": "scene-065", "traffic": "replay",
              "version": "三摄外观与局部编辑版 · 2026-12-05",
              "duration_s": 6, "branches": {}}
    for case in ["native", "delete_a9", "move_a9"]:
        episode = next(e for e in archive["episodes"]
                       if e["run"] == "formal_r1" and e["phase"] == "formal"
                       and e["backend"] == "multiview" and e["model"] == "ltf"
                       and e["traffic"] == "replay" and e["case"] == case)
        record = json.loads((bev / f"cases/multiview_ltf_replay_{case}.json").read_text("utf-8"))
        assert record["kind"] == "recorded_model_closed_loop"
        assert not record["contacts"] and episode["duration_s"] > 5.99
        origin = record["frames"][0]["t"]
        branch = {"name": {"native": "原始场景", "delete_a9": "删除目标", "move_a9": "移动目标"}[case],
                  "run": episode["name"], "end_reason": episode["end_reason"],
                  "frames": [{"t": round(f["t"] - origin, 3), "ego": f["ego"]} for f in record["frames"]],
                  "decisions": [{"t": round(f["t"] - origin, 3), "plan": f["plan"]}
                                for f in record["decisions"]]}
        if case == "native":
            branch["observations"] = [
                {"t": round(f["t"] - origin, 3),
                 "image": copy(loop / f["image"], f"assets/loop/native-{i:02d}.png", loop.name)}
                for i, f in enumerate(episode["frames"])]
        else:
            effect = next(e for e in archive["counterfactual_effects"]
                          if e["run"] == "formal_r1" and e["backend"] == "multiview"
                          and e["model"] == "ltf" and e["traffic"] == "replay" and e["case"] == case)
            branch["common_decision_max_difference_m"] = effect["max_executed_trajectory_difference_m"]
            branch["prefix_pose_max_m"] = effect["prefix_pose_max_m"]
            branch["first_changed_observation_frame"] = effect["first_changed_observation_frame"]
        replay["branches"][case] = branch

    parent_metrics = json.loads((full / "results/s1/metrics.json").read_text("utf-8"))
    new_metrics = json.loads((full / "results/added5k/metrics.json").read_text("utf-8"))
    metrics = []
    for cam, name in [("CAM_FRONT_LEFT", "左前视"), ("CAM_FRONT_RIGHT", "右前视")]:
        a = parent_metrics["cameras"][cam]
        b = new_metrics["cameras"][cam]
        metrics.append({"camera": name, "before_psnr": a["psnr"], "after_psnr": b["psnr"],
                        "before_lpips": a["lpips"], "after_lpips": b["lpips"]})
    assert new_metrics["real_camera_rows"] == 177
    assert len(json.loads((fixed / "collection.json").read_text("utf-8"))["frame_ids"]) == 108
    data = {"updated": "2026-12-06", "comparison": examples, "edits": edits,
            "metrics": metrics, "loop": replay}
    (site / "data.js").write_text("window.SHOWCASE = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", "utf-8")
    provenance = {"updated": data["updated"], "selection": "精选原始实验输出；原机位；不包含偏移压力组",
                  "comparison": "同场景、物理相机位姿、内参、时刻；各方法保留自身训练预算",
                  "editing": "固定参考 C 图像域编辑；119 为既有认可参考帧",
                  "closed_loop": "已归档 GPU 神经策略闭环；背景交通采用日志回放",
                  "metrics": {"side_views": metrics, "evaluation_timestamps": 59,
                              "evaluation_images": 177, "fixed_reference_frames": 108,
                              "completed_formal_episodes": 72, "formal_policy_forwards": 1008},
                  "sources": sources,
                  "code": {
                      "reconstruction": "https://github.com/yunlongdeng123/Motion-Proj/tree/982416f2929a5fc82c71cee6d0c1b33885286aef",
                      "editing": "https://github.com/yunlongdeng123/Motion-Proj/tree/23b1bbf2c7fa487756016a96168ceb687bd03f76",
                      "closed_loop": "https://github.com/yunlongdeng123/Motion-Proj/tree/c31e13c81a32597cdc1bc58e8e77212ccdc196a9",
                      "hugsim": "https://github.com/hyzhou404/HUGSIM"}}
    # The asset refresh only regenerates the archived gallery and LTF playback.
    path = site / "results.json"
    if path.exists():
        published = json.loads(path.read_text("utf-8"))
        published.update(sources=sources)
        published.setdefault("metrics", {}).update(provenance["metrics"])
        provenance.update(published)
    (site / "results.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(f"Prepared {len(sources)} original image assets; 4 paired views, 3 edit examples, 3 recorded branches.")


if __name__ == "__main__":
    main()
