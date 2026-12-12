"""Verify first-pass metrics against the independent r1 CPU replay on site."""
from run_metrics import FILES, HERE, audit, inventory, read, require, sha, write
from statistics import mean


def main():
    replay = HERE / "r1"
    other = read(replay / "eligibility.json")
    cases = inventory(HERE.parent / "loop/r1")
    require(set(cases) == {"recam", "native", "brake", "yield", "blind", "oracle"}, "r1 scope")
    original = audit(HERE, cases, other["sdk_2025_config"])
    checked = audit(replay, cases, other["sdk_2025_config"])
    require(all(other[key] == value for key, value in checked.items()), "invalid replay receipt")
    require(original["cases"] == checked["cases"], "metric summaries differ")
    agreement = {}
    for name in FILES:
        a = read(HERE / name)
        b = read(replay / name)
        times = [a.pop("wall_s", None), b.pop("wall_s", None)]
        require(a == b, f"non-timing field changed in {name}")
        agreement[name] = dict(non_timing_identical=True, wall_seconds=times,
                               first_sha256=sha(HERE / name), replay_sha256=sha(replay / name))
    fixed = read(HERE / "worldlens_camera.json")
    require(fixed["runner_sha256"] == sha(HERE / "worldlens.py"), "camera script mismatch")
    require(fixed["device"] == "cpu" and fixed["official_benchmark_score"] is None, "camera scope")
    require(len(fixed["same_camera"]) == 3, "expected three physical cameras")
    png_checks = []
    for by_stream in fixed["same_camera"].values():
        require(set(by_stream) == {"source", "condition", "recam"}, "missing camera stream")
        for item in by_stream.values():
            require(item["frames"] == item["file_count"] == 199, "missing camera frames")
            png_checks.append(item["max_error_vs_native_first_png"])
    require(max(png_checks) < 1e-4, "CLIP adapter")
    for label, pair in fixed["paired_199"].items():
        require(abs(mean(x["native_ts"] for x in pair["by_camera"].values()) - pair["native_ts"]) < 1e-7,
                f"WorldLens TS mean for {label}")
    snapshot = dict(status="PASS", official_leaderboard_scores=None, r1_replay=agreement,
                    replay_receipt_sha256=sha(replay / "eligibility.json"),
                    replay_total_s=other["wall_s"], verify_script_sha256=sha(__file__),
                    same_camera=dict(streams=len(png_checks), frames=199*len(png_checks),
                                     first_png_native_clip_checks=len(png_checks),
                                     max_abs_embedding_error=max(png_checks),
                                     sha256=sha(HERE / "worldlens_camera.json")),
                    logged_states=sum(x["states"] for x in cases.values()),
                    future_steps=original["future_steps"], loop_views=original["views_checked"],
                    max_unsigned_rect_gap_abs_error_m=max(
                        row["rectangular_gap_sdk_vs_geos_abs_m"] for row in original["cases"].values()))
    original.update(run="r1", replay=snapshot)
    write(HERE / "eligibility.json", original)
    print("PASS", sha(HERE / "eligibility.json"), snapshot)


if __name__ == "__main__":
    main()
