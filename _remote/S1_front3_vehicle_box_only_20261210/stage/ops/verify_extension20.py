"""CPU checks for cross-step labels, genuine parent identities and interrupted-run accounting."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import queue20
from extend20_entry import compiler
from run_front3 import ROOT, read, sha, write

sys.path.insert(0, str(ROOT / "review"))
from compare_extension import build as compare, KEYS
from paired_report import build as same_step


def check_report(temp):
    png = ROOT / "tmp/review_transfer_check/trial/039_CAM_FRONT_LEFT.png"
    sha_file = sha(png)
    assert sha_file == "a68d77219f463a71dfd1d1d2a43f419f05c2a291a3e7045e8c266a7b6f2f6831"
    ten, twenty = temp / "ten", temp / "twenty"
    for area, arm, step, db, id_ in [(ten, "control", 10000, 20., "baseline-fixture"),
                                     (ten, "trial", 10000, 22., "filtered10-fixture"),
                                     (twenty, "trial", 20000, 23., "filtered20-fixture")]:
        dst = area / arm
        dst.mkdir(parents=True)
        for name in ("render.png", "actual.png"):
            (dst / name).symlink_to(png)
        samples = []
        for raw, cam in sorted(KEYS):
            row = dict(raw=raw, camera=cam, actual_sha256=sha_file, valid_pixels=100, valid_psnr_db=db, image="render.png", actual="actual.png")
            if (raw, cam) in ((44, "CAM_FRONT"), (49, "CAM_FRONT")):
                row["artifact_region"] = {"strong_magenta_pixels": 1, "region_mae_gray": 2.}
            if (raw, cam) in ((39, "CAM_FRONT_LEFT"), (119, "CAM_FRONT_LEFT")):
                row["background_region"] = {"mae": 1., "measured_mae": 2.}
            samples.append(row)
        write(dst / "manifest.json", {"binding": {"step": step, "source_checkpoint_sha256": id_}, "rows": samples})
        write(area / f"geometry_{arm}.json", {"checkpoint_sha256": id_, "regions": {"central": {"static_nearer_than_5m_alpha_t": .2}}})
    same_step(ten)
    compare(ten, twenty, "filtered10-fixture", 20000)
    scores = read(twenty / "paired_scores.json")
    assert scores["step"] == 20000 and scores["reference_step"] == 10000 and scores["summary"]["all"]["delta_db"] == 1.
    assert len(scores["rows"]) == 117 and scores["training_checkpoint"] == {"control": "filtered10-fixture", "trial": "filtered20-fixture"}
    html = (twenty / "index.html").read_text()
    assert "车辆框过滤版 · 10K" in html and "车辆框过滤版 · 20,000 步" in html and "<figcaption>三摄 S1 基线" not in html
    # Keep only this deliberately synthetic HTML/JSON for the Windows browser test.
    fixture = ROOT / "tmp/extension20_browser_fixture"
    fixture.mkdir(exist_ok=True)
    for name in ("index.html", "paired_scores.json"):
        (fixture / name).write_bytes((twenty / name).read_bytes())
    return sha(twenty / "index.html")


def check_recovery(temp):
    parent = temp / "parent.pt"
    parent.write_bytes(b"CPU fixture, no model")
    bound = dict(path=str(parent), sha256=sha(parent))
    write(parent.with_suffix(".pt.json"), {"status": "COMPLETE_STATE_SAVED", "step": 10000, "method": "SH",
                                          "bytes": parent.stat().st_size, "sha256": bound["sha256"]})
    runner = compiler()
    runner.PARENT_CHECKPOINT, runner.PARENT_SHA = parent, bound["sha256"]
    opts = SimpleNamespace(mode="formal", until=20000, resume=parent, resume_sha256=None, anchor=None, min_seconds=0.)
    assert runner.verify_resume(opts) == (parent, bound["sha256"], 10000)
    opts.resume_sha256 = "0" * 64
    try:
        runner.verify_resume(opts)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong parent digest accepted")
    a, b = [temp / "runs" / n / "formal_10k_to_20k" for n in ("twenty_a", "twenty_b")]
    (a / "rolling").mkdir(parents=True)
    b.mkdir(parents=True)
    anchor = a / "rolling/step_015000.pt"
    anchor.write_bytes(b"CPU rolling fixture")
    write(anchor.with_suffix(".pt.json"), {"step": 15000, "bytes": anchor.stat().st_size, "sha256": sha(anchor)})
    for start, end, mode, model, run in [(10000, 15113, "formal", parent, a), (15000, 20000, "formal-recovery", anchor, b)]:
        write(run / "continuation_entry.json", {"ten_k_sha256": bound["sha256"], "mode": mode, "start_step": start,
                                              "resume": str(model), "resume_sha256": sha(model)})
        with (run / "steps.jsonl").open("w") as stream:
            for step in range(start + 1, end + 1):
                stream.write(json.dumps({"step": step}) + "\n")
    with patch.object(queue20, "ROOT", temp):
        assert queue20.recover_point(a.parent, bound["sha256"]) == (anchor, sha(anchor))
        merged = queue20.finished_history(b, bound)
    assert [r["step"] for r in merged] == list(range(10001, 20001))


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT / "tmp") as tmp:
        path = Path(tmp)
        html_sha = check_report(path)
        check_recovery(path)
    write(ROOT / "checks/extension20_cpu.json", {"status": "PASS_EXTENSION_CPU_WIRING", "fixture": True,
          "paired_reference_step": 10000, "target_step": 20000, "heldout_frame_keys": 117,
          "wrong_parent_rejected": True, "rolling_fixture_start": 15000, "discarded_unsaved_fixture_updates": 113,
          "unique_formal_steps_after_fixture_recovery": 10000, "test_viewer_sha256": html_sha,
          "actual_extension_training_or_rendering": 0})
    print("PASS_EXTENSION_CPU_WIRING")
