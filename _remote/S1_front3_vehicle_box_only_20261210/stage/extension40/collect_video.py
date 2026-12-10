"""Retrieve selected video evidence and verify it against the bound scene checkpoint."""

import argparse
import hashlib
import io
import json
from pathlib import PurePosixPath
import re
import subprocess
import tarfile

import numpy as np
from PIL import Image, ImageDraw

from deliver import D, REPORT, ROOT, SSH, bounded_path, digest, emit, read_remote, write


RAWS = range(104, 144)
PILOT = (104, 119, 143)
SIZE = (832, 480)
ROLES = ("source", "target")


def transfer(remote, local, expected):
    """Only named images and clips may enter the archive stream."""
    wanted = {}
    for name, hash_value in expected.items():
        path = PurePosixPath(name)
        assert not path.is_absolute() and ".." not in path.parts and path.suffix in (".png", ".mp4")
        assert re.fullmatch(r"[a-zA-Z0-9_/.-]+", name)
        candidate = local / name
        if not candidate.is_file() or digest(candidate.read_bytes()) != hash_value:
            wanted[name] = hash_value
    if not wanted:
        return
    command = f"cd {bounded_path(remote)} && tar -chf - --no-recursion --verbatim-files-from -T -"
    with subprocess.Popen([*SSH, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as task:
        task.stdin.write(("\n".join(wanted) + "\n").encode("ascii"))
        task.stdin.close()
        seen = set()
        with tarfile.open(fileobj=task.stdout, mode="r|") as archive:
            for item in archive:
                assert item.isfile() and item.name in wanted and item.name not in seen
                limit = 2_000_000 if item.name.endswith(".png") else 100_000_000
                assert 0 < item.size < limit
                blob = archive.extractfile(item).read()
                assert digest(blob) == wanted[item.name]
                if item.name.endswith(".png"):
                    with Image.open(io.BytesIO(blob)) as img:
                        assert img.format == "PNG" and img.size == SIZE and img.mode in ("RGB", "L")
                        img.load()
                write(local / item.name, blob)
                seen.add(item.name)
        assert not task.stdout.read().strip(b"\x00") and task.wait(timeout=45) == 0 and seen == set(wanted)


def png_metadata(remote, names):
    commands = ["cd " + bounded_path(remote), "sha256sum -- " + " ".join(names)]
    assert all(re.fullmatch(r"[a-zA-Z0-9_/.-]+\.png", s) and ".." not in PurePosixPath(s).parts for s in names)
    answer = subprocess.check_output([*SSH, " && ".join(commands)], stdin=subprocess.DEVNULL, timeout=50).decode("ascii")
    actual = {name: sha for sha, name in (line.split() for line in answer.splitlines())}
    assert actual.keys() == set(names) and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in actual.values())
    return actual


def scene():
    selected = json.loads(read_remote(ROOT/"selected.json"))
    sha = selected["sha256"]
    assert re.fullmatch(r"[0-9a-f]{64}", sha)
    remote = ROOT/"video_pilot"/sha[:16]
    local = D/"video_review"/sha[:16]
    inputs = json.loads(read_remote(remote/"inputs.json"))
    assert inputs["checkpoint_sha256"] == sha and inputs["step"] == selected["step"]
    views = {(r["role"], r["raw"]): r for r in inputs["rows"]}
    assert set(views) == {(role, raw) for role in ROLES for raw in range(64, 185)}
    return selected, remote, local, views


def pilot(selected, remote, local, views):
    completion = json.loads(read_remote(remote/"qwen/pilot_complete.json"))
    smoke_bytes = read_remote(remote/"qwen_smoke.json", optional=True)
    smoke = json.loads(smoke_bytes) if smoke_bytes else None
    assert completion["calls"] == 6 and completion["raws"] == list(PILOT)
    assert completion["checkpoint_sha256"] == selected["sha256"]
    if smoke:
        assert smoke["real_inference_seconds"] >= 600
    expected = {}
    edited = [f"edited/{role}/raw{raw:03}.png" for role in ROLES for raw in PILOT]
    expected.update(png_metadata(remote, edited))
    for role in ROLES:
        for raw in PILOT:
            row = views[role, raw]
            expected.update({row["names"][k]: row["files"][row["names"][k]] for k in ("delete", "keep", "mask")})
            if role == "source":
                expected[f"pairs/keep/source/raw{raw:03}.png"] = row["reference_sha"]
    transfer(remote, local, expected)
    sheet = Image.new("RGB", (4*416, 6*263 + 31), "#101b28")
    labels = ImageDraw.Draw(sheet)
    stats = []
    for index, (role, raw) in enumerate((role,raw) for raw in PILOT for role in ROLES):
        row = views[role,raw]
        stem = f"raw{raw:03}.png"
        background = (f"pairs/keep/source/{stem}" if role == "source" else row["names"]["delete"])
        before = f"pairs/keep/source/{stem}" if role == "source" else row["names"]["keep"]
        panels = (before, row["names"]["delete"], f"edited/{role}/{stem}", row["names"]["mask"])
        y = index * 263 + 31
        for col, name in enumerate(panels):
            with Image.open(local/name) as source:
                sheet.paste(source.convert("RGB").resize((416, 240)), (416 * col, y))
        labels.text((9, y+242), f"raw{raw:03} · {role}", fill="#e3ecf6")
        mask = np.asarray(Image.open(local/panels[-1]))
        original = np.asarray(Image.open(local/background).convert("RGB"))
        result = np.asarray(Image.open(local/panels[2]).convert("RGB"))
        assert mask.shape == original.shape[:2]
        outside = int(np.any(result[mask==0] != original[mask==0], axis=1).sum())
        assert outside == 0
        diff = np.abs(result.astype(np.int16)-original.astype(np.int16))
        stats.append(dict(raw=raw,role=role,edited_pixels=int((mask>0).sum()),changed_outside_mask=outside,
                          inside_mask_mae=float(diff[mask>0].mean()) if mask.any() else 0))
    for col, name in enumerate(("Keep", "Native deletion", "Qwen writeback", "Edit mask")):
        labels.text((416*col+9, 9), name, fill="#e3ecf6")
    sheet.save(local/"qwen_pilot.jpg", quality=91)
    emit(REPORT/"continuation/qwen_pilot_delivery.json",
         dict(checkpoint_sha256=selected["sha256"], frames=stats, smoke=smoke, verified_files=len(expected)))
    print(local/"qwen_pilot.jpg", flush=True)


def formal(selected, remote, local, views, case):
    folder = f"recam/{case}/formal50"
    proof = json.loads(read_remote(remote/f"{folder}/result.json"))
    assert proof["identity"]["checkpoint_sha256"] == selected["sha256"]
    assert proof["identity"]["steps"] == 50 and proof["identity"]["case"] == case
    assert proof["evaluate"] == list(RAWS) and len(proof["frame_rgb_sha256"]) == proof["decoded_frames"] == 121
    names = [f"{folder}/evaluation/raw{raw:03}.png" for raw in RAWS]
    if case == "delete_a9_qwen":
        pair = read_remote(remote/f"pairs/{case}/pair.json")
        assert digest(pair)==proof["identity"]["pair_sha"]
        assert json.loads(pair)["source_processing"]=="per_frame_qwen_with_visibility_corrected_mask"
        names.extend(f"edited_visibility/target/raw{raw:03}.png" for raw in RAWS)
    expected = png_metadata(remote, names)
    expected[f"{folder}/result.mp4"] = proof["video_sha256"]
    for raw in RAWS:
        row = views["target", raw]
        expected.update({row["names"][k]: row["files"][row["names"][k]] for k in ("keep", "delete")})
    transfer(remote, local, expected)
    for raw in RAWS:
        with Image.open(local/f"{folder}/evaluation/raw{raw:03}.png") as img:
            assert hashlib.sha256(np.asarray(img.convert("RGB")).tobytes()).hexdigest() == proof["frame_rgb_sha256"][raw-64]
    video = local/f"{folder}/result.mp4"
    clip = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
               "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(video)]))["streams"][0]
    assert (clip["width"],clip["height"],clip["avg_frame_rate"],clip["nb_read_frames"]) == (832,480,"10/1","121")
    emit(REPORT/"continuation"/f"video_{case}_delivery.json",
         dict(checkpoint_sha256=selected["sha256"], step=selected["step"], result=proof,
              verified_hashes=expected, verified_video=clip))
    print(video, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("delivery", choices=("pilot", "keep", "delete_a9_qwen"))
    args = cli.parse_args()
    bundle = scene()
    if args.delivery == "pilot":
        pilot(*bundle)
    else:
        formal(*bundle,args.delivery)
