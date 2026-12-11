"""Decode both delivered MP4s into frame-exact local playback assets and verify the evaluation PNGs."""

import hashlib
import io
import json
import subprocess

import numpy as np
from PIL import Image

from deliver import D, REPORT, digest, emit, read, write


HERE = REPORT / "continuation"
CASES = ("keep", "delete_a9_qwen")
WIDTH, HEIGHT = 832, 480
CONTEXT = range(64, 185)
EVAL = range(104, 144)


def decode(case, media, selected):
    delivery = read(HERE / f"video_{case}_delivery.json")
    proof = delivery["result"]
    assert selected["sha256"] == delivery["checkpoint_sha256"] == proof["identity"]["checkpoint_sha256"]
    assert proof["identity"]["case"] == case and proof["evaluate"] == list(EVAL)
    for name, expected in delivery["verified_hashes"].items():
        assert digest((media / name).read_bytes()) == expected, name
    original = media / "recam" / case / "formal50"
    clip = original / "result.mp4"
    assert digest(clip.read_bytes()) == proof["video_sha256"]
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time",
        "-of", "json", str(clip)]))
    assert info["streams"] == [{"width": WIDTH, "height": HEIGHT, "avg_frame_rate": "10/1"}]
    pts = [float(f["best_effort_timestamp_time"]) for f in info["frames"]]
    assert len(pts) == len(CONTEXT) and all(abs(t-i/10) < 1e-6 for i,t in enumerate(pts))
    target = media / "decoded_mp4" / case
    target.mkdir(parents=True, exist_ok=True)
    frames = []
    codec_error = []
    size = WIDTH * HEIGHT * 3
    with subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(clip),
                           "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                           "-f", "rawvideo", "pipe:1"], stdout=subprocess.PIPE) as decoder:
        for i, raw in enumerate(CONTEXT):
            data = decoder.stdout.read(size)
            assert len(data) == size
            image = Image.frombytes("RGB", (WIDTH, HEIGHT), data)
            path = target / f"raw{raw:03}.png"
            if path.exists():
                with Image.open(path) as existing:
                    assert existing.mode == "RGB" and existing.size == image.size and existing.tobytes() == data
            else:
                buf = io.BytesIO()
                image.save(buf, format="PNG", compress_level=2)
                write(path, buf.getvalue())
            frames.append(dict(raw=raw, pts=pts[i], rgb_sha256=hashlib.sha256(data).hexdigest()))
            if raw in EVAL:
                with Image.open(original / "evaluation" / path.name) as native:
                    assert native.size == image.size and digest(native.convert("RGB").tobytes()) == proof["frame_rgb_sha256"][i]
                    codec_error.append(float(np.abs(np.asarray(native, dtype=np.int16) - np.asarray(image)).mean()))
        assert decoder.stdout.read(1) == b"" and decoder.wait(timeout=30) == 0
    return dict(mp4_sha256=proof["video_sha256"], frames=frames, fps=10, size=[WIDTH, HEIGHT],
                independent_evaluation_pngs=len(codec_error), max_codec_rgb_mae=max(codec_error))


def portable_frames(media):
    """One small sheet per timestamp lets the Git copy scrub without the local PNG archive."""
    width, height = 520, 300
    records = []
    for raw in CONTEXT:
        name = f"raw{raw:03}.png"
        paths = [media / "decoded_mp4" / case / name for case in CASES]
        if raw in EVAL:
            paths.extend(media / "recam" / case / "formal50/evaluation" / name for case in CASES)
            paths.extend([media / "target" / f"raw{raw:03}_keep.png",
                          media / "edited_visibility/target" / name, media / "target" / f"raw{raw:03}_delete.png"])
        sheet = Image.new("RGB", (width * 2, height * ((len(paths) + 1) // 2)))
        for i, path in enumerate(paths):
            with Image.open(path) as img:
                assert img.size == (WIDTH, HEIGHT)
                sheet.paste(img.resize((width, height), Image.Resampling.LANCZOS),
                            (width * (i % 2), height * (i // 2)))
        buf = io.BytesIO()
        sheet.save(buf, format="WEBP", quality=80, method=3)
        relative = f"preview/raw{raw:03}.webp"
        blob = buf.getvalue()
        write(media / relative, blob)
        records.append(dict(raw=raw, file=relative, bytes=len(blob), sha256=digest(blob)))
    return dict(tile_size=[width, height], frames=records,
                tile_order=["clip_keep","clip_edit","keep","edit","native","qwen","deleted"])


def portable_native(selected):
    folder = f"step_{selected['step']:06}"
    root = D / "three_view" / folder
    manifest = read(HERE / f"{folder}.json")
    assert manifest["sha256"] == selected["sha256"] and len(manifest["frames"]) == 199
    for i, row in enumerate(manifest["frames"]):
        assert row["raw"] == i and digest((root / row["file"]).read_bytes()) == row["sha256"]
    output = root / "three_view_preview.mp4"
    tmp = root / "three_view_preview.building.mp4"
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-framerate","10","-start_number","0","-i",
                    str(root/"raw%03d.png"),"-frames:v","199","-c:v","libx264","-crf","20","-g","10","-bf","0",
                    "-pix_fmt","yuv420p","-threads","3","-movflags","+faststart",str(tmp)],check=True)
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                  "-show_entries","stream=width,height,avg_frame_rate,nb_read_frames,duration","-of","json",str(tmp)]))["streams"][0]
    assert (info["width"],info["height"],info["avg_frame_rate"],info["nb_read_frames"]) == (1440,320,"10/1","199")
    assert abs(float(info["duration"])-19.9)<1e-6
    tmp.replace(output)
    return dict(file=f"s1_three_view_media/{folder}/{output.name}", sha256=digest(output.read_bytes()),
                bytes=output.stat().st_size, cameras=manifest["cameras"], frames=199, fps=10)


if __name__ == "__main__":
    selected = read(HERE / "selected.json")
    media = D / "video_review" / selected["sha256"][:16]
    data = {case: decode(case, media, selected) for case in CASES}
    emit(HERE / "video_frames.json", dict(checkpoint_sha256=selected["sha256"], cases=data,
                                          portable=portable_frames(media), three_view_preview=portable_native(selected)))
    print([(k, len(v["frames"]), v["max_codec_rgb_mae"]) for k, v in data.items()], flush=True)
