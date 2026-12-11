"""Audit the fixed-reference edit and compare the two final videos at the target camera on CPU."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
CASES = ("keep", "delete_a9_qwen")
EVAL = range(104, 144)
CONTEXT = range(64, 185)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels(path, mode):
    with Image.open(path) as im:
        assert im.size == (832, 480)
        return np.array(im.convert(mode))


def region_mae(a, b, mask):
    assert mask.any()
    return float(np.abs(a[mask].astype(np.int16) - b[mask]).mean())


def audit():
    selected = load(HERE / "selected.json")
    checkpoint = selected["sha256"]
    root = HERE / "video_pilot" / checkpoint[:16]
    inputs = load(root / "inputs.json")
    finished = load(root / "qwen/all_complete.json")
    maps_dir = root / "edit_visibility_full"
    visibility = load(maps_dir / "visibility.json")
    repair_file = root / "edited_visibility/comparison.json"
    repair = load(repair_file)
    assert all(d["checkpoint_sha256"] == checkpoint for d in (inputs, finished, visibility, repair))
    assert finished["calls"] == 242 and finished["raws"] == list(CONTEXT)
    assert repair["visibility_sha256"] == sha(maps_dir / "visibility.json")
    digests = {(r["role"], r["raw"]): r["sha256"] for r in repair["metrics"]}
    assert set(digests) == {(role, raw) for role in ("source", "target") for raw in CONTEXT}
    outputs = {}
    for case in CASES:
        movie = root / "recam" / case / "formal50"
        proof = load(movie / "result.json")
        pair = root / "pairs" / case / "pair.json"
        spec = load(pair)
        assert proof["identity"]["pair_sha"] == sha(pair) and proof["identity"]["checkpoint_sha256"] == checkpoint
        assert spec["raw"] == list(CONTEXT) and spec["fps"] == 10 and spec["offset_m"] == 1
        assert proof["identity"]["steps"] == 50 and proof["identity"]["seed"] == 0
        assert proof["evaluate"] == list(EVAL) and sha(movie / "result.mp4") == proof["video_sha256"]
        if case == "delete_a9_qwen":
            assert spec["repair_manifest_sha256"] == sha(repair_file)
        outputs[case] = proof
    rows = []
    checked = set()
    unchanged_pixels = 0
    prev = None
    for row in sorted(inputs["rows"], key=lambda r: (r["raw"], r["role"])):
        raw, role = row["raw"], row["role"]
        assert (role, raw) not in checked
        prefix = f"{role}_raw{raw:03}"
        maps = visibility["observations"][f"{role}_{raw}"]["maps"]
        masks = {}
        for key in ("a9", "before_other", "after_other"):
            name = f"{prefix}_{key}.png"
            assert sha(maps_dir / name) == maps[name]
            masks[key] = pixels(maps_dir / name, "L")
        # The first writeback uses the stored byte mask. The second uses these
        # three ramps on the quantized visibility maps in repair_edit_mask.py.
        mask_name = row["names"]["mask"]
        assert sha(root / mask_name) == row["files"][mask_name]
        support = pixels(root / mask_name, "L") > 0
        support |= ((masks["a9"] > .25 * 255) & (masks["after_other"] > .35 * 255)
                    & (masks["before_other"] < .45 * 255))
        reference = (Path(row["reference_path"]) if role == "source" else root / row["names"]["delete"])
        reference_sha = row["reference_sha"] if role == "source" else row["files"][row["names"]["delete"]]
        assert sha(reference) == reference_sha
        native = pixels(reference, "RGB")
        corrected = root / "edited_visibility" / role / f"raw{raw:03}.png"
        assert sha(corrected) == digests[role, raw]
        qwen = pixels(corrected, "RGB")
        assert np.array_equal(native[~support], qwen[~support]), (raw, role)
        unchanged_pixels += int((~support).sum())
        checked.add((role, raw))
        if role != "target" or raw not in EVAL:
            continue
        regions = {"a9": masks["a9"] >= 128, "other": masks["before_other"] >= 128,
                   "outside_target_writeback": ~support}
        images = {"qwen": qwen}
        for case in CASES:
            images[case] = pixels(root / "recam" / case / "formal50/evaluation" / f"raw{raw:03}.png", "RGB")
            assert hashlib.sha256(images[case].tobytes()).hexdigest() == outputs[case]["frame_rgb_sha256"][raw - 64]
        row_metrics = dict(raw=raw, region_pixels={k: int(m.sum()) for k, m in regions.items()},
                           keep_delete_mae={k: region_mae(images[CASES[0]], images[CASES[1]], m)
                                            for k, m in regions.items()})
        if prev is not None:
            prev_images, prev_a9 = prev
            common = prev_a9 & regions["a9"]
            row_metrics["adjacent_a9_mae"] = {k: region_mae(image, prev_images[k], common)
                                               for k, image in images.items()}
        prev = images, regions["a9"]
        rows.append(row_metrics)
    assert checked == set(digests) and [r["raw"] for r in rows] == list(EVAL)
    means = {}
    for field in ("keep_delete_mae", "adjacent_a9_mae"):
        values = [r[field] for r in rows if field in r]
        means[field] = {k: float(np.mean([v[k] for v in values])) for k in values[0]}
    return dict(checkpoint_sha256=checkpoint, step=selected["step"], checked_qwen_inputs=len(checked),
                checked_outside_pixels=unchanged_pixels, changed_outside_writeback_pixels=0,
                video_sha256={k: v["video_sha256"] for k, v in outputs.items()}, mean=means, frames=rows,
                units="0-255 RGB MAE, mean of per-frame region means; binary pre-edit visibility >= 128/255",
                adjacent="39 unwarped consecutive pairs in the intersection of the two native A9 silhouettes")


if __name__ == "__main__":
    result = audit()
    destination = HERE / "video_pilot/video_metrics.json"
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(destination)
    print(result["checked_qwen_inputs"], result["mean"], flush=True)
