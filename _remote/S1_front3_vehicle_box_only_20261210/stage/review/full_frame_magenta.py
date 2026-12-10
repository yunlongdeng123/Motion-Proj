"""Check the saved raw044 and raw049 front-camera images beyond their original diagnostic regions."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label


def read_mask(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        assert image.size == (480, 320) and image.mode == "RGB"
        rgb = np.asarray(image, dtype=np.int16)
    mask = np.minimum(rgb[..., 0], rgb[..., 2]) - rgb[..., 1] > 15
    return mask, hashlib.sha256(data).hexdigest()


def scan(folder, row):
    masks = {}
    hashes = {}
    for name in ("actual", "control", "trial"):
        masks[name], hashes[name] = read_mask(folder / row[name])
    extra = masks["trial"] & ~masks["actual"]
    components, count = label(extra, structure=np.ones((3, 3), dtype=bool))
    if not count:
        largest = None
    else:
        sizes = np.bincount(components.ravel())
        component = int(sizes[1:].argmax()) + 1
        pixels = components == component
        y, x = np.nonzero(pixels)
        largest = {
            "pixels": int(sizes[component]),
            "xyxy_exclusive": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
            "centroid_xy": [float(x.mean()), float(y.mean())],
            "strong_at_same_pixels": {name: int(np.count_nonzero(mask & pixels)) for name, mask in masks.items()},
        }
    return {
        "sha256": hashes,
        "whole_frame_strong_pixels": {name: int(mask.sum()) for name, mask in masks.items()},
        "strong_pixels_absent_in_actual": {name: int(np.count_nonzero(masks[name] & ~masks["actual"])) for name in ("control", "trial")},
        "largest_trial_component_absent_in_actual": largest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    scores = json.loads((folder / "paired_scores.json").read_bytes())
    assert scores["reference_step"] == 10000 and scores["step"] == 20000
    rows = {r["raw"]: r for r in scores["rows"] if r["camera"] == "CAM_FRONT" and r["raw"] in (44, 49)}
    assert set(rows) == {44, 49}
    result = {
        "control_step": scores["reference_step"], "trial_step": scores["step"],
        "checkpoint_sha256": scores["training_checkpoint"],
        "scope": "two rectified 480x320 full RGB frames, CAM_FRONT",
        "strong_magenta": "min(R,B) - G > 15, using 0..255 RGB levels and signed arithmetic",
        "component": "8-connected pixels strong in trial and below or equal to threshold in actual",
        "frames": {str(raw): scan(folder, row) for raw, row in rows.items()},
    }
    target = folder / "full_frame_magenta.json"
    pending = target.with_suffix(".tmp")
    pending.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    pending.replace(target)


if __name__ == "__main__":
    main()
