"""Recompute full-frame RGB scores from the published pixels and summarize diagnostic regions."""
from statistics import median
import numpy as np
from PIL import Image


def rgb(path):
    with Image.open(path) as image:
        assert image.mode == "RGB" and image.size == (480, 320)
        return np.asarray(image, dtype=np.float64)


def inspect(folder, data, manifests):
    peak_error = 0.
    grouped = {key: [] for key in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")}
    focal = []
    for row in data["rows"]:
        key = row["raw"], row["camera"]
        grouped[key[1]].append(row["delta_db"])
        gt = rgb(folder / row["actual"])
        for name in ("control", "trial"):
            image = rgb(folder / row[name])
            mse = np.square(image - gt).mean()
            db = -10 * np.log10(max(mse / 255.**2, 1e-12))
            entry = manifests[name][key]
            peak_error = max(peak_error, abs(float(db) - entry["full_psnr_db"]))
            roi = entry.get("background_region")
            if roi:
                x0, y0, x1, y1 = roi["xyxy"]
                mae = float(np.abs(image[y0:y1, x0:x1] - gt[y0:y1, x0:x1]).mean())
                assert abs(roi["mae"] - mae) < 1e-8
        if row["control_region"] is not None:
            focal.append({k: row[k] for k in ("raw", "camera", "control_db", "trial_db", "control_region", "trial_region")})
    assert peak_error < 1e-7
    assert len(focal) == 4 and sum(len(v) for v in grouped.values()) == 117
    return {"step": data["step"], "verified_full_frame_scores": 234, "cpu_max_full_psnr_difference_db": peak_error,
            "checkpoint_sha256": data["training_checkpoint"], "control_step": data.get("reference_step", data["step"]),
            "trial_step": data["step"], "mean_valid_psnr": data["summary"],
            "median_paired_delta_db": {**{k: median(v) for k, v in grouped.items()}, "all": median([d for v in grouped.values() for d in v])},
            "raw039_left": {arm: {"near_5m_static_weight": g["static_nearer_than_5m_alpha_t"], "rendered_depth": g["rendered_depth_m"],
                                   "sparse_lidar_depth": g["sparse_static_lidar_depth_m"], "region_mae": g["base_rgb_mae_gray"]}
                             for arm, g in data["geometry"].items()}, "focus": focal}
