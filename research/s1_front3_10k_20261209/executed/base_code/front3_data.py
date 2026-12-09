"""Attach rectified side observations without changing native front initialization."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')


def set_observation(camera, raw, name, legacy_front=False):
    camera.raw = raw
    camera.camera_name = name
    camera.observation_id = f'{raw:03d}/{name}'
    camera.legacy_front = legacy_front


def historical_front(camera):
    return getattr(camera, 'legacy_front', True)


def observation_key(camera):
    from editable_models import raw_of

    return (raw_of(camera), getattr(camera, 'camera_name', CAMERAS[0]))


def read_views(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Prepared front3 views JSON differs from the pinned SHA256')
    views = json.loads(data)
    expected = {(raw, camera) for raw in range(199) for camera in CAMERAS}
    rows = {(row['raw'], row['camera']): row for row in views}
    if len(views) != len(expected) or rows.keys() != expected:
        raise ValueError('Prepared data must contain each front3 observation exactly once')
    for key, row in rows.items():
        if (row['W'], row['H']) != (480, 320):
            raise ValueError(f'Unexpected resolution for {key}')
        if not np.isfinite(row['model_timestamp']):
            raise ValueError(f'Nonfinite exposure timestamp for {key}')
        pose = np.asarray(row['T_source_world_from_camera'])
        K = np.asarray(row['K'])
        if (K.shape != (3, 3) or not np.isfinite(K).all() or
                K[0, 0] <= 0 or K[1, 1] <= 0 or pose.shape != (4, 4) or
                not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]) or
                not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6) or
                not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-6)):
            raise ValueError(f'Invalid pinhole camera for {key}')
    return rows


class PhysicalViews:
    def __init__(self, args, transform, shared_grid):
        self.rows = read_views(args.front3_views, args.front3_views_sha256)
        self.transform = transform
        self.scale = float(np.linalg.norm(transform[:3, 0]))
        self.shared_grid = shared_grid
        self.actors = tuple(args.dynamic_actor_ids)

    def camera(self, raw, name, *, supervision=True):
        import torch
        from scene.cameras import Camera

        row = self.rows[raw, name]
        with Image.open(row['image']) as image:
            rgb = np.array(image.convert('RGB'), dtype=np.float32) / 255
        with Image.open(row['valid']) as image:
            valid = np.array(image) > 0
        shape = (row['H'], row['W'])
        assert rgb.shape == (*shape, 3) and valid.shape == shape
        labels = sky = depth = None
        if supervision:
            with Image.open(row['instance']) as image:
                labels = np.array(image)
            semantic = np.load(row['semantic'], allow_pickle=False)
            with np.load(row['depth'], allow_pickle=False) as data:
                optical_z = np.asarray(data['depth'], dtype=np.float32)
            assert labels.shape == semantic.shape == optical_z.shape == shape
            if not np.isfinite(optical_z).all() or optical_z.min() < 0:
                raise ValueError(f'Invalid depth for {raw:03d}/{name}')
            # The instance source is a projected box raster. A positive
            # actor silhouette requires independent camera semantic support.
            tracked_vehicle = np.isin(labels, self.actors) & np.isin(semantic, (13, 14, 15, 16, 17, 18))
            static_background = (labels == 0) & (semantic <= 10)
            valid &= tracked_vehicle | static_background
            labels = np.where(valid, labels, 255).astype(np.uint8)
            sky = torch.from_numpy(valid & (semantic == 10) & (labels == 0))[None]
            depth = torch.from_numpy(np.where(valid, optical_z * self.scale, 0))[None]

        pose = self.transform @ np.asarray(row['T_source_world_from_camera'], dtype=np.float64)
        pose[:3, :3] /= self.scale
        w2c = np.linalg.inv(pose)
        k = np.asarray(row['K'])
        uid = raw if name == CAMERAS[0] else 199 + raw * 2 + CAMERAS.index(name) - 1
        camera = Camera(
            colmap_id=uid, uid=uid, R=w2c[:3, :3].T.copy(), T=w2c[:3, 3].copy(),
            cx=float(k[0, 2]), cy=float(k[1, 2]), fx=float(k[0, 0]), fy=float(k[1, 1]),
            image=torch.from_numpy(rgb).permute(2, 0, 1), image_name=f'{raw:03d}_{name}',
            image_path=row['image'], data_device='cpu', timestamp=float(row['model_timestamp']),
            resolution=(row['W'], row['H']), pts_depth=depth, sky_mask=sky, objects=labels,
        )
        camera.grid = self.shared_grid
        camera.valid_pixels = torch.from_numpy(valid)[None]
        if supervision:
            camera.observed_dynamic_mask = torch.from_numpy(
                np.isin(labels, self.actors).astype(np.float32)
            )[None]
        set_observation(camera, raw, name)
        return camera


def add_side_cameras(scene, args, transform):
    if list(scene.resolution_scales) != [4]:
        raise ValueError('Front3 attachments expect the original 480×320 S1 scale')
    front_train = scene.getTrainCameras()
    front_test = scene.getTestCameras(scale=4)
    from editable_models import raw_of

    for camera in front_train + front_test:
        set_observation(camera, raw_of(camera), CAMERAS[0], legacy_front=True)
    physical = PhysicalViews(args, transform, front_train[0].grid)
    scene.physical_views = physical
    scene.train_cameras[4] = [
        view for camera in front_train
        for view in (camera, *(physical.camera(camera.raw, name) for name in CAMERAS[1:]))
    ]
    scene.test_cameras[4] = [
        view for camera in front_test
        for view in (camera, *(physical.camera(camera.raw, name) for name in CAMERAS[1:]))
    ]
