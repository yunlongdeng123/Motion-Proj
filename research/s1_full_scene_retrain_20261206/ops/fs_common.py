"""Portable CPU contracts for the S1 whole-scene refinement experiment."""
from pathlib import Path
import hashlib
import json
import math
import copy
import numpy as np

PARENT_SHA = 'f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428'
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
ACTOR_IDS = (2, 3, 4, 8, 10, 11, 12, 13, 14, 18, 19, 20, 21, 23, 24, 26)
ATTRS = {'xyz': '_xyz', 'f_dc': '_features_dc', 'f_rest': '_features_rest',
         'scaling': '_scaling', 'rotation': '_rotation', 'opacity': '_opacity'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def split_check(split):
    groups = [set(split[k]) for k in ('fit_raw', 'regression_raw', 'incremental_holdout_raw')]
    assert [len(g) for g in groups] == [140, 39, 20]
    assert set.union(*groups) == set(range(199))
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))
    return dict(fitting_times=140, regression_times=39, incremental_holdout_times=20,
                fitting_images=420, evaluation_images=177)


class Sampler:
    """Balanced cameras; complete shuffled fit-time epochs within each camera."""
    def __init__(self, views, seed=20261206):
        self.views = [v for v in views if v['train']]
        self.groups = {c: [i for i, v in enumerate(self.views) if v['camera'] == c] for c in CAMERAS}
        assert all(len(g) == 140 for g in self.groups.values())
        self.rng = np.random.default_rng(seed)
        self.orders = {c: self.rng.permutation(g).tolist() for c, g in self.groups.items()}
        self.cursors = {c: 0 for c in CAMERAS}
        self.draws = 0

    def next(self):
        c = CAMERAS[self.draws % 3]
        if self.cursors[c] == len(self.orders[c]):
            self.orders[c] = self.rng.permutation(self.groups[c]).tolist()
            self.cursors[c] = 0
        i = self.orders[c][self.cursors[c]]
        self.cursors[c] += 1
        self.draws += 1
        return i

    def state(self):
        return copy.deepcopy(dict(rng=self.rng.bit_generator.state, orders=self.orders,
                                  cursors=self.cursors, draws=self.draws))

    def restore(self, state):
        assert set(state['orders']) == set(CAMERAS)
        for c in CAMERAS:
            assert sorted(state['orders'][c]) == sorted(self.groups[c])
            assert 0 <= state['cursors'][c] <= len(self.groups[c])
        self.rng.bit_generator.state = copy.deepcopy(state['rng'])
        self.orders = copy.deepcopy(state['orders'])
        self.cursors = dict(state['cursors'])
        self.draws = int(state['draws'])


def backproject(depth, K, T):
    """Sparse optical-z; cell centres bound the source LiDAR quantization error."""
    y, x = np.nonzero((depth > .2) & (depth < 80))
    z = depth[y, x]
    pix = np.c_[x + .5, y + .5, np.ones(len(x))]
    pc = (pix @ np.linalg.inv(K).T) * z[:, None]
    world = pc @ T[:3, :3].T + T[:3, 3]
    return world, y, x


def perturb(T, ego, lateral_m=0., yaw_deg=0., pivot=None):
    """Source-world FLU +z yaw; optical-centre yaw and physical orbit differ."""
    T = np.array(T, dtype=float, copy=True)
    a = math.radians(yaw_deg)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])
    if pivot is not None:
        T[:3, 3] = np.asarray(pivot) + R @ (T[:3, 3] - pivot)
    T[:3, 3] += np.asarray(ego)[:3, 1] * lateral_m
    T[:3, :3] = R @ T[:3, :3]
    return T


def local_planes(xyz, k=24):
    from scipy.spatial import cKDTree
    if len(xyz) < 8:
        raise ValueError('insufficient local ground support')
    _, indices = cKDTree(xyz[:, :2]).query(xyz[:, :2], k=min(k, len(xyz)))
    p = xyz[indices]
    centered = p - p.mean(1)[:, None]
    values, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', centered, centered))
    normal = vectors[:, :, 0]
    normal *= np.where(normal[:, 2:] >= 0, 1, -1)
    rmse = np.sqrt(np.maximum(values[:, 0], 0) / indices.shape[1])
    return normal, rmse


def consolidate(parts, voxel=.15, cap=180000, allowed_raw=None):
    """Input rows xyz,rgb,road_flag,raw. A time counts once across cameras."""
    a = np.concatenate(parts)
    if allowed_raw is not None and not set(a[:, 7].astype(int)).issubset(set(allowed_raw)):
        raise ValueError('holdout time entered fitting support')
    keys = np.floor(a[:, :3] / voxel).astype(np.int64)
    _, within = np.unique(np.c_[keys, a[:, 7].astype(np.int64)], axis=0, return_index=True)
    a, keys = a[within], keys[within]
    unique, inv, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    avg = np.stack([np.bincount(inv, weights=a[:, j], minlength=len(unique)) for j in range(7)], 1) / count[:, None]
    ids = np.flatnonzero(count >= 2)
    if len(ids) > cap:
        ids = ids[np.linspace(0, len(ids) - 1, cap).astype(int)]
    out = dict(xyz_world=avg[ids, :3].astype('float32'), rgb=avg[ids, 3:6].astype('float32'),
               road_candidate=(avg[ids, 6] >= .9), observations=count[ids],
               fit_raw=np.unique(a[:, 7]).astype(int))
    n = np.tile([0., 0., 1.], (len(ids), 1))
    road = out['road_candidate']
    if road.sum() >= 8:
        nr, err = local_planes(out['xyz_world'][road])
        accepted = (nr[:, 2] >= .9) & (err < .08)
        n[road] = nr
        out['road_candidate'][np.flatnonzero(road)[~accepted]] = False
    else:
        out['road_candidate'][:] = False
    out['normal_world'] = n.astype('float32')
    return out


def continuation_gate(metrics, visual, checkpoint_sha, step=5000):
    """Fail closed on missing evidence, wrong checkpoint and empty gates."""
    if step not in (5000, 10000):
        raise ValueError('gate only defined at added5K/added10K')
    errors = []
    checks = {}
    required = {
        'front_psnr_drop_db': ('le', .2), 'front_background_psnr_drop_db': ('le', .2),
        'front_lpips_increase': ('le', .005),
        'left_psnr_gain_db': ('ge', 3.), 'right_psnr_gain_db': ('ge', 3.),
        'left_lpips_ratio': ('le', .8), 'right_lpips_ratio': ('le', .8),
        'sky_gray_fraction_supported': ('le', .01), 'sky_seam_jump_gray': ('le', 8.),
        'yaw_overlap_mae_gray': ('le', 5.),
        'novel_supported_depth_p90_m': ('le', .75),
        'road_depth_median_m': ('le', .2 if step == 5000 else .15),
        'road_depth_p90_m': ('le', .5 if step == 5000 else .3),
        'correct_road_mass': ('ge', .8 if step == 5000 else .9),
        'wrong_road_mass': ('le', .15 if step == 5000 else .05),
        'road_alpha_coverage': ('ge', .95 if step == 5000 else .98),
    }
    if metrics.get('checkpoint_sha256') != checkpoint_sha or not checkpoint_sha:
        errors.append('checkpoint mismatch')
    if metrics.get('added_step') != step:
        errors.append('wrong checkpoint step')
    if metrics.get('real_camera_rows') != 177:
        errors.append('need all59x3 real-camera evaluations')
    if metrics.get('novel_probe_rows') != 66:
        errors.append('need six frozen frames x11 physical viewpoints')
    if metrics.get('train_holdout_disjoint') is not True:
        errors.append('data split audit absent')
    for key, (op, limit) in required.items():
        value = metrics.get('values', {}).get(key)
        valid = type(value) in (int, float) and math.isfinite(value)
        checks[key] = valid and (value <= limit if op == 'le' else value >= limit)
    for key in ('sky_continuous', 'trees_poles_stable', 'road_stable', 'observed_vehicle_surfaces_stable'):
        checks['visual_' + key] = visual.get(key) is True
    if visual.get('checkpoint_sha256') != checkpoint_sha or not visual.get('evidence_sha256') or not visual.get('reviewer'):
        errors.append('image review must bind actual checkpoint and evidence')
    passed = bool(checks) and all(checks.values()) and not errors
    return dict(status='PASSED' if passed else 'BLOCKED', step=step, checks=checks, errors=errors,
                continue_to_added_10k=(passed and step == 5000), checkpoint_sha256=checkpoint_sha)
