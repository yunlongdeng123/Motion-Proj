import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

STAGE = Path(__file__).resolve().parents[1]
WORKSPACE = STAGE.parents[1]
RAW = Path(os.environ.get('DRIVING_RAW', str(WORKSPACE / '_remote/hugsim_alignment_20261206/restore_assets')))
OUT = Path(os.environ.get('DRIVING_OUT', str(WORKSPACE / 'deliverables/research/driving_bev_pre_gpu_20261206')))
VENDOR = STAGE / 'vendor/alignment'


def legacy():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import align_common
    # Only new processes import these frozen copies; original modules/files stay intact.
    align_common.ROOT = RAW
    import physics
    import traffic
    return physics, traffic


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=plain, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def angle(v):
    return np.arctan2(np.sin(v), np.cos(v))


def rigid(x=0., y=0., z=0., yaw=0.):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T
