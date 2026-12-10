"""Remove only source-matched vehicle returns from freshly initialized static Gaussians."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4 << 20),b''):
            h.update(block)
    return h.hexdigest()


def value_hash(value, keep=None):
    h=hashlib.sha256()
    for start in range(0,len(value),32768):
        chunk=value[start:start+32768]
        if keep is not None:
            chunk=chunk[keep[start:start+32768]]
        h.update(chunk.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def apply_capture_mask(model, mask_path, receipt_path):
    selection=json.loads(Path(receipt_path).read_bytes())
    if file_hash(mask_path)!=selection['native_mask_sha256'] or model.optimizer.state or model.surgery is not None:
        raise ValueError('Capture filtering needs its frozen mask and the untouched step-zero static optimizer')
    with np.load(mask_path,allow_pickle=False) as z:
        xyz, removed=z['xyz_model'],z['remove']
    count=len(model.get_xyz)
    if xyz.shape!=(count,3) or removed.shape!=(count,) or removed.dtype!=np.bool_ or count!=selection['native_seed_count']:
        raise ValueError('Seed counts differ from the original three-camera initializer')
    coords=model.get_xyz.detach().cpu().numpy()
    error=float(np.max(np.abs(coords-xyz)))
    if not np.isfinite(error) or error>1e-6:
        raise ValueError(f'Native seed ordering/position mismatch: {error} model units')
    ids=torch.arange(count,device=model.get_xyz.device)
    if not torch.equal(model.research_uid,ids) or not torch.equal(model._sgcm_lineage_ids,ids):
        raise ValueError('Expected unmodified initial UID and lineage order')
    roads=selection['observed_road_before']
    if not 0<roads<=count or removed[-roads:].any() or removed.sum()!=selection['newly_removed']:
        raise ValueError('The mask touches supplementary road seeds or differs from its receipt')
    reject=torch.as_tensor(removed,device=ids.device)
    keep=~reject
    groups=model.optimizer.param_groups
    before={g['name']:value_hash(g['params'][0],keep) for g in groups}
    expected_ids=ids[keep]
    model.prune_points(reject)
    if model.optimizer.state or not torch.equal(model._sgcm_lineage_ids,expected_ids) or not torch.equal(model.research_uid,expected_ids):
        raise RuntimeError('Optimizer, persistent UID or source lineage changed during step-zero filtering')
    after={g['name']:value_hash(g['params'][0]) for g in groups}
    if before!=after or value_hash(model.research_uid)!=selection['kept_lineage_i64_sha256']:
        raise RuntimeError('Surviving Gaussian parameters or source order changed')
    return dict(status='SOURCE_CAPTURE_BOXES_APPLIED',optimizer_updates=0,rows_before=count,
                rows_after=len(model.get_xyz),removed=int(removed.sum()),roads_retained=roads,
                native_xyz_max_abs_error_model_units=error,kept_lineage_sha256=value_hash(model.research_uid),
                retained_parameter_sha256=after,mask_sha256=selection['native_mask_sha256'])
