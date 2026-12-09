"""Small training-only penalty on independently observed LiDAR free space.

Each cache file contains metric-calibrated free samples in S1 model coordinates.
Per-sample occupancy is a product over nearby 3D Gaussian densities. It is a
geometry proxy for supported free space, not the screen-space rasterizer's
visible alpha or a road-surface depth target.
"""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import product
from math import isfinite
from pathlib import Path

import numpy as np
import torch


@dataclass
class SampleGrid:
    xyz: torch.Tensor
    weight: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    span: tuple
    keys: torch.Tensor
    sample_ids: torch.Tensor


def _rotation(quaternion):
    w, x, y, z = torch.nn.functional.normalize(quaternion, dim=-1).unbind(-1)
    entries = (
        1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y),
    )
    return torch.stack(entries, dim=-1).reshape(-1, 3, 3)


def _grid(xyz, weight, cell, ring, max_cell_samples, device):
    if not len(xyz):
        return None
    offsets = np.array(list(product(range(-ring, ring + 1), repeat=3)), dtype=np.int64)
    indexed = np.floor(xyz.astype(np.float64)/cell).astype(np.int64)
    neighbors = (indexed[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    ids = np.repeat(np.arange(len(xyz), dtype=np.int64), len(offsets))
    lower, upper = neighbors.min(axis=0), neighbors.max(axis=0)
    span = tuple(map(int, upper - lower + 1))
    if span[0]*span[1]*span[2] > np.iinfo(np.int64).max:
        raise ValueError("Packed sample grid exceeds int64 range")
    rel = neighbors - lower
    flat = (rel[:, 0]*span[1] + rel[:, 1])*span[2] + rel[:, 2]
    distance = np.square(xyz[ids] - (neighbors.astype(np.float64) + .5)*cell).sum(axis=1)
    order = np.lexsort((ids, distance, -weight[ids], flat))
    keys, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
    groups = np.repeat(np.arange(len(keys)), counts)
    slots = np.arange(len(ids)) - np.repeat(starts, counts)
    width = min(int(counts.max()), max_cell_samples)
    table = np.full((len(keys), width), -1, dtype=np.int64)
    kept = slots < width
    table[groups[kept], slots[kept]] = ids[order[kept]]

    return SampleGrid(
        xyz=torch.as_tensor(xyz, device=device),
        weight=torch.as_tensor(weight, device=device),
        lower=torch.as_tensor(lower, device=device),
        upper=torch.as_tensor(upper, device=device),
        span=span,
        keys=torch.as_tensor(keys, device=device),
        sample_ids=torch.as_tensor(table, device=device),
    )


@torch.no_grad()
def _lookup(grid, xyz, cell):
    """Return unique current Gaussian rows and their observed cell positions."""
    bounds = torch.floor(xyz/cell).long()
    in_bounds = ((bounds >= grid.lower) & (bounds <= grid.upper)).all(dim=1)
    rows = torch.nonzero(in_bounds, as_tuple=True)[0]
    rel = bounds[rows] - grid.lower
    keys = (rel[:, 0]*grid.span[1] + rel[:, 1])*grid.span[2] + rel[:, 2]
    positions = torch.searchsorted(grid.keys, keys).clamp_max(len(grid.keys) - 1)
    found = grid.keys[positions] == keys
    return rows[found], positions[found]


def _sample_occupancy(grid, sample_ids, mean, scales, quaternion, opacity, cell, radius, min_scale):
    # Each Gaussian row is gathered once. All of its sample derivatives reduce
    # over the row's fixed-size slot axis before returning to the native model.
    nearby = sample_ids >= 0
    valid_ids = sample_ids.clamp_min(0)
    delta = grid.xyz[valid_ids] - mean[:, None, :]
    nearby = nearby & (delta.square().sum(dim=-1) <= (radius*cell)**2)
    local = torch.bmm(delta, _rotation(quaternion))
    distance = (local/scales[:, None, :].clamp_min(min_scale)).square().sum(dim=-1)
    visible = opacity.reshape(-1, 1)*torch.exp(-.5*distance)
    ids = sample_ids[nearby]
    survival = torch.log1p(-visible[nearby].clamp(0, 1 - 1e-6))

    # A stable order and float64 prefix differences avoid atomic scatter sums.
    order = torch.argsort(ids, stable=True)
    boundaries = torch.arange(len(grid.xyz) + 1, device=ids.device, dtype=ids.dtype)
    ends = torch.searchsorted(ids[order], boundaries)
    prefix = torch.cat((survival.new_zeros(1, dtype=torch.float64),
                        survival[order].cumsum(dim=0, dtype=torch.float64)))
    return -torch.expm1(prefix[ends[1:]] - prefix[ends[:-1]]).to(mean.dtype), nearby.sum()


class FreeSpaceLoss:
    """Use immutable, training-only evidence and the current S1 static state."""

    def __init__(
        self, cache_dir, scale, *, train_raws, strength=.02, every=4, start_step=0,
        ramp_steps=400, max_queries=2048, min_support=2, cell_m=.35, ring=1,
        max_cell_samples=16, max_rows=131072, tolerance=.05, cache_frames=16,
    ):
        self.cache_dir = Path(cache_dir)
        self.train_raws = frozenset(train_raws)
        self.scale = float(scale)
        self.strength = float(strength)
        self.every = int(every)
        self.start_step = int(start_step)
        self.ramp_steps = int(ramp_steps)
        self.max_queries = int(max_queries)
        self.min_support = int(min_support)
        self.cell = float(cell_m)*self.scale
        self.ring = int(ring)
        self.max_cell_samples = int(max_cell_samples)
        self.max_rows = int(max_rows)
        self.tolerance = float(tolerance)
        self.cache_frames = int(cache_frames)
        self.cache = OrderedDict()
        if (not self.train_raws or not all(map(isfinite, (self.scale, self.cell, self.strength, self.tolerance)))
                or min(self.scale, self.cell) <= 0 or self.strength < 0 or self.start_step < 0
                or min(self.every, self.ramp_steps, self.max_queries, self.ring,
                       self.max_cell_samples, self.max_rows, self.cache_frames) < 1
                or self.min_support < 2 or not 0 <= self.tolerance < 1):
            raise ValueError("Invalid free-space configuration")

    def _samples(self, raw, device):
        if raw not in self.train_raws:
            raise ValueError(f"Free-space supervision may not consume raw {raw} outside TRAIN")
        key = (raw, device)
        if key not in self.cache:
            path = self.cache_dir/f'{raw:03}.npz'
            with np.load(path, allow_pickle=False) as archive:
                xyz = np.asarray(archive['xyz'], dtype=np.float32)
                weight = np.asarray(archive['weight'], dtype=np.float32)
                support = np.asarray(archive['support'])
            if (xyz.ndim != 2 or xyz.shape[1] != 3 or weight.shape != (len(xyz),)
                    or support.shape != weight.shape or not np.issubdtype(support.dtype, np.integer)
                    or not np.isfinite(xyz).all() or not np.isfinite(weight).all()
                    or (weight < 0).any() or (weight > 1).any() or (support < 0).any()):
                raise ValueError(f"Invalid free-space sample data in {path}")
            valid = np.flatnonzero((support >= self.min_support) & (weight > 0))
            if len(valid) > self.max_queries:
                rng = np.random.default_rng(7799 + raw)
                valid = np.sort(rng.choice(valid, size=self.max_queries, replace=False))
            self.cache[key] = _grid(xyz[valid], weight[valid], self.cell, self.ring,
                                    self.max_cell_samples, device)
            if len(self.cache) > self.cache_frames:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def loss(self, bundle, cam, time_shift):
        # The target free space belongs to the observed physical frame.
        model = bundle.static
        xyz = model.get_xyz
        zero = xyz.new_zeros(())
        step = int(bundle.step)
        if self.strength == 0 or step <= self.start_step or step % self.every or time_shift is not None:
            return zero, {}
        grid = self._samples(int(cam.raw), xyz.device)
        stats = {'free_space_queries': len(grid.xyz) if grid is not None else 0,
                 'free_space_candidate_rows': 0, 'free_space_used_rows': 0,
                 'free_space_row_cap_hit': False, 'free_space_pairs': 0, 'free_space_loss': 0.}
        if grid is None:
            return zero, stats
        rows, cells = _lookup(grid, xyz.detach(), self.cell)
        if not len(rows):
            return zero, stats
        count = len(rows)
        if count > self.max_rows:
            # Evenly spaced rows in canonical checkpoint order bound GPU
            # memory before expanding the sample slots. Omitted rows supply
            # no force and the occupancy remains a conservative lower bound.
            keep = torch.arange(self.max_rows, device=rows.device)*count//self.max_rows
            rows, cells = rows[keep], cells[keep]
        ids = grid.sample_ids[cells]
        occupancy, pairs = _sample_occupancy(
            grid, ids, xyz[rows], model.scaling_activation(model._scaling[rows]),
            model._rotation[rows], model.opacity_activation(model._opacity[rows]),
            self.cell, self.ring, .001*self.scale,
        )
        excess = (occupancy - self.tolerance).clamp_min(0)
        normalizer = grid.weight.sum().clamp_min(1e-6)
        excess_loss = (grid.weight*excess.square()).sum()/normalizer
        ramp = min(1., (step - self.start_step)/self.ramp_steps)
        objective = self.strength*self.every*ramp*excess_loss
        mean, active, value, pair_count = torch.stack((
            (grid.weight*occupancy).sum()/normalizer, (excess > 0).float().sum(),
            objective, pairs.float(),
        )).detach().tolist()
        stats.update(free_space_candidate_rows=count, free_space_used_rows=len(rows),
                     free_space_row_cap_hit=count > self.max_rows, free_space_pairs=int(pair_count),
                     free_space_mean_occupancy=mean, free_space_active_queries=int(active),
                     free_space_loss=value)
        return objective, stats
