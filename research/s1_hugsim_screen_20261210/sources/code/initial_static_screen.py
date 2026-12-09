"""Optional one-time screening of initialized world-static Gaussian rows."""
from collections.abc import Mapping
import math

import numpy as np
import torch


PERCENTILES = (0, 25, 50, 75, 90, 95, 99, 100)


def _thresholds(settings):
    keys = {'max_sigma_m', 'min_opacity'}
    if not isinstance(settings, Mapping) or set(settings) != keys:
        raise ValueError('initial_static_screen requires max_sigma_m and min_opacity')
    sigma_limit = settings['max_sigma_m']
    opacity_floor = settings['min_opacity']
    for name, value in settings.items():
        if value is not None and (type(value) not in (float, int) or not math.isfinite(value)):
            raise ValueError(f'Invalid initial_static_screen.{name}: {value!r}')
    if sigma_limit is not None and sigma_limit <= 0:
        raise ValueError('initial_static_screen.max_sigma_m must be positive or null')
    if opacity_floor is not None and not 0 <= opacity_floor <= 1:
        raise ValueError('initial_static_screen.min_opacity must be in [0, 1] or null')
    if sigma_limit is None and opacity_floor is None:
        raise ValueError('Set at least one initial static screen threshold')
    return sigma_limit, opacity_floor


def _percentiles(values):
    result = np.percentile(values.cpu().numpy().astype(np.float64), PERCENTILES)
    return {f'p{p}': float(v) for p, v in zip(PERCENTILES, result)}


@torch.no_grad()
def screen_initial_static(model, model_units_per_meter, settings):
    sigma_limit, opacity_floor = _thresholds(settings)
    if not math.isfinite(model_units_per_meter) or model_units_per_meter <= 0:
        raise ValueError('The initialized scene scale must be positive and finite')
    before = len(model.get_xyz)
    if before == 0 or model.optimizer.state:
        raise ValueError('Static screening requires initialized rows before the first Adam update')
    sigma_m = model.get_scaling.amax(dim=1).double() / model_units_per_meter
    opacity = model.get_opacity[:, 0]
    if not bool(torch.isfinite(sigma_m).all() & torch.isfinite(opacity).all()):
        raise ValueError('Nonfinite initialized static scale or opacity')
    empty_mask = torch.zeros_like(opacity, dtype=torch.bool)
    size_reject = empty_mask if sigma_limit is None else sigma_m > sigma_limit
    opacity_reject = empty_mask if opacity_floor is None else opacity < opacity_floor
    reject = size_reject | opacity_reject
    keep = ~reject
    removed = int(reject.sum())
    if removed == before:
        raise ValueError(
            f'Initial static screen would remove all {before} rows '
            f'(largest sigma up to {float(sigma_m.max()):.6g} m, '
            f'opacity range {float(opacity.min()):.8g}–{float(opacity.max()):.8g})'
        )
    report = {
        'status': 'INITIAL_STATIC_SCREEN_COMPLETE',
        'step': 0,
        'optimizer_updates': 0,
        'thresholds': {
            'max_sigma_m': sigma_limit,
            'min_opacity': opacity_floor,
            'predicate': 'max_principal_sigma_m > max_sigma_m or opacity < min_opacity',
        },
        'units': {
            'max_sigma_m': 'world metres, maximum principal Gaussian standard deviation',
            'opacity': 'sigmoid of the private opacity parameter, probability in [0,1]',
            'model_units_per_meter': model_units_per_meter,
        },
        'static_rows': {
            'before': before,
            'after': before - removed,
            'removed': removed,
            'size_only': int((size_reject & ~opacity_reject).sum()),
            'opacity_only': int((opacity_reject & ~size_reject).sum()),
            'size_and_opacity': int((size_reject & opacity_reject).sum()),
        },
        'observed_road_seed_rows': {'before': 0, 'after': 0, 'removed': 0},
        'before': {'max_sigma_m': _percentiles(sigma_m), 'opacity': _percentiles(opacity)},
        'after': {'max_sigma_m': _percentiles(sigma_m[keep]), 'opacity': _percentiles(opacity[keep])},
    }
    road_count = getattr(model, 'initial_road_seed_count', 0)
    if road_count:
        removed_road = int(reject[-road_count:].sum())
        report['observed_road_seed_rows'] = {
            'before': road_count, 'after': road_count - removed_road, 'removed': removed_road,
        }

    if removed:
        kept_uids = model.research_uid[keep]
        model.prune_points(reject)
        if (not torch.equal(model.research_uid, kept_uids) or model.optimizer.state
                or any(len(group['params'][0]) != before - removed for group in model.optimizer.param_groups)):
            raise RuntimeError('Initial static screen left the native optimizer or row IDs misaligned')
    return report
