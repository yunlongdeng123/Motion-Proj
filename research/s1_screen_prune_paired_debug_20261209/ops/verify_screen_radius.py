"""CPU fixture for the paired debug screen-radius patch."""
import ast
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


METHODS = {
    'densification_postfix', 'densify_and_clone', 'densify_and_split',
    'densify_and_prune', 'prune_points',
}
ATTRIBUTES = ('xyz', 'f_dc', 'f_rest', 'opacity', 'scaling', 'rotation', 't', 'scaling_t', 'velocity')
FIELDS = dict(zip(ATTRIBUTES, ('_xyz', '_features_dc', '_features_rest', '_opacity', '_scaling',
                               '_rotation', '_t', '_scaling_t', '_velocity')))


class CPUTorch:
    cuda = SimpleNamespace(empty_cache=lambda: None)

    @staticmethod
    def zeros(*args, device=None, **kwargs):
        return torch.zeros(*args, device='cpu', **kwargs)

    def __getattr__(self, name):
        return getattr(torch, name)


class Fixture:
    contract = False
    T = 1.0
    percent_dense = 0.01
    big_point_threshold = 0.1
    no_time_split = True
    scaling_inverse_activation = staticmethod(torch.log)
    scaling_t_inverse_activation = staticmethod(torch.log)

    def __init__(self, grow=False, t_grad=False):
        self.t_grad = t_grad
        radii = [12., 5., 14., 2., 3., 3.] if grow else [12., 5., 2.]
        scales = [.025, .005, .03, .02, .2, .02] if grow else [.02] * 3
        opacities = [.1, .1, .1, .0001, .1, .1] if grow else [.1] * 3
        grad = [0., .002, .002, 0., 0., 0.] if grow else [0.] * 3
        n = len(radii)
        self.max_radii2D = torch.tensor(radii)
        self._xyz = torch.zeros((n, 3))
        self._features_dc = torch.zeros((n, 1, 3))
        self._features_rest = torch.zeros((n, 15, 3))
        self._opacity = torch.logit(torch.tensor(opacities))[:, None]
        self._scaling = torch.log(torch.tensor(scales))[:, None].repeat(1, 3)
        self._rotation = torch.tensor([[1., 0., 0., 0.]] * n)
        self._t = torch.zeros((n, 1))
        self._scaling_t = torch.zeros((n, 1))
        self._velocity = torch.zeros((n, 3))
        self._actor_id = torch.arange(n)
        self.xyz_gradient_accum = torch.tensor(grad)[:, None]
        self.t_gradient_accum = torch.zeros((n, 1))
        self.denom = torch.ones((n, 1))
        self.appends = []
        self.prunes = []

    get_xyz = property(lambda self: self._xyz)
    get_opacity = property(lambda self: self._opacity.sigmoid())
    get_scaling = property(lambda self: self._scaling.exp())
    get_scaling_t = property(lambda self: self._scaling_t.exp())
    get_t = property(lambda self: self._t)
    get_inst_velocity = property(lambda self: self._velocity)

    def cat_tensors_to_optimizer(self, tensors):
        self.appends.append(len(tensors['xyz']))
        return {key: torch.cat((getattr(self, FIELDS[key]), value)) for key, value in tensors.items()}

    def _prune_optimizer(self, keep):
        assert len(keep) == len(self.max_radii2D) == len(self._actor_id)
        self.prunes.append({
            'actor_rows': self._actor_id.tolist(),
            'before': self.max_radii2D.tolist(),
            'keep': keep.tolist(),
        })
        return {key: getattr(self, field)[keep] for key, field in FIELDS.items()}


def make_fixture(source):
    tree = ast.parse(source)
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'GaussianModel')
    nodes = [node for node in model.body if isinstance(node, ast.FunctionDef) and node.name in METHODS]
    assert {node.name for node in nodes} == METHODS
    namespace = {
        'torch': CPUTorch(),
        'lineage_after_append': lambda *_: None,
        'lineage_after_prune': lambda *_: None,
        'build_rotation': lambda q: torch.eye(3).expand(len(q), 3, 3),
    }
    exec(compile(ast.Module(nodes, type_ignores=[]), 'gaussian_model.py', 'exec'), namespace)
    return type('NativeFixture', (Fixture,), {name: namespace[name] for name in METHODS})


def verify(original, candidate, config):
    assert not torch.cuda.is_initialized()
    baseline, patched = make_fixture(original), make_fixture(candidate)
    threshold = config['size_threshold'] // config['resolution_scales'][0]
    args = (config['densify_grad_threshold'], config['thresh_opa_prune'], 1.0, threshold,
            config['densify_grad_t_threshold'])
    assert threshold == 5 and config['big_point_threshold'] == Fixture.big_point_threshold
    controls = {}
    for label, cls in (('baseline', baseline), ('patched', patched)):
        no_growth = cls()
        no_growth.densify_and_prune(*args)
        assert no_growth.appends == [0, 0]
        size_before = [0., 0., 0.] if label == 'baseline' else [12., 5., 2.]
        size_keep = [True, True, True] if label == 'baseline' else [False, True, True]
        assert no_growth.prunes[-1]['before'] == size_before
        assert no_growth.prunes[-1]['keep'] == size_keep
        assert no_growth.max_radii2D.tolist() == [0.] * sum(size_keep)

        prune_only = cls()
        prune_only.densify_and_prune(*args, prune_only=True)
        assert prune_only.appends == [] and prune_only.max_radii2D.tolist() == [5., 2.]

        direct = cls()
        direct._actor_id = None
        direct.densification_postfix(*(getattr(direct, FIELDS[key])[:1] for key in ATTRIBUTES))
        assert direct.max_radii2D.tolist() == [0., 0., 0., 0.]
        controls[label] = no_growth.prunes[-1]

    for t_grad in (False, True):
        model = patched(grow=True, t_grad=t_grad)
        model.densify_and_prune(*args)
        assert model.appends == [1, 2]
        split, final = model.prunes
        assert split['actor_rows'] == [0, 1, 2, 3, 4, 5, 1, 2, 2]
        assert split['before'] == [12., 5., 14., 2., 3., 3., 0., 0., 0.]
        assert split['keep'] == [True, True, False, True, True, True, True, True, True]
        assert final['actor_rows'] == [0, 1, 3, 4, 5, 1, 2, 2]
        assert final['before'] == [12., 5., 2., 3., 3., 0., 0., 0.]
        assert final['keep'] == [False, True, False, False, True, True, True, True]
        assert model._actor_id.tolist() == [1, 5, 1, 2, 2]
        assert model.max_radii2D.tolist() == [0.] * 5

    assert not torch.cuda.is_initialized()
    print(json.dumps({
        'status': 'SCREEN_RADIUS_ALIGNMENT_CPU_VERIFIED',
        'baseline_sha256': hashlib.sha256(original).hexdigest(),
        'candidate_sha256': hashlib.sha256(candidate).hexdigest(),
        'threshold_pixels': threshold,
        'empty_append_controls': controls,
        'actual_clone_and_split_counts': model.appends,
        'split_parent_removal': split,
        'final_combined_prune': final,
        'final_surviving_actor_rows': model._actor_id.tolist(),
        'new_window_radii': model.max_radii2D.tolist(),
        'prune_only_and_direct_sgcm_postfix_paths_verified': True,
        'gpu_operations': 0,
    }, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    verify(args.original.read_bytes(), args.candidate.read_bytes(), json.loads(args.config.read_text()))
