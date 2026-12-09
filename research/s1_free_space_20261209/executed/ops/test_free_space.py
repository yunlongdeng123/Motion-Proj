"""Tests for the training-only free-space operator against a dense reference."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from free_space import FreeSpaceLoss


class Static:
    def __init__(self, centers, opacity, scales, orientation, scale=1.):
        self._xyz = torch.nn.Parameter(torch.tensor(centers, dtype=torch.float32)*scale)
        self._opacity = torch.nn.Parameter(torch.logit(torch.tensor(opacity).reshape(-1, 1)))
        self._scaling = torch.nn.Parameter((torch.tensor(scales)*scale).log())
        self._rotation = torch.nn.Parameter(torch.tensor(orientation, dtype=torch.float32))
        self.sh = torch.nn.Parameter(torch.ones(len(centers), 3))

    @property
    def get_xyz(self):
        return self._xyz

    scaling_activation = staticmethod(torch.exp)
    opacity_activation = staticmethod(torch.sigmoid)


class FreeSpaceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name)
        self.camera = SimpleNamespace(raw=8)

    def make_loss(self, scale=1., **options):
        return FreeSpaceLoss(self.cache, scale, train_raws=[8], tolerance=.05,
                             strength=1., every=4, ramp_steps=4, **options)

    def write(self, xyz, weight, support, scale=1.):
        np.savez(self.cache/'008.npz', xyz=np.asarray(xyz, dtype=np.float32)*scale,
                 weight=np.asarray(weight, dtype=np.float32), support=np.asarray(support, dtype=np.int64))

    def model(self, scale=1.):
        return Static(
            [[.01, 0., 0.], [-.03, 0., 0.], [.7, 0., 0.]],
            [.5, .5, .5], [[.12]*3]*3, [[1, 0, 0, 0]]*3, scale=scale,
        )

    def test_dense_oracle_and_cold_resume(self):
        self.write([[-.02, 0., 0.], [.04, 0., 0.], [.7, 0., 0.]], [.5, 1., 1.], [3, 2, 1])
        model = self.model()
        bundle = SimpleNamespace(step=104, static=model)
        operator = self.make_loss()
        result, stats = operator.loss(bundle, self.camera, None)
        result.backward()

        delta = model._xyz.detach().numpy()[:2, 0][:, None] - np.array([-.02, .04])
        density = .5*np.exp(-.5*np.square(delta/.12))
        occupancy = 1 - (1 - density).prod(axis=0)
        expected = 4*np.average(np.square(occupancy - .05), weights=[.5, 1.])
        self.assertAlmostEqual(result.item(), expected, places=5)
        self.assertEqual((stats['free_space_queries'], stats['free_space_pairs']), (2, 4))
        self.assertTrue(torch.all(model._opacity.grad[:2] > 0))
        self.assertEqual(model._opacity.grad[2].item(), 0)
        self.assertIsNone(model.sh.grad)

        cloned = self.model()
        replay, replay_stats = self.make_loss().loss(SimpleNamespace(step=104, static=cloned), self.camera, None)
        replay.backward()
        self.assertTrue(torch.equal(result, replay))
        self.assertEqual(stats, replay_stats)
        for name in ('_xyz', '_opacity', '_scaling', '_rotation'):
            self.assertTrue(torch.equal(getattr(model, name).grad, getattr(cloned, name).grad))

    def test_rotated_ellipsoid_and_model_units(self):
        q = 2**-.5
        values = []
        for scale in (1., .019):
            self.write([[.105, 0., 0.]], [1.], [2], scale)
            model = Static(
                [[0., 0., 0.], [0., 0., 0.]], [.4, .6],
                [[.02, .2, .02], [.02, .2, .02]],
                [[1., 0., 0., 0.], [q, 0., 0., q]], scale,
            )
            val, stats = self.make_loss(scale=scale).loss(SimpleNamespace(step=104, static=model), self.camera, None)
            val.backward()
            unrotated = .4*np.exp(-.5*(.105/.02)**2)
            rotated = .6*np.exp(-.5*(.105/.2)**2)
            expected = 1 - (1 - unrotated)*(1 - rotated)
            self.assertAlmostEqual(stats['free_space_mean_occupancy'], expected, places=6)
            self.assertGreater(model._opacity.grad[1].item(), .2)
            self.assertLess(model._opacity.grad[0].item(), .00001)
            values.append(val.item())
        self.assertAlmostEqual(*values, places=6)

    def test_no_unverified_or_held_out_supervision(self):
        self.write([[0., 0., 0.]], [1.], [1])
        model = self.model()
        bundle = SimpleNamespace(step=104, static=model)
        operator = self.make_loss(start_step=100)
        result, info = operator.loss(bundle, self.camera, None)
        self.assertEqual(result.item(), 0.)
        self.assertEqual(info['free_space_queries'], 0)
        self.assertEqual(operator.loss(bundle, self.camera, .02)[1], {})
        with self.assertRaisesRegex(ValueError, 'outside TRAIN'):
            operator.loss(bundle, SimpleNamespace(raw=9), None)
        bundle.step = 100
        self.assertEqual(operator.loss(bundle, self.camera, None)[1], {})

    def test_row_cap_uses_stable_subset(self):
        self.write([[0., 0., 0.]], [1.], [2])
        model = Static([[0.]*3]*5, [.5]*5, [[.12]*3]*5, [[1, 0, 0, 0]]*5)
        bundle = SimpleNamespace(step=104, static=model)
        result, info = self.make_loss(max_rows=2).loss(bundle, self.camera, None)
        result.backward()
        self.assertTrue(info['free_space_row_cap_hit'])
        self.assertEqual((info['free_space_candidate_rows'], info['free_space_used_rows']), (5, 2))
        self.assertEqual(info['free_space_pairs'], 2)
        self.assertAlmostEqual(info['free_space_mean_occupancy'], .75, places=6)
        self.assertEqual(torch.nonzero(model._opacity.grad[:, 0], as_tuple=True)[0].tolist(), [0, 2])
        replay, replay_info = self.make_loss(max_rows=2).loss(bundle, self.camera, None)
        self.assertTrue(torch.equal(result, replay))
        self.assertEqual(info, replay_info)


if __name__ == '__main__':
    unittest.main()
