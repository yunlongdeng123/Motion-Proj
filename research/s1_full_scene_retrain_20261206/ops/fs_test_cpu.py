"""Meaningful CPU checks; never used as a CUDA smoke receipt."""
from pathlib import Path
import sys
import ast
import random
import tempfile
from unittest.mock import patch
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
WORKSPACE = HERE.parents[2]
if not __import__('importlib.util').util.find_spec('typing_extensions'):
    sys.path.insert(0, str(WORKSPACE/'_remote/S1_full_scene_retrain_20261206/cpu_deps'))
import torch
from fs_common import load, write, Sampler, split_check, perturb, local_planes, consolidate, continuation_gate, CAMERAS


def main():
    results = []
    def record(name, **values):
        results.append(dict(check=name, status='PASS', **values))
    files = sorted((HERE/'ops').glob('*.py'))
    for path in files:
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    record('all_python_AST', modules=len(files))
    views = load(HERE/'data/views.json')
    split = load(HERE/'data/split.json')
    split_check(split)
    s = Sampler(views)
    used = [s.views[s.next()] for _ in range(5000)]
    snapshot = s.state()
    first = [s.views[s.next()] for _ in range(50)]
    s.restore(snapshot)
    second = [s.views[s.next()] for _ in range(50)]
    assert first == second and all(v['raw'] in split['fit_raw'] for v in used)
    record('fit140_sampling_and_exact_5k_continuation', draws=5000, replayed=50)
    T = np.array(views[0]['T_source_world_from_camera'])
    E = np.array(views[0]['T_world_from_ego_exposure'])
    yaw = perturb(T, E, 0, 15)
    orbit = perturb(T, E, 0, 15, T[:3, 3]+np.array([20., 0, 0]))
    assert np.linalg.norm(T[:3, 3]-yaw[:3, 3]) == 0
    assert np.linalg.norm(T[:3, 3]-orbit[:3, 3]) > 5
    K = np.array(views[0]['K']); K[:2, 2] -= .5
    rng = np.random.default_rng(7)
    pixels = np.c_[rng.uniform(2, 478, 1000), rng.uniform(2, 318, 1000), np.ones(1000)]
    points = (pixels@np.linalg.inv(K).T)*rng.uniform(1, 200, (1000, 1))
    points = points@T[:3, :3].T+T[:3, 3]
    q0 = (points-T[:3, 3])@T[:3, :3]@K.T
    q1 = (points-yaw[:3, 3])@yaw[:3, :3]@K.T
    H = K@yaw[:3, :3].T@T[:3, :3]@np.linalg.inv(K)
    predicted = q0@H.T
    error = abs(predicted[:, :2]/predicted[:, 2:]-q1[:, :2]/q1[:, 2:]).max()
    assert error < 1e-7
    record('pure_yaw_projection_and_physical_orbit', finite_depth_points=1000, max_error_px=float(error))
    # Tilted road, rather than a global horizontal plane.
    x, y = np.meshgrid(np.arange(-2, 2, .2), np.arange(-2, 2, .2))
    road = np.c_[x.ravel(), y.ravel(), .08*x.ravel()+.03*y.ravel()]
    normal, rmse = local_planes(road)
    truth = np.array([-.08, -.03, 1.]); truth /= np.linalg.norm(truth)
    assert np.max(abs(normal-truth)) < 1e-7 and rmse.max() < 1e-7
    record('sloped_local_road_planes', points=len(road), normal_error=float(abs(normal-truth).max()))
    # Three cameras at a single time are not three temporal observations.
    part = np.c_[road, np.full((len(road), 3), .4), np.ones(len(road)), np.zeros(len(road))]
    one = consolidate([part, part.copy(), part.copy()], allowed_raw=[0])
    assert len(one['rgb']) == 0
    other = part.copy(); other[:, 7] = 1
    two = consolidate([part, other], allowed_raw=[0, 1])
    assert len(two['rgb']) > 100 and two['observations'].min() == 2
    try:
        consolidate([part, other], allowed_raw=[0])
        raise AssertionError('holdout was accepted')
    except ValueError:
        pass
    record('support_temporal_evidence_and_holdout_rejection', accepted_points=len(two['rgb']))
    from fs_losses import objectives, normal_sigma, cyclic_indices
    seen = set()
    for step in range(188):
        seen.update(cyclic_indices(12001, 64, step, 'cpu').tolist())
    assert seen == set(range(12001))
    assert torch.equal(cyclic_indices(12001, 64, 5000, 'cpu'), cyclic_indices(12001, 64, 5000, 'cpu'))
    record('geometry_prior_sampling_covers_every_row', covered_rows=len(seen), independent_of_RNG=True)
    h, w = 9, 10
    rgb = torch.full((3, h, w), .3, requires_grad=True)
    env = torch.full((3, h, w), .55, requires_grad=True)
    alpha = torch.full((1, h, w), .7, requires_grad=True)
    depth = torch.full((1, h, w), 3., requires_grad=True)
    variance = torch.full((1, h, w), .2, requires_grad=True)
    features = torch.full((21, h, w), .2, requires_grad=True)
    sem = torch.zeros((h, w), dtype=torch.long); sem[:3] = 10
    inst = torch.zeros((h, w), dtype=torch.long); inst[-2:] = 10
    pkg = dict(render=rgb, env_rgb_trainable=env, alpha=alpha, depth=depth, depth_variance=variance, feature=features)
    valid = torch.ones((h, w), dtype=torch.bool)
    # Structural term is irrelevant to this targeted gradient routing test.
    loss, terms = objectives(pkg, torch.full_like(rgb, .4), valid, sem, inst, torch.full((h, w), 2.), 1., lambda a, b: 1-((a-b)**2).mean())
    loss.backward()
    assert env.grad[:, :3].abs().sum() > 0 and env.grad[:, 3:].abs().sum() == 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in (rgb, env, alpha, depth, variance, features))
    assert depth.grad[:, :3].abs().sum() == 0 and depth.grad[:, -2:].abs().sum() == 0
    record('sky_only_environment_gradients_and_finite_geometry_loss', torch=str(torch.__version__), gradient_tensors=6)
    R = torch.eye(3)[None]; sigma = torch.tensor([[.1, .1, .015]], requires_grad=True)
    n = torch.tensor([[0., 0., 1.]])
    thickness = normal_sigma(R, sigma, n)
    assert abs(thickness.item()-.015) < 1e-7
    thickness.sum().backward()
    assert torch.equal(sigma.grad, torch.tensor([[0., 0., 1.]]))
    record('road_normal_thickness_preserves_tangent_axes')
    # Full checkpoint implementation on a real CPU Adam graph. This verifies the
    # serialization protocol; native CUDA field restoration remains a GPU task.
    from fs_checkpoint import save, restore, compare
    class Toy:
        def __init__(self):
            self.net = torch.nn.Linear(5, 2)
            self.opt = torch.optim.Adam(self.net.parameters(), lr=.003)
        def payload(self):
            return dict(net=self.net.state_dict(), optimizer=self.opt.state_dict())
        def restore(self, value):
            self.net.load_state_dict(value['net']); self.opt.load_state_dict(value['optimizer'])
        def update(self, sampler):
            index = sampler.next()
            x = torch.rand((8, 5))+float(np.random.random())+random.random()
            loss = self.net(x).square().mean()
            value = float(loss.detach())
            loss.backward(); self.opt.step(); self.opt.zero_grad(set_to_none=True)
            return index, value
    with tempfile.TemporaryDirectory(prefix='S1_cpu_checkpoint_') as temp:
        root = Path(temp)
        write(root/'ready.json', {'test': 'CPU serialization only'})
        data = type('CPUData', (), {})(); data.root = root; data.sampler = Sampler(views)
        torch.manual_seed(19); random.seed(19); np.random.seed(19)
        model = Toy()
        model.update(data.sampler)
        with patch.object(torch.cuda, 'synchronize', lambda: None):
            save(root/'cpu_toy.pt', model, data, 100, 'smoke', {'test': 'CPU_ONLY'})
        next_index, next_loss = model.update(data.sampler)
        after = __import__('copy').deepcopy(model.payload())
        for _ in range(4):
            model.update(data.sampler)
        state, checks = restore(root/'cpu_toy.pt', model, data, {'test': 'CPU_ONLY'})
        i2, l2 = model.update(data.sampler)
        assert i2 == next_index and l2 == next_loss
        compare(after, model.payload())
    record('CPU_Adam_full_state_RNG_sampler_next_step_restore', exact_checks=checks, next_loss_difference=0., native_CUDA_verified=False)
    # Every missing metric, empty payload, wrong checkpoint and pending image
    # verdict must block the long continuation.
    values = dict(front_psnr_drop_db=.1, front_background_psnr_drop_db=.1, front_lpips_increase=.001,
        left_psnr_gain_db=4., right_psnr_gain_db=4., left_lpips_ratio=.7, right_lpips_ratio=.7,
        sky_gray_fraction_supported=.001, sky_seam_jump_gray=2., yaw_overlap_mae_gray=3.,
        novel_supported_depth_p90_m=.3, road_depth_median_m=.14, road_depth_p90_m=.28,
        correct_road_mass=.92, wrong_road_mass=.04, road_alpha_coverage=.99)
    metrics = dict(checkpoint_sha256='CPU_TEST_ONLY', added_step=5000, real_camera_rows=177,
                   novel_probe_rows=66, train_holdout_disjoint=True, values=values)
    visual = dict(checkpoint_sha256='CPU_TEST_ONLY', evidence_sha256='CPU_TEST_ONLY', reviewer='CPU_TEST_ONLY',
                  sky_continuous=True, trees_poles_stable=True, road_stable=True, observed_vehicle_surfaces_stable=True)
    assert continuation_gate(metrics, visual, 'CPU_TEST_ONLY')['status'] == 'PASSED'
    failures = 0
    import copy
    for key in values:
        broken = copy.deepcopy(metrics); del broken['values'][key]
        assert continuation_gate(broken, visual, 'CPU_TEST_ONLY')['status'] == 'BLOCKED'
        broken['values'][key] = float('nan')
        assert continuation_gate(broken, visual, 'CPU_TEST_ONLY')['status'] == 'BLOCKED'
        failures += 2
    for m, v, ck in [({}, {}, 'CPU_TEST_ONLY'), (metrics, {}, 'CPU_TEST_ONLY'), (metrics, visual, 'WRONG')]:
        assert continuation_gate(m, v, ck)['status'] == 'BLOCKED'; failures += 1
    broken = copy.deepcopy(metrics); broken['values']['road_depth_p90_m'] = .51
    assert continuation_gate(broken, visual, 'CPU_TEST_ONLY')['status'] == 'BLOCKED'; failures += 1
    record('5k_fail_closed_gate', rejected_missing_invalid_failed_evidence=failures, fixture_is_scientific_evidence=False)
    # Actual stored failing image, calibrated sampling: exercise the new helper
    # with the old native renders, without claiming a new GPU view.
    from fs_evaluate import bilinear, world_directions
    v = next(v for v in views if v['raw'] == 119 and v['camera'] == CAMERAS[0])
    T0 = np.array(v['T_source_world_from_camera']); T1 = perturb(T0, np.array(v['T_world_from_ego_exposure']), 0, 15)
    base_path = WORKSPACE/'deliverables/research/hugsim_alignment_20261206/geometry/probes_formal/119'
    base = np.array(Image.open(base_path/'delete_a9.png'))/255
    target = np.array(Image.open(base_path/'T2_lat0_yaw15.png'))/255
    q = (world_directions(v, T1)@T0[:3, :3])@np.array(v['K']).T
    warped, overlap = bilinear(base, q[..., 0]/q[..., 2]-.5, q[..., 1]/q[..., 2]-.5)
    mae = float(abs(warped[overlap]-target[overlap]).mean()*255)
    assert 3 < mae < 4
    record('stored_native_yaw_pair_exercises_new_evaluator', mae_gray=mae, new_GPU_render=False)
    write(HERE/'cpu_tests.json', dict(status='PASSED', checks=results, check_groups=len(results),
        training_updates=0, gpu_renders=0, ssh_calls=0, CUDA_smoke_replaced=False))
    print('CPU_TESTS_PASSED', len(results), 'groups')


if __name__ == '__main__':
    main()
