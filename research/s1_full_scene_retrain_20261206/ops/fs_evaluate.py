"""Real-camera quality and frozen physical viewpoints; unknown rays stay unknown."""
from pathlib import Path
from contextlib import contextmanager
import random
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from fs_common import CAMERAS, write, backproject, local_planes, sha, load


@contextmanager
def preserved_rng():
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
    try:
        yield
    finally:
        random.setstate(state[0]); np.random.set_state(state[1])
        torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])


def save_rgb(path, rgb):
    a = rgb.detach().cpu().numpy().transpose(1, 2, 0) if torch.is_tensor(rgb) else rgb
    Image.fromarray(np.rint(np.clip(a, 0, 1)*255).astype('uint8')).save(path)


def bilinear(im, u, v):
    h, w = im.shape[:2]
    ok = (u >= 2) & (v >= 2) & (u < w-3) & (v < h-3)
    x = np.clip(np.floor(u).astype(int), 0, w-2)
    y = np.clip(np.floor(v).astype(int), 0, h-2)
    du, dv = (u-x)[..., None], (v-y)[..., None]
    out = (im[y, x]*(1-du)+im[y, x+1]*du)*(1-dv)+(im[y+1, x]*(1-du)+im[y+1, x+1]*du)*dv
    return out, ok


def world_directions(v, T):
    y, x = np.indices((v['H'], v['W']))
    return np.stack((x+.5, y+.5, np.ones_like(x)), -1)@np.linalg.inv(np.array(v['K'])).T@T[:3, :3].T


def sky_reference(data, views, target, T):
    rays = world_directions(target, T)
    weight = np.zeros(rays.shape[:2])
    color = np.zeros_like(rays)
    for source in views:
        rgb, valid, sem, _, _ = data.arrays(source)
        R = np.array(source['T_source_world_from_camera'])[:3, :3]
        q = (rays@R)@np.array(source['K']).T
        u, v = q[..., 0]/q[..., 2].clip(1e-6)-.5, q[..., 1]/q[..., 2].clip(1e-6)-.5
        warped, inside = bilinear(rgb.transpose(1, 2, 0), u, v)
        x = np.clip(np.rint(u).astype(int), 0, target['W']-1)
        y = np.clip(np.rint(v).astype(int), 0, target['H']-1)
        # Erode sky boundaries in the source labels, independently of render.
        from scipy.ndimage import binary_erosion
        sky = binary_erosion(valid & (sem == 10), iterations=3)
        mask = inside & (q[..., 2] > 0) & sky[y, x]
        color += warped*mask[..., None]
        weight += mask
    return color/weight.clip(1)[..., None], weight > 0


def gt_cloud(data, views):
    parts, road_parts = [], []
    for v in views:
        _, valid, sem, instance, depth = data.arrays(v)
        xyz, y, x = backproject(depth, np.array(v['K']), np.array(v['T_source_world_from_camera']))
        good = valid[y, x] & (sem[y, x] <= 9) & (instance[y, x] == 0)
        parts.append(xyz[good])
        road_parts.append(xyz[good & (sem[y, x] == 0)])
    return np.concatenate(parts), np.concatenate(road_parts)


def independent_depth(r, cloud, v, T):
    from components import rotation
    from native_runtime import SOURCE
    M = np.loadtxt(SOURCE/'inputs/transform_matrix.txt')
    model_points = cloud@M[:3, :3].T+M[:3, 3]
    center = T[:3, 3]@M[:3, :3].T+M[:3, 3]
    p, q, avail = r.bundle.bank.pose(max(-1.98, min(1.98, v['model_timestamp'])))
    p, R, half = p.cpu().numpy(), rotation(q).cpu().numpy(), r.bundle.bank.half_dims.cpu().numpy()
    visible = np.ones(len(cloud), bool)
    # Fixed GT track boxes; never use the learned actor alpha to choose evidence.
    for j in np.flatnonzero(avail.cpu().numpy()):
        o = (center-p[j])@R[j]
        d = (model_points-center)@R[j]
        parallel = abs(d) < 1e-9
        denom = np.where(parallel, 1., d)
        t0, t1 = (-half[j]-o)/denom, (half[j]-o)/denom
        lo = np.where(parallel, -np.inf, np.minimum(t0, t1))
        hi = np.where(parallel, np.inf, np.maximum(t0, t1))
        miss = (parallel & (abs(o) > half[j])).any(1)
        entry, exit = lo.max(1), hi.min(1)
        occluded = (~miss) & (exit >= np.maximum(entry, 0)) & (entry < 1-.02) & (exit > 0)
        visible &= ~occluded
    pc = (cloud-T[:3, 3])@T[:3, :3]
    q = pc@np.array(v['K']).T
    uv = q[:, :2]/q[:, 2:].clip(1e-6)
    good = visible & (pc[:, 2] > .2) & (pc[:, 2] < 60) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < v['W']) & (uv[:, 1] < v['H'])
    xy = np.floor(uv[good]).astype(int)
    depth = np.full(v['W']*v['H'], np.inf, dtype='float32')
    np.minimum.at(depth, xy[:, 1]*v['W']+xy[:, 0], pc[good, 2])
    depth = depth.reshape(v['H'], v['W'])
    return np.where(np.isfinite(depth), depth, 0)


def evaluate(r, data, out, quick=False, checkpoint_sha256=None):
    with preserved_rng(), torch.no_grad():
        return _evaluate(r, data, Path(out), quick, checkpoint_sha256)


def _evaluate(r, data, out, quick, checkpoint_sha256):
    import lpips
    from components import rotation
    from gaussian_renderer import merge_kwargs
    from native_runtime import SOURCE
    out.mkdir(parents=True, exist_ok=False)
    raws = [4, 39, 119] if quick else data.split['regression_raw']+data.split['incremental_holdout_raw']
    real = [v for v in data.views if v['raw'] in raws]
    metric = lpips.LPIPS(net='alex').cuda().eval()
    M = np.loadtxt(SOURCE/'inputs/transform_matrix.txt')
    inv = np.linalg.inv(M)
    _, surface = gt_cloud(data, real)
    _, ids = np.unique(np.floor(surface/.2).astype(int), axis=0, return_index=True)
    surface = surface[ids]
    if len(surface) > 100000:
        surface = surface[np.linspace(0, len(surface)-1, 100000).astype(int)]
    normals, _ = local_planes(surface)
    tree = cKDTree(surface[:, :2])
    first = data.camera(r, real[0])
    s, _ = r.bundle.states(first, delete=10)
    world = s['means3D'].cpu().numpy()@inv[:3, :3].T+inv[:3, 3]
    dist, near = tree.query(world[:, :2])
    known = dist < .45
    n = normals[near]
    height = abs(((world-surface[near])*n).sum(1))
    n_model = n@(M[:3, :3]/r.scale).T
    R = rotation(s['rotations']).cpu().numpy()
    sigma = np.sqrt(((np.einsum('ni,nij->nj', n_model, R)*s['scales'].cpu().numpy()/r.scale)**2).sum(1))
    good = known & (height <= .15) & (sigma <= .1)
    tags = torch.tensor(np.c_[good, known & ~good, np.zeros(len(good))], device='cuda', dtype=torch.float32)
    rows, road_errors, masses, coverages = [], [], [], []
    for v in real:
        cam = data.camera(r, v)
        gt0, valid0, sem, inst, depth = data.arrays(v)
        gt, valid = torch.tensor(gt0, device='cuda'), torch.tensor(valid0, device='cuda')
        pkg = r.bundle.render(cam, aux=False)
        rgb = pkg['render'].clamp(0, 1)
        def psnr(mask):
            if not mask.any():
                return None
            return float(-10*torch.log10((rgb[:, mask]-gt[:, mask]).square().mean().clamp_min(1e-12)))
        road = valid0 & (sem == 0) & (inst == 0) & (depth > .2) & (depth < 30)
        road_t = torch.tensor(road, device='cuda')
        deleted = r.bundle.render(cam, delete=10, aux=False)
        alpha = deleted['alpha'][0]
        pred = deleted['depth'][0]/alpha.clamp_min(1e-6)/r.scale
        s, d = r.bundle.states(cam, delete=10)
        mass = r.bundle._pass(cam, merge_kwargs(dict(s, colors_precomp=tags), dict(d, colors_precomp=torch.zeros_like(d['means3D']))))[0][:2]
        if road.any():
            road_errors.extend(abs(pred[road_t].cpu().numpy()-depth[road]).tolist())
            masses.append((mass/alpha.clamp_min(1e-6)[None])[:, road_t].cpu().numpy())
            coverages.extend((alpha[road_t] >= .95).cpu().numpy().tolist())
        rows.append(dict(raw=v['raw'], camera=v['camera'], cohort='regression39' if v['raw'] in data.split['regression_raw'] else 'incremental20',
                         psnr=psnr(valid), background_psnr=psnr(valid & torch.tensor(inst == 0, device='cuda')),
                         lpips=float(metric(rgb[None]*2-1, gt[None]*2-1)), road_support=int(road.sum())))
        save_rgb(out/f'{v["raw"]:03}_{v["camera"]}.png', rgb)
    camera_summary = {c: {k: float(np.mean([z[k] for z in rows if z['camera'] == c and z[k] is not None])) for k in ('psnr', 'background_psnr', 'lpips')} for c in CAMERAS}
    mass = np.concatenate(masses, 1)
    values = dict(road_depth_median_m=float(np.median(road_errors)), road_depth_p90_m=float(np.quantile(road_errors, .9)),
                  correct_road_mass=float(mass[0].mean()), wrong_road_mass=float(mass[1].mean()), road_alpha_coverage=float(np.mean(coverages)))
    del tags, R, s, d, mass, pkg, deleted
    # Six known regression timestamps; every case uses identical physical time.
    probes = []
    errors, yaw_errors, gray_n, sky_n, jumps = [], [], 0, 0, []
    probe_raws = [4, 39, 119] if quick else [4, 39, 119, 134, 170, 194]
    frozen_packets = load(Path(__file__).resolve().parent.parent/'data/viewpoint_packets.json')['packets']
    for raw in probe_raws:
        rig = [next(v for v in data.views if v['raw'] == raw and v['camera'] == c) for c in CAMERAS]
        front = rig[0]
        T0 = np.array(front['T_source_world_from_camera'])
        cases = [p for p in frozen_packets if p['raw'] == raw]
        cloud, _ = gt_cloud(data, rig)
        base_rgb = None
        for packet in cases:
            name = packet['case']
            angle = int(name[3:]) if name.startswith('yaw') else (int(name[5:]) if name.startswith('orbit') else 0)
            lat = int(name[3:]) if name.startswith('lat') else 0
            T = np.array(packet['cameras'][0]['T_source_world_from_camera'])
            for camera_index, original in enumerate(rig):
                targetT = np.array(packet['cameras'][camera_index]['T_source_world_from_camera'])
                cam = r.camera(raw, np.array(original['K']), targetT, original['W'], original['H'], original['model_timestamp'])
                pkg = r.bundle.render(cam, aux=False)
                static_state, dynamic_state = r.bundle.states(cam)
                joint_static = r.bundle._pass(cam, merge_kwargs(static_state,
                    dict(dynamic_state, colors_precomp=torch.zeros_like(dynamic_state['means3D']))))[0]
                # Preserve exactly the full opacity/order: isolated standalone
                # static/dynamic renders are not visible RGB contributions.
                joint_dynamic = pkg['raw_rgb']-joint_static
                deleted = r.bundle.render(cam, delete=10, aux=False)
                prefix = f'{raw:03}_{name}_{original["camera"]}'
                save_rgb(out/(prefix+'.png'), pkg['render'])
                save_rgb(out/(prefix+'_delete_a9.png'), deleted['render'])
                np.savez_compressed(out/(prefix+'_fields.npz'),
                    raw_rgb=pkg['raw_rgb'].cpu().numpy(), alpha=pkg['alpha'].cpu().numpy(),
                    environment=pkg['env_rgb'].cpu().numpy(), environment_contribution=((1-pkg['alpha'])*pkg['env_rgb']).cpu().numpy(),
                    expected_depth_m=(pkg['depth']/pkg['alpha'].clamp_min(1e-6)/r.scale).cpu().numpy(),
                    depth_variance_m2=(pkg['depth_variance']/r.scale**2).cpu().numpy(),
                    static_visible_contribution_rgb=joint_static.cpu().numpy(),
                    dynamic_visible_contribution_rgb=joint_dynamic.cpu().numpy(),
                    requested_T_source_world_from_camera=targetT,
                    actual_model_c2w=cam.c2w.cpu().numpy())
                if camera_index:
                    continue
                rgb = pkg['render'].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                if name == 'yaw+0':
                    base_rgb = rgb
                expected = (pkg['depth'][0]/pkg['alpha'][0].clamp_min(1e-6)/r.scale).cpu().numpy()
                measured = independent_depth(r, cloud, front, T)
                known = measured > 0
                e = abs(expected[known]-measured[known])
                errors.extend(e.tolist())
                target_sky, sky = sky_reference(data, rig, front, T)
                env = pkg['env_rgb'].cpu().numpy().transpose(1, 2, 0)
                gray = (abs(env-.5).max(-1) < 5/255) & (abs(target_sky-.5).max(-1) > 15/255)
                gray_n += int((gray & sky).sum()); sky_n += int(sky.sum())
                valid_edge = sky[:, 1:] & sky[:, :-1]
                edge = abs(np.diff(env-target_sky, axis=1)).mean(-1)*255
                for col in range(edge.shape[1]):
                    if valid_edge[:, col].sum() >= 20:
                        jumps.append(float(np.median(edge[valid_edge[:, col], col])))
                mae = None
                if name.startswith('yaw') and angle != 0:
                    rays = world_directions(front, T)
                    q = (rays@T0[:3, :3])@np.array(front['K']).T
                    warped, overlap = bilinear(base_rgb, q[..., 0]/q[..., 2]-.5, q[..., 1]/q[..., 2]-.5)
                    mae = float(abs(warped[overlap]-rgb[overlap]).mean()*255)
                    yaw_errors.append(mae)
                probes.append(dict(raw=raw, case=name, yaw_deg=angle, lateral_m=lat,
                                   centre_displacement_m=float(np.linalg.norm(T[:3, 3]-T0[:3, 3])),
                                   observed_depth_pixels=int(known.sum()), depth_p90_m=None if not len(e) else float(np.quantile(e, .9)),
                                   sky_supported_pixels=int(sky.sum()), yaw_overlap_mae_gray=mae))
    values.update(sky_gray_fraction_supported=gray_n/max(1, sky_n), sky_seam_jump_gray=max(jumps) if jumps else None,
                  yaw_overlap_mae_gray=max(yaw_errors) if yaw_errors else None,
                  novel_supported_depth_p90_m=float(np.quantile(errors, .9)) if errors else None)
    result = dict(status='MEASURED', added_step=r.bundle.step-10000, real_camera_rows=len(rows), novel_probe_rows=len(probes),
                  checkpoint_sha256=checkpoint_sha256 if checkpoint_sha256 else (r.checkpoint_sha256 if r.bundle.step == 10000 else None),
                  parent_sha256=r.checkpoint_sha256, inputs_ready_sha256=sha(data.root/'ready.json'),
                  rows=rows, probes=probes, cameras=camera_summary, values=values, train_holdout_disjoint=True,
                  geometry_definition='expected optical-z and independent sparse LiDAR support; not first-surface depth',
                  unknown_domain='unobserved directions and finite-depth occlusions remain unknown; no novel-view RGB truth claimed')
    write(out/'metrics.json', result)
    return result
