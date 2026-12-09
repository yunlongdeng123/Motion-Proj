"""Detached training-only observation confidence and row-wise update control."""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from editable_models import raw_of
from front3_data import CAMERAS, historical_front, observation_key
from pair_losses import erode
from utils.general_utils import build_rotation


def project(points, camera):
    hom = torch.cat((points, torch.ones_like(points[:, :1])), 1)
    clip = hom @ camera.full_proj_transform
    uv = ((clip[:, :2] / clip[:, 3:4].clamp_min(1e-8) + 1)
          * points.new_tensor([camera.image_width, camera.image_height]) / 2 - .5)
    depth = (hom @ camera.world_view_transform[:, 2:3])[:, 0]
    xy = uv.round().long()
    valid = ((depth > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < camera.image_width)
             & (xy[:, 1] >= 0) & (xy[:, 1] < camera.image_height))
    xy[:, 0].clamp_(0, camera.image_width - 1)
    xy[:, 1].clamp_(0, camera.image_height - 1)
    return xy, depth, valid


class ObservationConfidence:
    @staticmethod
    def key(camera):
        return raw_of(camera) if historical_front(camera) else observation_key(camera)

    def row(self, camera):
        return self.rows[self.key(camera)]

    def __init__(self, scene, bank, args):
        self.args = args
        self.bank = bank
        self.rows = {}
        cameras = {observation_key(cam): cam for cam in scene.getTrainCameras()}
        camera_names = CAMERAS if args.get('front3_views') else CAMERAS[:1]
        assert set(cameras) == {
            (raw, name) for raw in range(199) if raw % 5 != 4 for name in camera_names
        }
        with torch.no_grad():
            base = {
                key: (bank.base_positions[key[0]], bank.base_quaternions[key[0]])
                if historical_front(camera) else bank.base_pose(camera.timestamp)
                for key, camera in cameras.items()
            }
            rotations = {key: build_rotation(q) for key, (_, q) in base.items()}
            for (raw, name), camera in sorted(cameras.items()):
                labels = torch.as_tensor(camera.objects, device='cuda').long().reshape(320, 480)
                depth = camera.pts_depth.cuda()[0]
                reliability = torch.zeros_like(depth)
                for actor in [0] + list(args.dynamic_actor_ids):
                    mask = (labels == actor).float()[None]
                    neighborhood = F.avg_pool2d(mask[None], 5, 1, 2)[0, 0]
                    reliability += mask[0] * (.25 + .75 * neighborhood)
                valid = (depth > .5 * bank.scale) & (depth < 80 * bank.scale)
                y, x = torch.nonzero(valid, as_tuple=True)
                z = depth[y, x]
                view_points = torch.stack(((x + .5 - camera.cx) / camera.fx * z,
                                           (y + .5 - camera.cy) / camera.fy * z, z), 1)
                world = (torch.cat((view_points, torch.ones_like(z[:, None])), 1)
                         @ camera.world_view_transform.inverse())[:, :3]
                count = torch.zeros_like(z)
                agree = torch.zeros_like(z)
                # Repeated evidence is accumulated only from other training frames.
                neighbors = sorted((r for r, c in cameras if c == name and 0 < abs(r - raw) <= 10),
                                   key=lambda r: (abs(r - raw), r))[:4]
                source_actor = labels[y, x]
                for other_raw in neighbors:
                    other = cameras[other_raw, name]
                    warped = world.clone()
                    for actor, dense in bank.index.items():
                        take = source_actor == actor
                        if not take.any():
                            continue
                        p0 = base[raw, name][0][dense]
                        p1 = base[other_raw, name][0][dense]
                        r0 = rotations[raw, name][dense]
                        r1 = rotations[other_raw, name][dense]
                        warped[take] = ((world[take] - p0) @ r0) @ r1.T + p1
                    uv, target_z, inside = project(warped, other)
                    other_depth = other.pts_depth.cuda()[0][uv[:, 1], uv[:, 0]]
                    other_labels = torch.as_tensor(other.objects, device='cuda').long().reshape(320, 480)
                    label_match = other_labels[uv[:, 1], uv[:, 0]] == source_actor
                    tolerance = args.ablation_depth_agreement_m * bank.scale + .02 * target_z
                    # Behind a measured foreground surface is unobserved in that view.
                    observable = inside & (other_depth > 0) & (target_z <= other_depth + tolerance)
                    consistent = observable & label_match & ((target_z - other_depth).abs() <= tolerance)
                    count += observable.float()
                    agree += consistent.float()
                geometric = torch.full_like(depth, .35)
                evidence = (.5 + .5 * agree / count.clamp_min(1)).clamp(.5, 1)
                geometric[y, x] = evidence
                # Sparse LiDAR remains the supervision domain. Confidence does not invent depth.
                self.rows[self.key(camera)] = dict(labels=labels, owner=reliability.detach(),
                                      geometry=geometric.detach(), depth=depth.detach(),
                                      measured=valid.detach(), repeated_agreements=int(agree.sum()),
                                      repeated_observations=int(count.sum()))
        serial = {
            str(raw) if len(camera_names) == 1 else f'{raw:03d}/{name}': {
                field: self.row(camera)[field].cpu() for field in ('owner', 'geometry', 'measured')
            }
            for (raw, name), camera in cameras.items()
        }
        path = Path(args.model_path) / 'training_confidence.pt'
        torch.save(serial, path)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
        receipt = {'status': 'PASS_TRAINING_ONLY_CONFIDENCE',
                   'frames': sorted({raw for raw, _ in cameras}), 'observations': len(cameras),
                   'heldout_frames_used': 0, 'map_sha256': digest.hexdigest(),
                   'repeated_agreements': sum(r['repeated_agreements'] for r in self.rows.values()),
                   'repeated_observations': sum(r['repeated_observations'] for r in self.rows.values()),
                   'source': 'fixed GT labels, measured depth and tracked SE3 across training frames',
                   'model_residual_used_for_confidence': False}
        (Path(args.model_path) / 'confidence_receipt.json').write_text(json.dumps(receipt, indent=2))
        print('CONFIDENCE_READY ' + json.dumps(receipt), flush=True)

    def sample(self, model, xyz, camera, actor_ids=None):
        row = self.row(camera)
        if actor_ids is not None:
            p, q, _ = self.bank.pose(camera.timestamp)
            dense = torch.zeros_like(actor_ids)
            for actor, index in self.bank.index.items():
                dense[actor_ids == actor] = index
            rotation = build_rotation(q)[dense]
            xyz = torch.bmm(rotation, xyz[:, :, None])[:, :, 0] + p[dense]
        uv, depth, inside = project(xyz, camera)
        xx, yy = uv[:, 0], uv[:, 1]
        label = row['labels'][yy, xx]
        expected = torch.zeros_like(label) if actor_ids is None else actor_ids
        owner = row['owner'][yy, xx]
        geom = row['geometry'][yy, xx]
        observed_depth = row['depth'][yy, xx]
        tolerance = self.args.ablation_depth_agreement_m * self.bank.scale + .02 * depth
        behind = (observed_depth > 0) & (depth > observed_depth + tolerance)
        observed = inside & ~behind
        if hasattr(camera, 'valid_pixels'):
            observed &= camera.valid_pixels.to(device=inside.device)[0, yy, xx]
        ownership = torch.where(label == expected, owner, owner * .15)
        confidence = (ownership * (.5 + .5 * geom)).clamp(0, 1)
        return confidence, observed, uv, depth

    @torch.no_grad()
    def attach(self, models, camera, package, step):
        row = self.row(camera)
        error_map = (package['render'].detach() - camera.original_image.cuda()).abs().mean(0)
        model_depth = package['depth'].detach()[0] / package['alpha'].detach()[0].clamp_min(1e-5)
        depth_error = ((model_depth - row['depth']).abs() / self.bank.scale / .5).clamp(0, 1)
        error_map = torch.maximum((error_map / .10).clamp(0, 1), depth_error * row['measured'])
        for model in models:
            model.abc_camera = camera
            model.abc_step = step
            model.abc_evidence = self
            actors = model._actor_id if getattr(model, '_actor_id', None) is not None else None
            confidence, observed, uv, _ = self.sample(model, model.get_xyz.detach(), camera, actors)
            previous = model.abc_confidence
            updated = self.args.ablation_confidence_ema * previous + (1-self.args.ablation_confidence_ema) * confidence
            model.abc_confidence = torch.where(observed, updated, previous)
            model.abc_error = error_map[uv[:, 1], uv[:, 0]]


class LocalStateMixin:
    def initialize_local_state(self, args):
        self.abc_args = args
        self.abc_step = 0
        self.abc_evidence = None
        self.abc_camera = None
        self.abc_confidence = torch.full((len(self.get_xyz),), args.ablation_birth_confidence, device='cuda')
        self.abc_birth = torch.zeros(len(self.get_xyz), device='cuda', dtype=torch.long)
        self.abc_error = torch.ones(len(self.get_xyz), device='cuda')
        self.abc_rejected_births = 0

    def local_state(self):
        return {'confidence': self.abc_confidence, 'birth': self.abc_birth,
                'rejected_births': self.abc_rejected_births}

    def restore_local_state(self, state, args, step):
        self.initialize_local_state(args)
        self.abc_confidence = state['confidence'].cuda()
        self.abc_birth = state['birth'].cuda()
        self.abc_rejected_births = state['rejected_births']
        self.abc_step = step
        assert len(self.abc_birth) == len(self.get_xyz)

    def _prune_optimizer(self, keep):
        values = super()._prune_optimizer(keep)
        if hasattr(self, 'abc_confidence'):
            self.abc_confidence = self.abc_confidence[keep]
            self.abc_birth = self.abc_birth[keep]
            self.abc_error = self.abc_error[keep]
        return values

    def prune_points(self, reject):
        super().prune_points(reject)
        assert len(self.abc_confidence) == len(self.get_xyz)
        assert len(self.abc_birth) == len(self.get_xyz)

    def cat_tensors_to_optimizer(self, tensors):
        values = super().cat_tensors_to_optimizer(tensors)
        if hasattr(self, 'abc_confidence'):
            count = len(tensors['xyz'])
            confidence = torch.full((count,), self.abc_args.ablation_birth_confidence, device='cuda')
            birth = torch.full((count,), self.abc_step, device='cuda', dtype=torch.long)
            self.abc_confidence = torch.cat((self.abc_confidence, confidence))
            self.abc_birth = torch.cat((self.abc_birth, birth))
            self.abc_error = torch.cat((self.abc_error, torch.ones(count, device='cuda')))
        return values

    def densification_postfix(self, *args, **kwargs):
        values = list(args)
        if (hasattr(self, 'abc_args') and self.abc_args.ablation_spatial
                and self.abc_camera is not None and len(values[0])):
            actors = kwargs.get('new_actor_id', values[10] if len(values) > 10 else None)
            confidence, observed, _, _ = self.abc_evidence.sample(self, values[0], self.abc_camera, actors)
            reject = observed & (confidence < self.abc_args.ablation_densify_confidence)
            if reject.any():
                values[3] = values[3].clone()
                values[3][reject] = -30
                self.abc_rejected_births += int(reject.sum())
        super().densification_postfix(*values, **kwargs)

    def add_densification_stats(self, viewspace, visible):
        if self.abc_args.ablation_spatial:
            visible = visible & (self.abc_confidence >= self.abc_args.ablation_densify_confidence)
        return super().add_densification_stats(viewspace, visible)

    @torch.no_grad()
    def controlled_optimizer_step(self):
        args = self.abc_args
        if not args.ablation_spatial:
            self.optimizer.step()
            return {'controlled_rows': 0}
        confidence = self.abc_confidence
        geometric = args.ablation_confidence_floor + (1-args.ablation_confidence_floor) * confidence
        appearance = torch.ones_like(confidence)
        if args.ablation_annealing:
            age = (self.abc_step - self.abc_birth).clamp_min(0).float()
            warm = torch.exp(-age / args.ablation_birth_warmup)
            temperature = torch.maximum(warm, self.abc_error).clamp(args.ablation_stable_geometry_floor, 1)
            geometric = geometric * temperature
            appearance = .4 + .6 * confidence
        parameters = [(group['name'], group['params'][0]) for group in self.optimizer.param_groups]
        before = {name: param.detach().clone() for name, param in parameters
                  if name in ['xyz', 'scaling', 'rotation', 'opacity', 'f_dc', 'f_rest']}
        self.optimizer.step()
        maximum_uncontrolled = 0.
        maximum_controlled = 0.
        for name, parameter in parameters:
            if name not in before:
                continue
            factor = appearance if name in ['f_dc', 'f_rest'] else geometric
            delta = parameter - before[name]
            maximum_uncontrolled = max(maximum_uncontrolled, float(delta.abs().max()))
            shape = (len(factor),) + (1,) * (delta.ndim-1)
            parameter.copy_(before[name] + delta * factor.reshape(shape))
            maximum_controlled = max(maximum_controlled, float((parameter-before[name]).abs().max()))
        return {'controlled_rows': len(confidence), 'geometry_factor_mean': float(geometric.mean()),
                'geometry_factor_min': float(geometric.min()),
                'adam_delta_max_before': maximum_uncontrolled,
                'adam_delta_max_after': maximum_controlled}
