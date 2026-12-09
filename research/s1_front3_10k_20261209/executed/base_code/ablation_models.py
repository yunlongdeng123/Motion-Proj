"""A: bounded actor support; B/C inherit the same geometry constraints."""
import torch
from editable_models import raw_of
from front3_data import historical_front
import torch.nn.functional as F

from confidence import LocalStateMixin, project
from editable_models import CanonicalActors, WorldStatic
from pair_losses import erode
from pair_render import raster, states
from utils.general_utils import build_rotation


def actor_indices(model):
    dense = torch.zeros_like(model._actor_id)
    for actor, index in model.bank.index.items():
        dense[model._actor_id == actor] = index
    return dense


class ConstrainedStatic(LocalStateMixin, WorldStatic):
    pass


class ConstrainedActors(LocalStateMixin, CanonicalActors):
    def shape_regularizers(self):
        dense = actor_indices(self)
        rotation = build_rotation(self.get_rotation)
        extent = self.bank.args.ablation_support_sigma * torch.sqrt(
            (rotation.square() * self.get_scaling[:, None, :].square()).sum(-1).clamp_min(1e-14))
        half = self.bank.half_dims[dense]
        violation = F.relu((self._xyz.abs() + extent - half) / self.bank.scale)
        bounds = []
        scales = []
        for actor in self.bank.actor_ids:
            select = self._actor_id == actor
            if not select.any():
                continue
            error = violation[select].square().mean(-1)
            worst = max(1, int(.10 * len(error)))
            bounds.append(error.topk(worst, sorted=False).values.mean())
            sigma_error = F.relu(self.get_scaling[select] / self.bank.scale
                                 - self.bank.args.editable_vehicle_scale_max_m).square().mean(-1)
            scales.append(sigma_error.topk(worst, sorted=False).values.mean())
        return torch.stack(bounds).mean(), torch.stack(scales).mean()

    @torch.no_grad()
    def constrain(self):
        dense = actor_indices(self)
        rotation = build_rotation(self.get_rotation)
        extent = self.bank.args.ablation_support_sigma * torch.sqrt(
            (rotation.square() * self.get_scaling[:, None, :].square()).sum(-1).clamp_min(1e-14))
        allowed = self.bank.half_dims[dense] + self.bank.args.editable_init_box_margin_m * self.bank.scale
        ratio = (extent / (.85 * allowed)).amax(-1).clamp_min(1)
        self._scaling.sub_(ratio.log()[:, None])
        extent = extent / ratio[:, None]
        limit = (allowed - extent).clamp_min(.005 * self.bank.scale)
        self._xyz.copy_(torch.maximum(-limit, torch.minimum(limit, self._xyz)))


def static_geometry_loss(camera, package, static, args, bank, sgcm, confidence=None):
    labels = torch.as_tensor(camera.objects, device='cuda').long().reshape(1, 320, 480)
    measured = camera.pts_depth.cuda()
    valid = erode((labels == 0).float(), 2).bool()
    valid = valid & (measured > .5 * bank.scale) & (measured < 80 * bank.scale)
    expected = package['static_depth'] / package['static_alpha'].clamp_min(1e-5)
    weight = valid.float()
    if confidence is not None:
        weight = weight * confidence.row(camera)['geometry'][None]
    tolerance = .5 + .02 * (measured / bank.scale)
    residual = (expected-measured) / bank.scale / tolerance
    depth_loss = ((torch.sqrt(residual.square()+1e-4)-.01)*weight).sum() / weight.sum().clamp_min(1)
    support = (F.relu(.7-package['static_alpha'])*weight).sum() / weight.sum().clamp_min(1)
    plane = torch.as_tensor(sgcm.plane_model, device='cuda', dtype=static._xyz.dtype)
    normal = plane[:3] / plane[:3].norm()
    # Ground eligibility is observation-based, with no RGB residual threshold.
    with torch.no_grad():
        xyz = static.get_xyz.detach()
        height = (xyz @ normal + plane[3]/plane[:3].norm()) / bank.scale
        uv, _, inside = project(xyz, camera)
        is_measured_bg = valid[0, uv[:, 1], uv[:, 0]]
        eligible = inside & is_measured_bg & (height.abs() < .35)
    if eligible.any():
        rotation = build_rotation(static.get_rotation[eligible])
        axis = normal @ rotation
        sigma_normal = torch.sqrt((axis.square()*static.get_scaling[eligible].square()).sum(-1).clamp_min(1e-14)) / bank.scale
        normal_loss = F.relu(sigma_normal-args.ablation_road_thickness_m).square().mean()
    else:
        normal_loss = static._scaling.sum()*0
    loss = args.ablation_static_depth_weight*(depth_loss+.1*support) + args.ablation_road_normal_weight*normal_loss
    stats = {'static_depth_loss': float(depth_loss.detach()), 'depth_anchor_pixels': int(valid.sum()),
             'road_normal_loss': float(normal_loss.detach()), 'road_normal_kernels': int(eligible.sum())}
    return loss, stats


def projection_loss(camera, static, dynamic, env, bank, args, step):
    if step % args.ablation_projection_interval:
        return dynamic._opacity.sum()*0, {'projection_checks': 0}
    labels = torch.as_tensor(camera.objects, device='cuda').long()
    candidates = [actor for actor in bank.actor_ids if (labels == actor).sum() >= 8]
    if not candidates:
        return dynamic._opacity.sum()*0, {'projection_checks': 0}
    actor = candidates[(step // args.ablation_projection_interval) % len(candidates)]
    index = bank.index[actor]
    raw = raw_of(camera)
    half = bank.half_dims[index].detach() + args.editable_init_box_margin_m*bank.scale
    corners = dynamic._xyz.new_tensor([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                                      [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]]) * half
    if historical_front(camera):
        position = bank.base_positions[raw, index]
        quaternion = bank.base_quaternions[raw, index]
    else:
        positions, quaternions = bank.base_pose(camera.timestamp)
        position = positions[index]
        quaternion = quaternions[index]
    rotation = build_rotation(quaternion[None])[0]
    corners = corners @ rotation.T + position
    hom = torch.cat((corners, torch.ones_like(corners[:, :1])), 1)
    view_z = (hom @ camera.world_view_transform[:, 2:3])[:, 0]
    if (view_z <= .2*bank.scale).any():
        return dynamic._opacity.sum()*0, {'projection_checks': 0}
    clip = hom @ camera.full_proj_transform
    uv = (clip[:, :2]/clip[:, 3:4]+1) * corners.new_tensor([480, 320])/2-.5
    lower = (uv.amin(0)-2).floor().long().clamp_min(0)
    upper = (uv.amax(0)+3).ceil().long()
    upper = torch.minimum(upper, upper.new_tensor([480, 320]))
    negative = dynamic._xyz.new_ones((1, 320, 480))
    negative[:, lower[1]:upper[1], lower[0]:upper[0]] = 0
    if hasattr(camera, 'valid_pixels'):
        negative *= camera.valid_pixels.to(negative.device)
    _, state = states(camera, static, dynamic, args)
    state = dict(state, mask=state['mask'] & (dynamic._actor_id == actor))
    _, feature, _, _ = raster(camera, args, static.active_sh_degree, state, False)
    denominator = ((upper-lower).clamp_min(1)).prod().to(feature.dtype)
    outside = (feature[-1:] * negative).sum()/denominator
    loss = args.ablation_projection_weight * args.ablation_projection_interval * outside
    return loss, {'projection_checks': 1, 'projection_actor': actor,
                  'projection_outside_alpha_per_box_area': float(outside.detach())}


def confidence_routed_rgb(package, info, args, maps, camera):
    from pair_losses import masked_photo
    row = maps.row(camera)
    bg = (info['labels'] == 0).float() * row['owner'][None]
    sky = erode(info['sky'] * (info['labels'] == 0).float(), 2)
    routed = masked_photo(package['render'], info['gt'], bg)
    routed = routed + args.hybrid_lambda_static_rgb*masked_photo(package['render_s'], info['gt'], bg)
    routed = routed + args.hybrid_lambda_sky_rgb*masked_photo(package['render_s'], info['gt'], sky)
    environment = masked_photo(package['render'], info['gt'], sky)
    environment = environment + (args.hybrid_lambda_static_rgb+args.hybrid_lambda_sky_rgb)*masked_photo(package['render_s'], info['gt'], sky)
    return routed, environment, bg
