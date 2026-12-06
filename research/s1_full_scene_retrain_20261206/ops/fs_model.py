"""Complete native S1 background, observed actors, sky and measured static support."""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from fs_common import ATTRS, PARENT_SHA
from fs_losses import normal_sigma, cyclic_indices


class FullScene:
    def __init__(self, runtime, inputs, config):
        self.r, self.b = runtime, runtime.bundle
        self.inputs, self.config = Path(inputs), config
        self.scale = runtime.scale
        assert runtime.checkpoint_sha256 == PARENT_SHA
        from native_runtime import SOURCE
        self.M = np.loadtxt(SOURCE/'inputs/transform_matrix.txt')
        inv = np.linalg.inv(self.M)
        a = np.load(self.inputs/'supports.npz')
        world = a['xyz_world'].astype(float)
        normal = a['normal_world'] @ (self.M[:3, :3]/self.scale).T
        self.road_extra = torch.tensor(a['road_candidate'], device='cuda')
        tangent = np.tile([1., 0., 0.], (len(world), 1))
        tangent -= normal*(tangent*normal).sum(1)[:, None]
        bad = np.linalg.norm(tangent, axis=1) < .01
        tangent[bad] = np.cross(normal[bad], [0., 1., 0.])
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        basis = np.stack((tangent, np.cross(normal, tangent), normal), -1)
        q = Rotation.from_matrix(basis).as_quat()[:, [3, 0, 1, 2]]
        sigma = np.tile([.07, .07, .07], (len(world), 1))
        sigma[a['road_candidate']] = [.10, .10, .015]
        values = dict(xyz=world@self.M[:3, :3].T+self.M[:3, 3],
                      f_dc=((a['rgb']-.5)/.28209479177387814)[:, None],
                      f_rest=np.zeros((len(world), self.b.static._features_rest.shape[1], 3)),
                      scaling=np.log(sigma*self.scale), rotation=q,
                      opacity=np.full((len(world), 1), -2.2))
        self.extra = nn.ParameterDict({k: nn.Parameter(torch.tensor(v, device='cuda', dtype=torch.float32)) for k, v in values.items()})
        self.extra_initial = self.extra['xyz'].detach().clone()
        self.extra_rotation = self.extra['rotation'].detach().clone()
        self.extra_normal = torch.tensor(normal, device='cuda', dtype=torch.float32)
        # Classify only measured, geometrically close ground. Tree trunks and
        # poles are never flattened merely because they project onto a road.
        points = self.b.static.get_xyz.detach().cpu().numpy()@inv[:3, :3].T+inv[:3, 3]
        road_world = world[a['road_candidate']]
        if len(road_world) < 8:
            raise ValueError('no reliable ground support')
        dist, nearest = cKDTree(road_world).query(points)
        ids = np.flatnonzero(dist < .3)
        self.road_ids = torch.tensor(ids, device='cuda', dtype=torch.long)
        self.road_target = torch.tensor(road_world[nearest[ids]]@self.M[:3, :3].T+self.M[:3, 3], device='cuda', dtype=torch.float32)
        self.road_normal = torch.tensor(normal[a['road_candidate']][nearest[ids]], device='cuda', dtype=torch.float32)
        self.initial_xyz = {name: m._xyz.detach().clone() for name, m in [('static', self.b.static), ('dynamic', self.b.dynamic)]}
        groups = []
        for name, model in [('static', self.b.static), ('dynamic', self.b.dynamic)]:
            for group in model.optimizer.param_groups:
                for param in group['params']:
                    param.requires_grad_(False)
            model.optimizer.state.clear()
            for key, attr in ATTRS.items():
                param = getattr(model, attr)
                if not isinstance(param, nn.Parameter):
                    raise TypeError(f'{name}.{attr} must be an original leaf Parameter')
                param.requires_grad_(True)
                groups.append(dict(params=[param], name=name+'.'+key, lr=self.rate(key, 0, name)))
        for key, param in self.extra.items():
            groups.append(dict(params=[param], name='extra.'+key, lr=self.rate(key, 0, 'extra')))
        for param in self.b.shadow.parameters():
            param.requires_grad_(False)
        self.b.bank.residual.requires_grad_(False)
        self.b.bank.optimizer.state.clear()
        self.b.env.optimizer.state.clear()
        for param in self.b.env.parameters():
            param.requires_grad_(True)
        groups.append(dict(params=list(self.b.env.parameters()), name='sky.environment', lr=config['learning_rates']['environment']))
        self.optimizer = torch.optim.Adam(groups, eps=1e-15)
        self.active_camera = None
        self.original_states = self.b.states
        self.bind()

    def rate(self, key, step, role):
        v = self.config['learning_rates'][key]
        if key == 'xyz':
            v *= self.scale * (self.config['learning_rates']['xyz_final_ratio']**(step/10000))
        if role == 'dynamic':
            v *= .5
        return v

    def bind(self):
        from gaussian_renderer import merge_kwargs
        from utils.sh_utils import eval_sh
        def factor(x, raw, delete=None):
            t = float(self.active_camera.timestamp) if self.active_camera is not None else -1.98+.02*raw
            p, q, available = self.b.bank.pose(max(-1.98, min(1.98, t)))
            return self.b.shadow.factor(x, p, q, self.b.bank.half_dims, available, delete)
        self.b._factor = factor
        def states(cam, delete=None, shadow_override=None, time_shift=None, training=False, env_rgb=None):
            self.active_camera = cam
            s, d = self.original_states(cam, delete, shadow_override, time_shift, training, env_rgb)
            v = self.extra
            direction = torch.nn.functional.normalize(v['xyz']-cam.camera_center, dim=-1)
            color = (eval_sh(self.b.static.active_sh_degree, torch.cat((v['f_dc'], v['f_rest']), 1).transpose(1, 2), direction)+.5).clamp_min(0)
            if self.b.shadow_enabled and shadow_override is not False and self.road_extra.any():
                rgb = color[self.road_extra]*factor(v['xyz'][self.road_extra], cam.raw, delete)[:, None]
                color = color.index_copy(0, self.road_extra.nonzero()[:, 0], rgb)
            z = torch.cat((v['xyz'], torch.ones_like(v['xyz'][:, :1])), 1)@cam.world_view_transform[:, 2:3]
            features = torch.zeros((len(z), s['features'].shape[1]), device=z.device)
            features[:, 0], features[:, 4] = 2, 1
            features[:, -2:] = torch.cat((z, torch.ones_like(z)), 1)
            extra = dict(means3D=v['xyz'], shs=None, colors_precomp=color, features=features,
                         opacities=v['opacity'].sigmoid(), scales=v['scaling'].exp(),
                         rotations=torch.nn.functional.normalize(v['rotation'], dim=-1), cov3D_precomp=None,
                         mask=torch.ones(len(z), device=z.device, dtype=torch.bool))
            return merge_kwargs(s, extra), d
        self.b.states = states

    def parameters(self):
        for group in self.optimizer.param_groups:
            yield from group['params']

    def regularizer(self, step):
        from components import rotation
        loss = self.extra['xyz'].sum()*0
        # Cyclic blocks cover every native row without hidden sampler state.
        if len(self.road_ids):
            sel = cyclic_indices(len(self.road_ids), 4096, step, 'cuda')
            ids = self.road_ids[sel]
            height = ((self.b.static._xyz[ids]-self.road_target[sel])*self.road_normal[sel]).sum(1)/self.scale
            thickness = normal_sigma(rotation(self.b.static.get_rotation[ids]), self.b.static.get_scaling[ids]/self.scale, self.road_normal[sel])
            loss = loss+.15*height.square().mean()+.1*(thickness-.03).clamp_min(0).square().mean()
        if self.road_extra.any():
            h = ((self.extra['xyz'][self.road_extra]-self.extra_initial[self.road_extra])*self.extra_normal[self.road_extra]).sum(1)/self.scale
            loss = loss+.15*h.square().mean()
        for name, model in [('static', self.b.static), ('dynamic', self.b.dynamic)]:
            ids = cyclic_indices(len(model._xyz), 8192, step, 'cuda')
            loss = loss+.001*((model._xyz[ids]-self.initial_xyz[name][ids])/self.scale).square().mean()
            loss = loss+.005*(model.get_scaling[ids].amax(1)/self.scale-.5).clamp_min(0).square().mean()
        body, size = self.b.dynamic.shape_regularizers()
        return loss+.01*body+.005*size

    @torch.no_grad()
    def step(self, step):
        for g in self.optimizer.param_groups:
            role, key = g['name'].split('.')
            g['lr'] = self.config['learning_rates']['environment'] if role == 'sky' else self.rate(key, step, role)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for model in (self.b.static, self.b.dynamic):
            model._opacity.clamp_(-18, 10)
            model._scaling.clamp_(math.log(.001*self.scale), math.log(3*self.scale))
            model._rotation.copy_(torch.nn.functional.normalize(model._rotation, dim=-1))
        self.b.dynamic.constrain()
        self.extra['opacity'].clamp_(-18, 10)
        self.extra['scaling'].clamp_(math.log(.001*self.scale), math.log(.5*self.scale))
        self.extra['rotation'].copy_(torch.nn.functional.normalize(self.extra['rotation'], dim=-1))
        # Ground has fixed local tangent orientation and fixed normal thickness;
        # its position, in-plane scale, opacity and appearance remain trainable.
        self.extra['rotation'][self.road_extra] = self.extra_rotation[self.road_extra]
        self.extra['scaling'][self.road_extra, 2] = math.log(.015*self.scale)
        self.b.env.base.clamp_(0, 1)

    def payload(self):
        return dict(native={n: {k: getattr(m, attr) for k, attr in ATTRS.items()} for n, m in [('static', self.b.static), ('dynamic', self.b.dynamic)]},
                    environment=self.b.env.state_dict(), extra=self.extra.state_dict(), optimizer=self.optimizer.state_dict(),
                    initial_xyz=self.initial_xyz, extra_initial=self.extra_initial,
                    road_ids=self.road_ids, road_target=self.road_target, road_normal=self.road_normal)

    @torch.no_grad()
    def restore(self, state):
        for n, model in [('static', self.b.static), ('dynamic', self.b.dynamic)]:
            for k, attr in ATTRS.items():
                param = getattr(model, attr)
                assert param.shape == state['native'][n][k].shape
                param.copy_(state['native'][n][k].to(param.device))
        self.b.env.load_state_dict(state['environment'], strict=True)
        self.extra.load_state_dict(state['extra'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        for n in self.initial_xyz:
            self.initial_xyz[n].copy_(state['initial_xyz'][n])
        self.extra_initial.copy_(state['extra_initial'])
        for n in ('road_ids', 'road_target', 'road_normal'):
            assert torch.equal(getattr(self, n).cpu(), state[n].cpu()), n
