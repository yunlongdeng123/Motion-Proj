"""JSONL sensor bridge for trained native fields; source/map world and SI clock explicit."""
from pathlib import Path
import argparse
import contextlib
import gzip
import json
import re
import sys
import numpy as np

ROOT = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
sys.path.insert(0, str(ROOT/'ops'))
from fs_common import load, sha, PARENT_SHA, ATTRS


class Renderer:
    def __init__(self, checkpoint, output):
        import torch
        from native_runtime import Runtime, SOURCE
        from fs_data import Data
        from fs_model import FullScene
        from fs_checkpoint import restore, sources
        self.torch = torch; self.output = Path(output); self.output.mkdir(parents=True, exist_ok=False)
        self.checkpoint = Path(checkpoint); receipt = load(str(checkpoint)+'.json')
        self.digest = sha(checkpoint); assert self.digest == receipt['sha256']
        self.config = load(ROOT/'plan.json'); self.data = Data(ROOT/'prepared')
        self.r = Runtime(self.output/'runtime'); self.m = FullScene(self.r, ROOT/'prepared', self.config); self.b = self.r.bundle
        with self.checkpoint.open('rb') as f:
            compressed = f.read(2) == b'\x1f\x8b'
        handle = gzip.open(self.checkpoint, 'rb') if compressed else self.checkpoint.open('rb')
        with handle:
            state = torch.load(handle, map_location='cpu', weights_only=False)
        assert state['parent_sha256'] == PARENT_SHA and state['config'] == self.config
        assert state['code_sha256'] == sources() and state['inputs_ready_sha256'] == sha(ROOT/'prepared/ready.json')
        if state['schema'] == 'S1.full_scene.complete.v1':
            assert state['phase'] == 'formal'
            assert not compressed, 'unpack a full recovery archive before loading; compact inference bundles may remain gzip-compressed'
            del state
            state, checks = restore(checkpoint, self.m, self.data, self.config)
        else:
            assert state['schema'] == 'S1.full_scene.inference.v1'; checks = 0
            with torch.no_grad():
                for role, field in [('static', self.b.static), ('dynamic', self.b.dynamic)]:
                    for name, attr in ATTRS.items():
                        param = getattr(field, attr); value = state['model']['native'][role][name]
                        assert param.shape == value.shape; param.copy_(value.to(param.device)); checks += 1
                self.b.env.load_state_dict(state['model']['environment'], strict=True)
                self.m.extra.load_state_dict(state['model']['extra'], strict=True)
            self.b.step = 10000+state['added_step']
        self.added_step = state['added_step']; del state
        for param in self.m.parameters():
            param.requires_grad_(False)
        self.m.optimizer.state.clear()
        self.world = np.loadtxt(SOURCE/'inputs/transform_matrix.txt'); self.basis = self.world[:3, :3]/self.r.scale
        self.original_pose = self.b.bank.pose
        align = Path(self.config['remote_sources']['alignment_root'])
        self.mapping = load(align/'data/actor_mapping.json')['owner_to_track']
        with gzip.open(align/'data/physics/map_tracks.json.gz', 'rt') as f:
            frames = json.load(f)['frames']
        self.clock = (np.array([f['timestamp_us'] for f in frames])-frames[0]['timestamp_us'])*1e-6
        self.offsets = np.array([f['map_offset'] for f in frames])
        torch.cuda.empty_cache()
        self.ready = dict(ready=True, backend='S1_full_scene', checkpoint_sha256=self.digest, parent_sha256=PARENT_SHA,
                          added_step=self.added_step, state_checks=checks, clock='physical seconds since first Waymo frame',
                          camera='OpenCV camera-to-world, rectified K in pixels', supported_world_frames=['source', 'map'],
                          depth='expected optical-z meters; first-surface depth not claimed', optimizer_updates=0)

    def offset(self, t):
        return np.array([np.interp(t, self.clock, self.offsets[:, j]) for j in range(3)])

    def render(self, request):
        torch = self.torch
        ident = str(request['id']); assert re.fullmatch(r'[A-Za-z0-9_.+\-]+', ident)
        time_s = float(request['time_s']); assert 0 <= time_s <= self.clock[-1]
        frame = request.get('world_frame', 'source'); assert frame in ['source', 'map']
        current = request.get('actor_poses')
        if current is not None:
            from scipy.spatial.transform import Rotation
            def pose(t):
                p, q, available = self.original_pose(t); p, q, available = p.clone(), q.clone(), available.clone()
                physical = (float(t)+1.98)/.2
                for aid, index in self.b.bank.index.items():
                    track = self.mapping[str(aid)]
                    if track not in current:
                        available[index] = False; continue
                    T = np.array(current[track], dtype=float)
                    if frame == 'map': T[:3, 3] -= self.offset(physical)
                    p[index] = torch.tensor(self.world[:3, :3]@T[:3, 3]+self.world[:3, 3], device='cuda', dtype=p.dtype)
                    q[index] = torch.tensor(Rotation.from_matrix(self.basis@T[:3, :3]).as_quat()[[3, 0, 1, 2]], device='cuda', dtype=q.dtype)
                    available[index] = True
                return p, q, available
            self.b.bank.pose = pose
        arrays = {}; cameras = []
        try:
            with torch.no_grad(), contextlib.ExitStack() as stack:
                move = request.get('translation')
                if move is not None:
                    delta_model_m = self.basis@np.array(move['delta_source_m'])
                    stack.enter_context(self.b.translated_actor(int(move['actor_id']), delta_model_m.tolist()))
                for name, spec in request['cameras'].items():
                    assert re.fullmatch(r'[A-Za-z0-9_]+', name)
                    camera_time = float(spec.get('time_s', time_s)); model_time = float(spec.get('model_timestamp', -1.98+camera_time*.2))
                    assert abs(model_time-(-1.98+camera_time*.2)) < 1e-8 and 0 <= camera_time <= self.clock[-1]
                    K = np.array(spec['K'], dtype=float); T = np.array(spec['T_world_camera'], dtype=float)
                    assert K.shape == (3, 3) and T.shape == (4, 4) and np.isfinite(K).all() and np.isfinite(T).all()
                    assert np.max(abs(T[:3, :3].T@T[:3, :3]-np.eye(3))) < 1e-5
                    if frame == 'map': T[:3, 3] -= self.offset(camera_time)
                    raw = int(spec.get('raw', np.clip(round(camera_time*10), 0, 198)))
                    assert 0 <= raw <= 198
                    cam = self.r.camera(raw, K, T, int(spec['width']), int(spec['height']), model_time)
                    package = self.b.render(cam, delete=request.get('delete_actor_id'), aux=False)
                    alpha = package['alpha']; depth = package['depth']/alpha.clamp_min(1e-6)/self.r.scale
                    arrays[name] = np.rint(package['render'].permute(1, 2, 0).cpu().numpy().clip(0, 1)*255).astype('uint8')
                    arrays[name+'_alpha'] = alpha.cpu().numpy()
                    arrays[name+'_expected_depth_m'] = depth.cpu().numpy()
                    arrays[name+'_depth_variance_m2'] = (package['depth_variance']/self.r.scale**2).cpu().numpy()
                    arrays[name+'_owner_alphaT'] = package['feature'][4:].cpu().numpy()
                    arrays[name+'_depth_reliable_alpha_mask'] = (alpha >= .95).cpu().numpy()
                    cameras.append(dict(name=name, time_s=camera_time, model_timestamp=model_time, T_source_world_camera=T.tolist(), K=K.tolist()))
        finally:
            self.b.bank.pose = self.original_pose
        target = self.output/(ident+'.npz'); assert not target.exists()
        np.savez_compressed(target, **arrays)
        return dict(id=ident, output=str(target), cameras=cameras, checkpoint_sha256=self.digest,
                    owner_order=[0]+[int(x) for x in self.b.bank.actor_ids], optimizer_updates=0)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--output', required=True)
    a = p.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        renderer = Renderer(a.checkpoint, a.output)
    print(json.dumps(renderer.ready), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get('op') == 'close':
            break
        with contextlib.redirect_stdout(sys.stderr):
            result = renderer.render(request)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
