"""Headless physics reproduction. Executes the original StreetWorld ScenarioEnv.

No RGB is requested. The backend uses st-renderer's official scene metadata
reader, the upstream trajdata map and the SimulatorInterface pose conventions.
The environment, traffic, collision, rewards, expert and metrics stay upstream.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import streetworld
from streetworld.config import Config
from streetworld.configs.idm_config import IDM_CONFIG
from streetworld.envs.scenario_env import ScenarioEnv
from streetworld.obs.assembly_obs import AssemblyObservation
from streetworld.policy.expert_ilqr_policy import ExpertILQRPolicy
from streetworld.policy.trajectory_idm_policy import TrajectoryIDMPolicy
from streetworld.policy.idm_policy import IDMPolicy
from streetworld.policy.replay_policy import ReplayPolicy
from st_renderer.metadata import load_scene_metadata, validate_archive_version, load_json_member
from trajdata.maps.vec_map import VectorMap
from trajdata.proto.vectorized_map_pb2 import VectorizedMap

ROOT = Path(__file__).resolve().parent
POLICIES = {'replay': ReplayPolicy, 'trajectory': TrajectoryIDMPolicy, 'idm': IDMPolicy}


class TrafficBackend:
    def __init__(self):
        self.update_count = self.render_count = 0
        self.max_active = 0
        self.pose_digest = sha256()

    def load_metadata(self, scene_id):
        d = self.meta = load_scene_metadata(ROOT/'data'/(scene_id+'.npz'))
        assert d.scene_name == scene_id and d.dataset == 'nuscenes'
        ego = {t:d.ego_poses.get_transform(t).tolist() for t in d.ego_poses._sorted_ts}
        participants = {}
        for name, b in (d.bounding_boxes | d.static_bounding_boxes).items():
            kind = {'rigid':'vehicle', 'nonrigid':'pedestrian'}.get(b.detail_type, b.detail_type)
            poses = {t:b.get_transform(t).tolist() for t in b.get_sorted_ts()}
            participants[name] = dict(type=kind, size=b.size.tolist(), poses=poses)
        return list(d.timestamp_range), d.cameras, ego, participants, None, None

    def load_model(self, scene_id):
        with np.load(ROOT/'data'/'map_cache.npz', allow_pickle=False) as archive:
            validate_archive_version(archive)
            map_key = load_json_member(archive, 'manifest')[self.meta.map_id]
            proto = VectorizedMap()
            proto.ParseFromString(archive[map_key].tobytes())
        vm = VectorMap.from_proto(proto, incl_road_lanes=True, incl_road_areas=True, incl_roads=True,
                                  incl_ped_crosswalks=True, incl_ped_walkways=True)
        vm.compute_search_indices()
        return vm

    def update_scene(self, timestamp, object_poses):
        self.update_count += 1
        self.max_active = max(self.max_active, len(object_poses))
        self.current_poses = {}
        self.pose_digest.update(str(int(timestamp)).encode())
        for k, pose in sorted(object_poses.items()):
            mat = pose.numpy()
            assert mat.shape == (4, 4) and np.isfinite(mat).all()
            self.pose_digest.update(k.encode())
            self.pose_digest.update(mat.tobytes())
            self.current_poses[k] = mat[:3, 3].tolist()

    def render(self, *args, **kwargs):
        self.render_count += 1
        raise RuntimeError('Headless diagnostic does not permit RGB requests')


class StateAssembly(AssemblyObservation):
    def __init__(self, config):
        super().__init__({k: v for k,v in config.items() if k != 'gaussian'})


def config_for(policy, scene, limit):
    cfg = Config(dict(scene_ids=[scene], random_scenario=False, max_step=limit,
        actor_config=dict(observer=StateAssembly, policy=ExpertILQRPolicy,
            policy_config=dict(trajectory_dt=0.1,control_dt=0.1,trajectory_steps=30))))
    if policy != 'replay':
        cfg.merge_from(dict(participant_config=IDM_CONFIG['participant_config']))
        cfg['participant_config']['policy'] = POLICIES[policy]
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', choices=POLICIES, default='replay')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--scene', default='0001')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not torch.cuda.is_available()
    args.output.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    backend = TrafficBackend()
    env = ScenarioEnv(backend, config_for(args.policy, args.scene, args.steps))
    frames, stepped, manager_calls = [], Counter(), Counter()
    try:
        obs, info = env.reset(seed=0, scene_id=args.scene)
        elapsed_reset = time.monotonic()-t0
        # Terminal managers detach controllers and clear their config.
        max_kmh = np.asarray(env.actor_controller.max_speed_km_h).item()
        participants = {k:m for k,m in env.agent_managers.items() if k != 'actor'}
        actual_policies = {k:type(m.policy).__name__ for k,m in participants.items()}
        print(dict(ready=len(participants), actual=Counter(actual_policies.values()), reset_seconds=elapsed_reset), flush=True)
        def sample():
            state=obs['states']
            assert 'gaussian' not in obs
            assert int(info['relative_timestamp']) == len(frames)*100000
            row = dict(t_us=int(info['relative_timestamp']), pos=state['ego_pos'].tolist(),
                       yaw=float(state['ego_rot'][2]), speed=float(state['ego_velo']),
                       on_lane=state['current_lane'] is not None, reason=info['reason'],
                       action=[float(v) for v in env.actor_controller.current_action],
                       surrounding=len(obs['surrounding']), objects=backend.current_poses)
            assert np.isfinite([*row['pos'], row['yaw'], row['speed'], *row['action']]).all()
            frames.append(row)
        sample()
        for i in range(args.steps):
            for key,m in participants.items():
                if m.state == 'alive' and not m.is_static:
                    stepped[actual_policies[key]] += 1
                    manager_calls[key] += 1
            obs, reward, terminal, truncated, info = env.step(None)
            assert np.isfinite(reward)
            sample()
            if terminal or truncated:
                break
        assert terminal or truncated
        metrics = {k:np.asarray(v).item() for k,v in env.metric_calculator.completed_scene_metrics[-1].items()}
        assert len(metrics) == 6 and np.isfinite(list(metrics.values())).all()
        assert env.step_manager.physical_step == env.metric_calculator.eval_steps*5 == (len(frames)-1)*5
        assert backend.update_count == len(frames) and backend.render_count == 0
        result = dict(scene=args.scene, dataset='nuScenes', map_id=backend.meta.map_id, seed=0,
            engine=type(env.physics_world.dynamic_world).__name__, env=type(env).__name__,
            actor=type(env.actor_manager.policy).__name__, requested=args.policy,
            configured_participants=len(participants), initial_policies=Counter(actual_policies.values()),
            active_nonstatic_agent_decisions=stepped, distinct_nonstatic_used=Counter(actual_policies[k] for k in manager_calls),
            final_participant_states=Counter(m.state for m in participants.values()),
            decisions=len(frames)-1, physics_steps=env.step_manager.physical_step, step_us=int(env.step_manager.step_size),
            decision_repeat=env.step_manager.physical_repeat, scene_updates=backend.update_count,
            max_active=backend.max_active, rgb_requests=backend.render_count, camera_calibrations=len(backend.meta.cameras),
            pose_sha256=backend.pose_digest.hexdigest(), elapsed_sim_s=frames[-1]['t_us']*1e-6,
            reason=info['reason'], terminal=bool(terminal), truncated=bool(truncated), metrics=metrics,
            route_length_m=float(env.metric_calculator.route_length),
            displacement_m=float(np.linalg.norm(np.subtract(frames[-1]['pos'], frames[0]['pos'])[:2])),
            actor_max_kmh=max_kmh,
            reset_seconds=elapsed_reset, wall_s=time.monotonic()-t0)
    finally:
        env.close()
    raw = json.dumps(frames, separators=(',',':'), allow_nan=False).encode()
    (args.output/'frames.json').write_bytes(raw)
    result['frames_sha256'] = sha256(raw).hexdigest()
    result['runner_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    result['trace'] = [{k:v for k,v in f.items() if k!='objects'} for f in frames]
    (args.output/'receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    del result['trace']
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
