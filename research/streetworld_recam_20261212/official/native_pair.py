"""A two-car intervention diagnostic in the upstream ScenarioEnv + Bullet.

This is a deliberately synthetic straight road, separate from Benchmark 0001.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from run_native import ScenarioEnv, StateAssembly, TrafficBackend, config_for
from streetworld.policy.env_input_policy import EnvInputPolicy


class StraightRoad(TrafficBackend):
    def load_metadata(self, scene_id):
        def path(x, z):
            out = {}
            for i in range(121):
                m = np.eye(4)
                m[:3, 3] = (x + 0.8*i, 0., z)
                out[i*100000] = m.tolist()
            return out
        others = dict(follower=dict(type='vehicle', size=[4.60, 1.85, 1.37], poses=path(0., 0.685)))
        return [0, 12000000], {}, path(30., 0.), others, None, None

    def load_model(self, scene_id):
        return None


def run(mode, brake):
    backend = StraightRoad()
    config = config_for(mode, 'straight', 40)
    config.merge_from(dict(actor_config=dict(policy=EnvInputPolicy,
        observer_config=dict(navigation=dict(navigating_type='expert_following')),
        controller_config=dict(enable_reverse=False, max_engine_force=800., max_brake_force=100.)),
        participant_config=dict(controller_config=dict(max_engine_force=750., max_brake_force=105.))))
    env = ScenarioEnv(backend, config)
    rows = []
    try:
        obs, info = env.reset(seed=0, scene_id='straight')
        npc = env.agent_managers['follower']
        if mode == 'trajectory':
            npc.policy.max_speed = 40.
        assert npc.state == 'alive' and not npc.is_static
        for i in range(41):
            assert info['relative_timestamp'] == i*100000
            assert npc.state == 'alive', (i, npc.state, info['reason'], rows[-1:])
            x = float(backend.current_poses['follower'][0])
            front_x = float(obs['states']['ego_pos'][0])
            rows.append(dict(t_s=i/10, x_ego=front_x, v_ego=float(obs['states']['ego_velo']),
                             x_npc=x, v_npc=float(npc.controller.speed),
                             npc_control=float(npc.controller.current_action[1]),
                             center_separation_m=front_x-x))
            if i == 40:
                break
            assert info['reason'] == 'alive'
            obs, reward, done, truncated, info = env.step((0., -1. if brake and i >= 15 else 0.))
        assert done and truncated and info['reason'] == 'out_of_step'
        assert env.step_manager.physical_step == 200 and backend.render_count == 0
        return dict(mode=mode, actual=type(npc.policy).__name__, brake=brake,
                    physics_steps=env.step_manager.physical_step, scene_updates=backend.update_count,
                    reason=info['reason'], poses_sha256=backend.pose_digest.hexdigest(), rows=rows)
    finally:
        env.close()


def delta(a,b,field):
    return [abs(row[field]-other[field]) for row,other in zip(a['rows'],b['rows'])]


def first(seq):
    return next((i/10 for i,val in enumerate(seq) if val > 1e-6), None)


def main():
    root = Path(__file__).resolve().parent
    results = {}
    for policy in ('replay','trajectory'):
        coast, brake = run(policy,False), run(policy,True)
        distance = delta(coast, brake, 'x_npc')
        ctrl = delta(coast, brake, 'npc_control')
        speed = delta(coast, brake, 'v_npc')
        front = delta(coast, brake, 'x_ego')
        report = dict(before_intervention_max_m=max(distance[:16]), max_delta_m=max(distance),
                      first_ego_movement_delta_s=first(front), first_npc_pos_delta_s=first(distance),
                      first_npc_control_delta_s=first(ctrl), first_npc_speed_delta_s=first(speed),
                      max_delta_m_s=max(speed), max_control_delta=max(ctrl),
                      min_center_separation_m=min(row['center_separation_m'] for r in (coast,brake) for row in r['rows']))
        assert report['before_intervention_max_m'] == 0. and max(front)>0.
        if policy == 'replay':
            assert max(distance) == 0. and max(ctrl) == 0.
        else:
            assert max(distance) > 0. and max(ctrl) > 0.
        print(policy, report, flush=True)
        results[policy] = dict(coast=coast, brake=brake, summary=report)
    repeat = run('trajectory',True)
    assert repeat == results['trajectory']['brake']
    payload = dict(kind='synthetic_two_car_straight_lane', intervention_s=1.5, initial_speed_m_s=8.,
                   target_kmh=40., physical_step_s=.02, control_step_s=.1, repeat_identical=True,
                   episodes=5, physics_steps=1000, decisions=200,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=results)
    with (root/'pair.json').open('x') as f:
        f.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
