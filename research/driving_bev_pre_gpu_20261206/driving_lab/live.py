"""GPU bridge to unchanged scene rendering, versioned control and real box capture."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from .common import STAGE, VENDOR, read, rigid, sha, write
from .controller import command
from .traffic import TrafficV2

ALIGN_REMOTE = Path('/root/autodl-tmp/_wsjob/hugsim_alignment_20261206')
OLD_REMOTE = Path('/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203')


def patch_episode_source(source, probe):
    renderer_needle="str(CODE/'renderer_worker.py')"
    assert source.count(renderer_needle)==1
    source=source.replace(renderer_needle,repr(str(STAGE/'renderer_bounded_worker.py')))
    needle = "if a.smoke and a.case=='pulse' and pulse_start<=step<pulse_start+3:accel=max(accel,1.)"
    assert source.count(needle) == 1
    extra = "\n            if DRIVING_PROBE in ['follow_cruise','follow_brake']:\n                accel=0.;steer=0.\n                if DRIVING_PROBE=='follow_brake' and elapsed>=1.5:accel=-3."
    return source.replace(needle, needle+extra)


def place_follower(traffic, world, t0):
    """Counterfactual placement of an existing renderable actor, without retraining."""
    mapping = read(ALIGN_REMOTE/'data/actor_mapping.json')['owner_to_track']
    tid = mapping['10']
    T = world.ego_pose(t0)
    obj = next(o for o in world.objects(t0) if o['track_id']==tid)
    pose = np.asarray(obj['pose']).copy()
    pose[:3, :3] = rigid(yaw=np.arctan2(T[1, 0], T[0, 0]))[:3, :3]
    pose[:2, 3] = T[:2, 3]-T[:2, 0]*25.
    world.pose_delta[tid] = pose[:3, 3]-np.asarray(obj['pose'])[:3, 3]
    lane = min(world.lanes, key=lambda l: l['line'].distance(Point(pose[:2, 3])))
    s = lane['line'].project(Point(pose[:2, 3]))
    p = np.array(lane['line'].interpolate(s).coords[0])
    yaw = np.arctan2(pose[1, 0], pose[0, 0])
    lateral = float((pose[:2, 3]-p) @ np.array([-np.sin(yaw), np.cos(yaw)]))
    past = world.ego_pose(t0-.1)
    v = max(0., float((T[:3, 3]-past[:3, 3]) @ T[:3, 0])/.1)
    traffic.agents[tid] = dict(obj=dict(obj, pose=pose, speed=v), lane=lane, s=s,
        speed=v, accel=0., z=pose[2, 3], lateral=abs(lateral), lateral_sign=np.sign(lateral))
    return dict(track_id=tid, pose_world=pose.tolist(), speed_mps=v, source='existing A9 asset moved behind ego',
                offset_m=25., world_delta=world.pose_delta[tid].tolist())


def run_episode(model, controller, traffic_version, case, output, duration=6., probe='none'):
    if not str(output).startswith('extension/driving_bev_pre_gpu_20261206/'):
        raise ValueError('GPU output must be inside this extension namespace')
    os.environ['ALIGN_ROOT'] = str(ALIGN_REMOTE)
    os.environ['DRIVING_RAW'] = str(ALIGN_REMOTE)
    sys.path.insert(0, str(VENDOR))
    import align_common
    align_common.ROOT = ALIGN_REMOTE
    align_common.CODE = VENDOR
    import gpu_adapter_smoke
    import physics as old_physics
    import traffic as old_traffic
    old_physics.ROOT = ALIGN_REMOTE
    from .common import load_module
    g = gpu_adapter_smoke
    original_client = g.Client
    pending_control = {}

    class CapturingClient(original_client):
        def __init__(self, kind, mode, out, reference=False):
            out.mkdir(parents=True, exist_ok=False)
            self.err = (out/'stderr.log').open('w')
            self.out, self.n = out, 0
            env = OLD_REMOTE/('ltf_env' if kind=='ltf' else 'mmlab_env')/'bin/python'
            environment = dict(os.environ)
            environment['PYTHONPATH'] = str(STAGE)+os.pathsep+environment.get('PYTHONPATH', '')
            self.p = subprocess.Popen([str(env), '-Bu', str(STAGE/'policy_capture_worker.py'), kind, mode],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1, env=environment)
            try:
                self.ready = self.read(600)
                self.ready['capture_worker_sha256'] = sha(STAGE/'policy_capture_worker.py')
                self.ready['perception_serializer_sha256'] = sha(STAGE/'driving_lab/perception.py')
                write(out/'ready.json', self.ready)
            except BaseException:
                self.close()
                raise

        def act(self, path):
            value = super().act(path)
            with np.load(path) as packet:
                info = json.loads(str(packet['info']))
            previous = (float(info['accelerate']), -float(info['ego_steer']))
            value['control_candidate'] = command(value['trajectory_flu_m'], float(info['physical']['velocity_body_mps'][0]), controller, previous)
            pending_control['value'] = value['control_candidate']
            write(self.out/f'{self.n:03}.json', value)
            return value

    adapter = types.ModuleType('trajectory_adapter')
    def track(points, interval, speed, **kwargs):
        assert interval == .5
        value = pending_control.get('value')
        if value is None:
            raise RuntimeError('controller called before the current policy/state packet')
        return dict(acceleration_mps2=value['accel'], front_wheel_angle_rad=value['steer'])
    adapter.trajectory_to_control = track
    sys.modules['trajectory_adapter'] = adapter
    source = (VENDOR/'run_episode.py').read_text(encoding='utf-8')
    namespace = dict(__name__='driving_live_episode', __file__=str(VENDOR/'run_episode.py'), DRIVING_PROBE=probe)
    exec(compile(patch_episode_source(source, probe), str(VENDOR/'run_episode.py')+'[driving-hooks]', 'exec'), namespace)
    namespace['Client'] = CapturingClient
    fixture = {}
    Traffic = TrafficV2 if traffic_version=='idm_v2' else old_traffic.Traffic
    class ScenarioTraffic(Traffic):
        def __init__(self, world, t0, mode):
            super().__init__(world, t0, mode)
            if probe in ['follow_cruise', 'follow_brake']:
                fixture.update(place_follower(self, world, t0))
    namespace['Traffic'] = ScenarioTraffic
    old_argv = sys.argv
    sys.argv = ['run_episode.py', '--backend', 'multiview', '--model', model,
                '--traffic', 'replay' if traffic_version=='replay' else 'reactive',
                '--case', case, '--output', output, '--start', '3.4', '--duration', str(duration)]
    try:
        namespace['main']()
    finally:
        sys.argv = old_argv
    p = ALIGN_REMOTE/output/'episode.json'
    e = read(p)
    e['driving_extension'] = dict(controller=controller, traffic_version=traffic_version,
        probe=probe, fixture=fixture, source_sha256={str(v.relative_to(STAGE)): sha(v) for v in (STAGE/'driving_lab').glob('*.py')},
        perception='actual neural box API through forward tap', reconstruction_changes=0,
        control_source='scripted_action_probe' if probe!='none' else 'model_plan_controller')
    write(p, e)
    import score as official_score
    physical = old_physics.PhysicalWorld()
    score = official_score.official(e['score_data'], physical.ground_xyz+physical.origin,
                                    physical.obstacles+physical.origin)
    write(p.parent/'official_score.json', score)
    return p, CapturingClient

