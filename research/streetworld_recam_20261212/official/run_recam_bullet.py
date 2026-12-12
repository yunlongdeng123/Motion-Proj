"""Scene-065 headless StreetWorld + Bullet and three-camera ReCam RGB-D sensor.

The renderer reads the physics state and has no write interface to Bullet.
The 'blind' branch only masks observations sent to the actor's controller.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

import cv2
import numpy as np
import torch
from shapely import STRtree
from shapely.geometry import Point

from streetworld.config import Config
from streetworld.configs.idm_config import IDM_CONFIG
from streetworld.envs.scenario_env import ScenarioEnv
from streetworld.obs.observation_base import BaseObservation
from streetworld.objects.vehicle.vehicle_type import DefaultVehicle
from streetworld.policy.base_policy import BasePolicy
from streetworld.policy.replay_policy import ReplayPolicy
from streetworld.policy.trajectory_idm_policy import TrajectoryIDMPolicy

from bridge import TrajectoryFollower
ROOT = Path(__file__).resolve().parent
LOOP = ROOT.parent / 'loop'
sys.path.insert(0, str(LOOP))
from world import World
from sensors import pose, Sensors, rgbsha


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class SceneEgo(DefaultVehicle):
    DEFAULT_LENGTH, DEFAULT_WIDTH, DEFAULT_HEIGHT = 5.224, 2.05, 1.8
    FRONT_WHEELBASE, REAR_WHEELBASE = 2.8-1.458, 1.458


class MixedTraffic(BasePolicy):
    """Route three vehicle IDs to the upstream reactive policy. Replay the rest."""
    def reset(self, controller, seed, state, init_state, **kwargs):
        super().reset(controller,seed,state,init_state,**kwargs)
        xy = np.array(init_state['spawn_position'])[:2]
        role = next((key for key,p in self.config['spawn_xy'].items() if np.linalg.norm(xy-p)<.001),None)
        self.role = role
        cls = TrajectoryIDMPolicy if role else ReplayPolicy
        self.impl = cls(self.step_manager, self.config.to_dict())
        if role:
            self.impl.max_speed = 52. if role == 'rear' else 28.
        self.impl.reset(controller,seed,state,init_state,**kwargs)

    def act(self,*args,**kwargs):
        return self.impl.act(*args,**kwargs)

    @property
    def is_arrive(self):
        return self.impl.is_arrive


class Centerlines:
    """Waymo 2D lane-center queries. These are not the released nuScenes HD maps."""
    location = 'scene-065'

    def __init__(self, world, origin):
        self.origin = origin[:2]
        self.lines = [lane['line'] for lane in world.P.lanes]
        self.lanes = [SimpleNamespace(id=lane['id']) for lane in world.P.lanes]
        self.tree = STRtree(self.lines)
    def get_lanes_within(self, xyz, dist):
        pt = Point(np.array(xyz[:2])+self.origin)
        js = self.tree.query(pt,predicate='dwithin',distance=dist)
        return [self.lanes[j] for j in sorted(js,key=lambda j:self.lines[j].distance(pt))]
    def get_current_lane(self, xyzh, max_heading_error, max_dist):
        assert np.isinf(max_heading_error)
        return self.get_lanes_within(xyzh,max_dist)


class ReCamObservation(BaseObservation):
    def reset(self, controller, render_fn, collector, **kw):
        self.render_fn, self.collect = render_fn, collector
    def observe(self):
        return self.render_fn(self.collect())


class SceneBackend:
    def __init__(self, world, sensors, output):
        self.world = world
        self.sensors = sensors
        self.output = output
        ego = world.refs[70]
        self.origin = np.array([ego['x'],ego['y'],ego['z']-.5*ego['height']])
        self.updates, self.renders = 0,0
        self.latest = None
        self.track_reference = {}
        self.roles = world.roles
        self.spawn_xy = {name:(np.array([world.log[70][name]['x'],world.log[70][name]['y']])-self.origin[:2]).tolist()
                         for name in self.roles}

    def local_pose(self,v):
        m = pose(v)
        m[:3,3] -= self.origin
        # Only the four wheel-driven cars start on a common Bullet ground.
        # Keep recorded elevations for the kinematic actors.
        if v['id'] in (*self.roles,'ego'):
            m[2,3] = .5*v['height']
        return m

    def route(self,v):
        # Supply a forward route and its initial speed. These are references
        # for control only. Only Bullet advances the four controlled bodies.
        base = self.local_pose(v)
        route = {}
        for i in range(83):
            d = min(i,1)*.1*v['v']+max(i-1,0)*1.5
            m = base.copy()
            m[:2,3] += d*np.array([1.,.004])
            route[i*100000] = m.tolist()
        return route

    def load_metadata(self, scene_id):
        tracks = {}
        all_names = sorted(set().union(*(self.world.log[i] for i in range(70,151))))
        for name in all_names:
            keys = [i for i in range(70,151) if name in self.world.log[i]]
            assert keys == list(range(keys[0],keys[-1]+1))
            v = self.world.log[keys[0]][name]
            self.track_reference[name] = v
            if name in self.roles:
                path = self.route(v)
            else:
                path = {(i-70)*100000:self.local_pose(self.world.log[i][name]).tolist() for i in keys}
                path[(keys[-1]-69)*100000]=path[(keys[-1]-70)*100000]
            tracks[name]=dict(poses=path,size=[v['length'],v['width'],v['height']],
                              type={1:'vehicle',2:'pedestrian',4:'cyclist'}[v['type']])
        self.track_reference['actor'] = self.world.refs[70]
        return [0,8200000],{},self.route(self.world.refs[70]),tracks,None,None

    def load_model(self,scene_id):
        return Centerlines(self.world,self.origin)

    def update_scene(self,timestamp,object_poses):
        self.raw = 70 + int(timestamp//100000)
        assert timestamp == 100000*self.updates
        self.updates += 1
        self.poses = {k:v.numpy().copy() for k,v in object_poses.items()}

    def convert(self,name,record):
        v=self.track_reference[name].copy()
        xyz = record['transform'][:3,3]+self.origin
        v.update(x=xyz[0],y=xyz[1],z=xyz[2],yaw=float(record['heading_theta']),
                 v=float(np.linalg.norm(record['velocity'][:2])))
        return v

    def render(self, collection):
        assert set(collection)-{'actor'} == set(self.poses)
        assert all(np.array_equal(collection[k]['transform'],v) for k,v in self.poses.items())
        current = {k:self.convert(k,s) for k,s in collection.items()}
        self.latest = current
        ctrl = {k:current[k] for k in self.roles if k in current}
        img,percept = self.sensors.observe(self.raw,current['actor'],self.world.refs[self.raw],
                                          ctrl,self.world.log[self.raw],'rgb')
        self.renders += 1
        if self.raw in (70,80,90,100,110,120,130,140,150):
            assert cv2.imwrite(str(self.output/f'raw{self.raw}.jpg'),img)
        return dict(vision=percept,rgb_sha=rgbsha(img),raw=self.raw)


def run(args):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
    destination = args.output.resolve()
    destination.mkdir(parents=True,exist_ok=False)
    t0=time.monotonic()
    cwd=Path.cwd()
    try:
        os.chdir(LOOP)
        world=World()
        sensors=Sensors()
    finally:
        os.chdir(cwd)
    backend=SceneBackend(world,sensors,destination)
    config=Config(dict(scene_ids=['065'],random_scenario=False,max_step=args.steps,ego_z_height=.9,
        actor_config=dict(controller=SceneEgo,
            controller_config=dict(enable_reverse=False,max_engine_force=800.,max_brake_force=100.),
            observer_config=dict(gaussian=dict(observer_class=ReCamObservation),
                                 navigation=dict(navigating_type='expert_following'))),
        participant_config=IDM_CONFIG['participant_config']))
    config.merge_from(dict(participant_config=dict(policy=MixedTraffic,
        policy_config=dict(spawn_xy=backend.spawn_xy,front_distance=2.4,react_time=1.25,
                           out_of_road_threshold=100.),
        controller_config=dict(enable_reverse=False,max_engine_force=750.,max_brake_force=105.))))
    env=ScenarioEnv(backend,config)
    rows=[]
    try:
        obs,info=env.reset(seed=0)
        assigned={k:m.policy.role for k,m in env.agent_managers.items() if isinstance(m.policy,MixedTraffic) and m.policy.role}
        assert assigned == {k:k for k in world.roles},assigned
        assert all(not env.agent_managers[k].is_static for k in world.roles)
        # The native static shortcut also skips retirement. Keep the original
        # ReplayPolicy active for stationary tracks with a finite lifetime.
        replay_lifetimes=[]
        for key, manager in env.agent_managers.items():
            impl=getattr(manager.policy,'impl',manager.policy)
            if manager.is_static and isinstance(impl,ReplayPolicy) and impl.terminate_timestamp <= 8000000:
                manager.is_static=False
                replay_lifetimes.append(key)
        actor_policy=TrajectoryFollower(world.ego_route,world.refs[70],28.,front_distance=2.4,react_time=1.25)
        last=0.
        for i in range(args.steps):
            visual=obs['gaussian']
            assert visual['raw']==70+i and info['reason']=='alive'
            assert set(obs['surrounding'])==set(backend.poses)
            expected=sorted(world.log[70+i])
            roster=sorted(backend.poses)
            assert expected==roster, (i,sorted(set(expected)^set(roster)))
            bodies=set(env.physics_world.dynamic_world.getRigidBodies())
            attached={env.agent_managers[k].controller.body for k in [*roster,'actor']}
            assert len(attached)==len(roster)+1 and attached.issubset(bodies)
            assert len(bodies)==len(roster)+2 and env.ground.body in bodies
            current=backend.latest
            car=current['actor']
            detections=visual['vision']['matches']
            # Matched vehicle geometry comes from the world prior. Images select
            # observed actors and adjust range. They never change the roster.
            inputs=[]
            if args.branch!='blind':
                for name,(_,ratio,_) in detections.items():
                    v=current[name]
                    factor=.3*(ratio-1.)
                    inputs.append(dict(v,x=v['x']+(v['x']-car['x'])*factor,
                                         y=v['y']+(v['y']-car['y'])*factor))
            steer,throttle=actor_policy.act(car,inputs)
            last=float(np.clip(steer*actor_policy.steer_limit,last-.045,last+.045))
            action=(last/actor_policy.steer_limit,float(throttle))
            if args.branch=='brake' and 15<=i<30:
                action=(action[0],-1.)
            row=dict(raw=70+i,t_s=i/10.,roster=roster,expected_count=len(expected),bullet_bodies=len(bodies),
                     roster_difference=sorted(set(roster)^set(expected)),
                     ego=[car[k] for k in ('x','y','z','yaw','v')],
                     controlled={n:[current[n][k] for k in ('x','y','z','yaw','v')] for n in world.roles if n in current},
                     rgb_sha=visual['rgb_sha'], views=visual['vision']['views'], detections=sorted(detections),
                     supplied=[v['id'] for v in inputs],action=action)
            obs, reward, terminal,truncated,info=env.step(action)
            row['next_event']=info['reason']
            assert np.isfinite(reward) and env.step_manager.physical_step==(i+1)*5
            rows.append(row)
            if i%10==0:
                print(i,row['ego'],row['detections'],row['supplied'],row['action'],row['roster_difference'],flush=True)
            if terminal or truncated:
                break
        assert terminal or truncated
        metrics={k:np.asarray(v).item() for k,v in env.metric_calculator.completed_scene_metrics[-1].items()}
        report=dict(branch=args.branch,scene='065',env=type(env).__name__,engine=type(env.physics_world.dynamic_world).__name__,
                    actor=type(env.actor_manager.policy).__name__,control_policy=type(actor_policy.policy).__name__,
                    seed=0,decisions=len(rows),physics_steps=env.step_manager.physical_step,dt_s=.1,substep_s=.02,
                    actual_policies={k:type(getattr(m.policy,'impl',m.policy)).__name__ for k,m in env.agent_managers.items()},
                    finite_static_replay_lifetimes=replay_lifetimes,
                    end_states={k:m.state for k,m in env.agent_managers.items()},
                    model_sha256=sensors.model_hash,cache_sha256=sha(LOOP/'cache/index.json'),reason=info['reason'],
                    sensor_calls=backend.renders,camera_images=backend.renders*3,scene_updates=backend.updates,
                    camera_condition='three front ReCam images via RGB-D warp, SSDlite and privileged box association',
                    terrain='single plane, Waymo XY lane centerline queries, no static occupancy mesh',
                    reference='local straight lookahead for control only, not the logged route',
                    actor_max_kmh=80.,metrics_control_route=metrics,elapsed_s=time.monotonic()-t0,
                    source_hashes={p.name:sha(p) for p in [Path(__file__),ROOT/'bridge.py',LOOP/'world.py',
                        LOOP/'sensors.py',LOOP/'prepare.py',LOOP/'project.cpp',LOOP/'project.so']},trace=rows)
        (destination/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print({k:v for k,v in report.items() if k not in ('trace','source_hashes')},flush=True)
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--branch',choices=['recam','blind','brake'],required=True)
    p.add_argument('--steps',type=int,default=80)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
