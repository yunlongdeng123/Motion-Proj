import copy
import sys
import unittest
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from driving_lab.common import RAW, OUT, legacy, read, rigid
from driving_lab.controller import command
from driving_lab.dynamics import advance, box, control_rollout
from driving_lab.live import patch_episode_source
from driving_lab.perception import capture_result, install_capture
from driving_lab.replay import View
from driving_lab.scenarios import ScenarioWorld, mechanism_suite, scripted_ego
from driving_lab.traffic import TrafficV2


class CoreTests(unittest.TestCase):
    def test_constant_speed_and_braking_distance(self):
        T, v = np.eye(4), 8.
        for _ in range(10):
            T, v = advance(T, v, -4., 0.)
        self.assertAlmostEqual(T[0, 3], 3.5, places=12)
        self.assertAlmostEqual(v, 6., places=12)
        for _ in range(100):
            T, v = advance(T, v, -4., 0.)
        self.assertAlmostEqual(T[0, 3], 8., places=11)
        self.assertEqual(v, 0.)

    def test_yaw_direction_and_metric_roundtrip(self):
        T, _ = advance(np.eye(4), 8., 0., .1, .5)
        self.assertGreater(T[1, 3], 0.)
        view = View(rigid(2400, 1300, yaw=1.3))
        p = np.array([[2410, 1302], [2370, 1350]])
        back = np.array(view.xy(p)) @ view.R.T+view.origin[:2]
        self.assertLess(np.max(abs(p-back)), 1e-6)

    def test_three_dimensional_separation_and_thin_sweep(self):
        physics, _ = legacy()
        a = dict(pose=rigid(), dimensions=[4., 2., 1.])
        self.assertFalse(physics.obb_overlap(a, dict(a, pose=rigid(z=2.))))
        self.assertTrue(physics.obb_overlap(a, dict(a, pose=rigid(x=3.9, yaw=.2))))
        # Dynamic motion across an entire body between endpoints must be sampled.
        world = object.__new__(physics.PhysicalWorld)
        world.origin = np.zeros(3)
        world.obstacles = np.empty((0, 3))
        from scipy.spatial import cKDTree
        world.obstacle_tree = cKDTree(world.obstacles)
        world.tree, world.xyz = world.obstacle_tree, world.obstacles
        fixed = dict(pose=rigid(), dimensions=[.1, .1, 1.])
        def moving(t):
            return [dict(track_id='thin', type=1, dimensions=[.01, .1, 1.], pose=rigid(-2+40*t))]
        hit = world.swept_collision(fixed, fixed, 0., .1, moving)
        self.assertTrue(hit['collision'])
        self.assertLess(hit['time_s'], .06)

    def test_boundary_uses_footprint(self):
        physics, _ = legacy()
        corridor = Polygon([[-100, -1.8], [100, -1.8], [100, 1.8], [-100, 1.8]])
        footprint = physics.footprint(box(rigid(y=1.6)))
        ratio = footprint.intersection(corridor).area/footprint.area
        self.assertAlmostEqual(ratio, (1.8-(1.6-1.025))/2.05, places=12)
        self.assertLess(ratio, 1.)

    def test_first_point_is_future_not_zero_time(self):
        value = command([[4., 0], [8., 0], [12., 0]], 8., 'v1')
        self.assertAlmostEqual(value['accel'], 0., places=12)
        self.assertAlmostEqual(value['predicted_execution_flu_m'][0][0], 4., places=12)

    def test_controller_first_execution_guard(self):
        rng = np.random.default_rng(381)
        for _ in range(12):
            speed = float(rng.uniform(2, 11))
            x = np.cumsum(rng.uniform(.1, 4, size=6))
            p = np.column_stack((x, np.linspace(0, rng.uniform(-.5, .5), 6)))
            before, after = command(p, speed, 'v1'), command(p, speed, 'v2')
            a, b = [np.asarray(v['predicted_execution_flu_m'])[0] for v in [before, after]]
            self.assertLessEqual(np.linalg.norm(b-p[0]), np.linalg.norm(a-p[0])+1.1e-6)
            self.assertTrue(-5.-1e-8 <= after['accel'] <= 2.+1e-8)
            self.assertLessEqual(abs(after['steer']), .5+1e-8)

    def test_stopped_plan_and_invalid_inputs(self):
        value = command(np.zeros((6, 2)), 8., 'v2')
        self.assertLess(value['accel'], -4.99)
        for p in [[], [[float('nan'), 0]], [[1, 2, 3]]]:
            with self.assertRaises(ValueError):
                command(p, 8., 'v2')

    def test_real_fixed_v1_reproduced_archived_state(self):
        cpu = read(OUT/'cpu_readiness.json')
        self.assertEqual(cpu['recorded_episodes'], 72)
        self.assertLess(max(v['max_ego_pose_error'] for v in cpu['replay_checks']), 2e-6)
        self.assertLess(max(v['max_actor_pose_error'] for v in cpu['replay_checks']), 2e-6)
        for pair in cpu['controller_comparisons']:
            self.assertLess(pair['members'][0]['v1_recorded_pose_replay_max_error'], 1e-5)

    def test_paired_mechanisms_have_npc_response_without_contact(self):
        _, checks = mechanism_suite()
        for result in checks[:3]:
            self.assertGreater(result['max_npc_response_m'], .1)
            self.assertGreaterEqual(result['first_response_time_s'], result['intervention_time_s'])
            self.assertEqual(result['treated_contact_samples'], 0)

    def test_current_replay_leader_velocity(self):
        traffic = TrafficV2(ScenarioWorld('leader_velocity'), 1., 'reactive')
        traffic.agents = {k: v for k, v in traffic.agents.items() if k=='follower'}
        leader = next(v for v in traffic.objects() if v['track_id']=='measured_leader')
        self.assertAlmostEqual(leader['speed'], 8., places=10)
        self.assertEqual(leader['speed_source'], 'past_and_current_replay_poses')

    def test_real_scene_following_response_receipt(self):
        result = read(OUT/'scene_probe_acceptance.json')
        self.assertGreater(result['ego_as_leader_events'], 0)
        self.assertGreaterEqual(result['first_response_time_s'], 1.5)
        self.assertLessEqual(result['first_response_time_s'], 1.6)
        self.assertGreater(result['max_npc_response_m'], 1.)
        self.assertEqual(result['baseline_contacts'], 0)
        self.assertEqual(result['brake_contacts'], 0)

    def test_static_rule_cache_preserves_exact_queries(self):
        from driving_lab.static_stops import fixed_stops
        from driving_lab.evidence import EvidenceWorld
        world = EvidenceWorld().world
        _, old = legacy()
        for t0 in [3.4, 6.4]:
            a = old.Traffic(world, t0, 'reactive')
            b = TrafficV2(world, t0, 'reactive')
            ids = ['NTjq-OhZ_97OMJ4xwJAxXg', 'YvA59bBZRRmPjWGrqz0zGg']
            for traffic in [a, b]:
                traffic.agents = {k:v for k,v in traffic.agents.items() if k in ids}
            original = [s for s in a.conflict_stops(dict(box(world.ego_pose(t0)), speed=8.), .05)
                        if s['reason']!='ego_priority_conflict']
            cached = fixed_stops(b, .05)
            normalize = lambda stops: sorted((str(s['lane_id']), round(s['s'], 7), s['reason']) for s in stops)
            self.assertEqual(normalize(original), normalize(cached))

    def test_full_traffic_state_restore(self):
        world = ScenarioWorld('follow')
        a = TrafficV2(world, 1., 'reactive')
        for i in range(40):
            T, speed = scripted_ego('follow', True, (i+1)*.05)
            a.step(.05, dict(box(T), speed=speed))
        state = copy.deepcopy(a.state())
        b = TrafficV2(ScenarioWorld('follow'), 1., 'reactive')
        b.restore(state)
        for i in range(40, 80):
            T, speed = scripted_ego('follow', True, (i+1)*.05)
            for t in [a, b]:
                t.step(.05, dict(box(T), speed=speed))
        self.assertEqual(a.state(), b.state())

    def test_source_patches_are_explicit_and_compilable(self):
        from driving_lab.common import VENDOR
        source = (VENDOR/'run_episode.py').read_text(encoding='utf-8')
        patched = patch_episode_source(source, 'follow_brake')
        compile(patched, 'gpu-bridge-cpu-wiring-test', 'exec')
        self.assertEqual(patched.count("if DRIVING_PROBE in ['follow_cruise','follow_brake']"), 1)
        self.assertIn("accel=-3.", patched)

    def test_existing_scene_follower_placement_matches_actor_pose(self):
        from driving_lab import live
        from driving_lab.evidence import EvidenceWorld
        evidence = EvidenceWorld()
        traffic = TrafficV2(evidence.world, 3.4, 'reactive')
        old = live.ALIGN_REMOTE
        try:
            live.ALIGN_REMOTE = RAW
            fixture = live.place_follower(traffic, evidence.world, 3.4)
        finally:
            live.ALIGN_REMOTE = old
        obj = next(v for v in traffic.objects() if v['track_id']==fixture['track_id'])
        self.assertTrue(np.array_equal(np.asarray(obj['pose']), np.array(fixture['pose_world'])))
        T = evidence.world.ego_pose(3.4)
        delta = T[:2, 3]-np.array(fixture['pose_world'])[:2, 3]
        self.assertAlmostEqual(np.linalg.norm(delta), 25., places=2)
        self.assertFalse(evidence.world.collision(box(T), 3.4, traffic.objects())['collision'])

    def test_contact_review_retains_original_raw_contact(self):
        c = read(OUT/'cases/hugsim_ltf_reactive_native.json')
        e = c['contacts'][0]
        self.assertTrue(e['recorded_contact']['static_collision'])
        self.assertTrue(e['raw_contact']['static_collision'])
        self.assertEqual(e['evidence_status'], 'STATIC_CONTACT_REQUIRES_REVIEW')
        self.assertEqual(len(e['static_point_ids']), 1)
        self.assertGreaterEqual(e['source_observation_counts'][0], 1)

    def test_real_detection_corners_transform(self):
        class Boxes:
            corners = np.array([[[x, y, z] for x in [-1, 1] for y in [-2, 2] for z in [0, 1]]])
        physical = dict(pose_world=rigid(10, 20, yaw=.3), T_ego_from_model_lidar=rigid(1.43, 0, 2.184, yaw=-np.pi/2))
        points = dict(boxes_3d=Boxes(), scores_3d=np.array([.9]), labels_3d=np.array([0]))
        value = capture_result(dict(pts_bbox=points), physical, ['car'])
        expected = Boxes.corners[0] @ (physical['pose_world'] @ physical['T_ego_from_model_lidar'])[:3, :3].T+(physical['pose_world'] @ physical['T_ego_from_model_lidar'])[:3, 3]
        self.assertLess(np.max(abs(expected-np.array(value['boxes'][0]['corners_world']))), 1e-12)
        self.assertFalse(value['fabricated'])
        self.assertEqual(len(value['boxes'][0]['footprint_world']), 4)
        points['track_ids'] = np.array([47])
        flat = capture_result(points, physical, ['car'])
        self.assertEqual(flat['result_layout'], 'top_level_tracking')
        self.assertEqual(flat['boxes'][0]['track_id'], 47)
        self.assertEqual(flat['boxes'][0]['corners_world'], value['boxes'][0]['corners_world'])
        points.update(boxes_3d_det=Boxes(),scores_3d_det=np.array([.4]),labels_3d_det=np.array([0]))
        self.assertEqual(capture_result(points,physical,['car'])['detection_boxes'][0]['score'],.4)

    def test_capture_forward_does_not_change_plan(self):
        class Boxes:
            corners = np.zeros((0, 8, 3))
        class Network:
            def __init__(self): self.module = type('Metadata', (), dict(CLASSES=['car']))()
            def __call__(self): return [dict(pts_bbox=dict(boxes_3d=Boxes()), plan=np.array([[1., 2.]]))]
        class Policy:
            def __init__(self): self.model, self.provenance = Network(), {}
            def infer(self, raw): return self.model()[0]['plan'], {}
        policy = Policy()
        raw = ({}, dict(physical=dict(pose_world=np.eye(4), T_ego_from_model_lidar=np.eye(4))))
        before = policy.infer(raw)[0].copy()
        install_capture(policy)
        after, extra = policy.infer(raw)
        self.assertTrue(np.array_equal(before, after))
        self.assertTrue(extra['perception']['available'])
        self.assertIsNone(policy.model.last_result)


if __name__ == '__main__':
    unittest.main(verbosity=2)
