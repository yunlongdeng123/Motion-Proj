"""Actual local CPU audit, immutable experiment contract, rigid-viewpoint packets."""
from pathlib import Path
from collections import Counter
import shutil
import numpy as np
from PIL import Image
from fs_common import load, write, sha, split_check, Sampler, CAMERAS, PARENT_SHA, perturb

HERE = Path(__file__).resolve().parent.parent
WORKSPACE = HERE.parents[2]


def main():
    mv = WORKSPACE/'deliverables/research/S1_multiview_A9_20261204'
    geom = WORKSPACE/'_remote/hugsim_alignment_20261206/restore_assets/data/geometry'
    views, split = load(geom/'views.json'), load(geom/'split.json')
    counts = split_check(split)
    fit = set(split['fit_raw'])
    for v in views:
        v['train'] = v['raw'] in fit
    assert len(views) == 597 and len({(v['raw'], v['camera']) for v in views}) == 597
    image_rows, pose_errors = [], []
    for v in views:
        K = np.array(v['K'])
        T = np.array(v['T_source_world_from_camera'])
        assert K.shape == (3, 3) and T.shape == (4, 4) and np.isfinite(K).all() and np.isfinite(T).all()
        assert K[0, 0] > 0 and K[1, 1] > 0 and np.allclose(T[3], [0, 0, 0, 1])
        error = abs(T[:3, :3].T@T[:3, :3]-np.eye(3)).max()
        assert error < 1e-5 and abs(np.linalg.det(T[:3, :3])-1) < 1e-5
        pose_errors.append(error)
        if v['train']:
            assert v['raw'] in fit
        image = mv/'evidence'/v['image']
        if image.exists():
            assert sha(image) == v['sha256']
            with Image.open(image) as im:
                assert im.size == (v['W'], v['H']) and im.mode == 'RGB'
            image_rows.append(dict(raw=v['raw'], camera=v['camera'], sha256=sha(image), fitting=v['train']))
    assert len(image_rows) == 117 and sum(r['fitting'] for r in image_rows) == 0
    sampler = Sampler(views)
    records = []
    state_5k = None
    for step in range(10000):
        v = sampler.views[sampler.next()]
        records.append((v['raw'], v['camera']))
        if step == 4999:
            state_5k = sampler.state()
    def sample_receipt(n):
        used = records[:n]
        assert set(x[0] for x in used) == fit
        return dict(updates=n, cameras=dict(Counter(x[1] for x in used)), fitting_times=len(set(x[0] for x in used)),
                    minimum_draws_per_camera_time=min(Counter(used).values()), holdout_draws=0)
    sampler2 = Sampler(views)
    sampler2.restore(state_5k)
    replay = [sampler2.views[sampler2.next()] for _ in range(40)]
    assert [(v['raw'], v['camera']) for v in replay] == records[5000:5040]
    runtime_source = mv/'evidence/code/runtime.py'
    shutil.copy2(runtime_source, HERE/'ops/native_runtime.py')
    restore_receipt = load(mv/'evidence_P0/probe_native_r1/runtime/restore_receipt.json')
    plan = dict(schema='S1.full_scene.front3.refinement.v1', status='CPU_LOCAL_PREPARED_REMOTE_AUDIT_PENDING',
        scene='Waymo scene-065 / segment15021599536622641101_556_150_576_150',
        parent=dict(name='S1：D＋影域修正', original_updates=10000, sha256=PARENT_SHA,
                    initialization='warm start best S1 weights; fresh Adam for the new objective'),
        formal_added_updates=dict(first_stop=5000, conditional_total=10000, native_total_at_first_stop=15000,
                                  native_total_at_final=20000, lr_schedule_end_added_update=10000),
        job_root='/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206',
        remote_sources=dict(parent_checkpoint='/root/autodl-tmp/_wsjob/shadow_takeover_20261201/runs/S1/complete_010000.pt',
            multiview_root='/root/autodl-tmp/_wsjob/s1_multiview_a9_20261204',
            alignment_root='/root/autodl-tmp/_wsjob/hugsim_alignment_20261206',
            geometry_views_sha256=sha(geom/'views.json'), geometry_split_sha256=sha(geom/'split.json'),
            native_helper='/root/autodl-tmp/_wsjob/closed_loop_pre_gpu_20261202/native/native_backend.py',
            native_helper_sha256=restore_receipt['frozen_helper_sha256'],
            python='/root/autodl-tmp/envs/drivingeditor/bin/python'),
        training_scope=dict(sky='shared environment cubemap, sky-only gradients from all three real cameras',
            static='all native static centres, scales, rotations, opacity and shared DC/SH appearance',
            road='overlapping local measured planes; ground-only normal/thickness regularization; trainable in-plane support',
            actors='all native canonical geometry and appearance within frozen GT-track boxes, observed surfaces only',
            frozen=['camera calibration', 'exposure poses', 'trajectories', 'learned shadow strengths/light', 'instance identity'],
            diffusion_calls=0, new_2d_teacher_frames=0),
        learning_rates=dict(xyz=.00002, xyz_final_ratio=.1, f_dc=.0005, f_rest=.000025,
                            opacity=.002, scaling=.0005, rotation=.00025, environment=.001),
        support=dict(voxel_m=.15, cap=180000, distinct_fitting_times_required=2,
            depth_source='existing static LiDAR optical-z cache; source-world camera exposure coordinates',
            sampling='up to8000 static depth samples per real camera; no sky or moving-object samples',
            road_normal_min_up_cos=.9, road_local_rmse_max_m=.08, native_road_attachment_radius_m=.3,
            normal_sigma_m=.015, topology='native rows preserved; measured extra rows fixed before optimization; no in-run densification/pruning'),
        native_point_counts_from_verified_S1=restore_receipt['points'],
        sampling=dict(fitting_times=140, fitting_images=420, regression_times=39, incremental_holdout_times=20,
            validation_images=177, seed=20261206, camera_policy='round robin; shuffled complete time epochs per camera',
            exposure='actual rectified K and exposure pose; physical model_timestamp per camera',
            note='The original S1 may have seen incremental20. Regression39 and incremental20 remain separate.'),
        smoke=dict(real_gpu_minimum_seconds=600, minimum_updates=300, checkpoint_boundary=100,
            replay_next_update=101, full_state_restore=True, all_parameter_groups_nonzero_gradients=True,
            evaluation_real_camera_rows=9, evaluation_front_probe_rows=33,
            next_stage='fresh original S1, never promote smoke weights', extra_updates_separately_accounted=True),
        gate5k=dict(numerical='fs_common.continuation_gate', visual='bound review by Codex or user; no prefilled passing verdict',
            fail_action='preserve added5K weights and evidence; do not continue to10K or alter thresholds',
            front_psnr_allowed_drop_db=.2, front_lpips_allowed_increase=.005,
            side_psnr_required_gain_db=3, side_lpips_required_ratio=.8,
            geometry_5k=dict(road_median_m=.2, road_p90_m=.5, correct_road_mass=.8, wrong_road_mass=.15, coverage=.95),
            geometry_10k=dict(road_median_m=.15, road_p90_m=.3, correct_road_mass=.9, wrong_road_mass=.05, coverage=.98),
            new_views=dict(sky_gray_fraction=.01, sky_seam_jump_gray=8, yaw_overlap_mae_gray=5,
                           supported_sparse_depth_p90_m=.75)),
        power=dict(this_cpu_turn_ssh_calls=0, this_cpu_turn_gpu_runs=0, this_cpu_turn_power_actions=0,
                   inherited_state='OFF per latest verified receipt', automatic_power_control_in_package=False))
    write(HERE/'plan.json', plan)
    write(HERE/'data/views.json', views)
    write(HERE/'data/split.json', split)
    # Freeze matrices for six regression times. A20 is the retained vehicle.
    frames = load(mv/'evidence/data/frames.json')
    mapping = load(WORKSPACE/'_remote/hugsim_alignment_20261206/restore_assets/data/actor_mapping.json')['owner_to_track']
    timeline, centres = [], []
    for f in frames:
        found = [o for o in f['objects'] if o['track_id'] == mapping['21']]
        if not found:
            continue
        o = found[0]
        E = np.array(f['T_world_from_ego'])
        timeline.append(f['timestamp_us']*1e-6)
        centres.append(np.array(o['center_vehicle'])@E[:3, :3].T+E[:3, 3])
    centres = np.array(centres)
    timeline = np.array(timeline)
    packets, rigid_errors = [], []
    for raw in [4, 39, 119, 134, 170, 194]:
        rig = [next(v for v in views if v['raw'] == raw and v['camera'] == c) for c in CAMERAS]
        front = rig[0]; T0 = np.array(front['T_source_world_from_camera']); E = np.array(front['T_world_from_ego_exposure'])
        assert timeline[0] <= front['timestamp_s'] <= timeline[-1]
        pivot = np.array([np.interp(front['timestamp_s'], timeline, centres[:, j]) for j in range(3)])
        cases = [(f'yaw{a:+}', 0, a, None) for a in [0, -15, -5, 5, 15]]
        cases += [(f'lat{x:+}', x, 0, None) for x in [-2, -1, 1, 2]]
        cases += [(f'orbit{a:+}', 0, a, pivot) for a in [-15, 15]]
        for name, lateral, angle, center in cases:
            T = perturb(T0, E, lateral, angle, center)
            A = T@np.linalg.inv(T0)
            if name.startswith('yaw'):
                assert np.linalg.norm(T[:3, 3]-T0[:3, 3]) < 1e-9
            cameras = []
            transformed = [A@np.array(v['T_source_world_from_camera']) for v in rig]
            for i, v in enumerate(rig):
                if i:
                    before = np.linalg.inv(T0)@np.array(v['T_source_world_from_camera'])
                    after = np.linalg.inv(transformed[0])@transformed[i]
                    rigid_errors.append(abs(before-after).max())
                cameras.append(dict(camera=v['camera'], K=v['K'], width=v['W'], height=v['H'],
                    model_timestamp=v['model_timestamp'], T_source_world_from_camera=transformed[i].tolist()))
            packets.append(dict(raw=raw, case=name, A_world=A.tolist(), cameras=cameras,
                edit_conditions=['joint', 'delete_A9'], orbit_target='A20 source-world GT interpolated centre; frozen for all backends' if center is not None else None))
    assert len(packets) == 66 and max(rigid_errors) < 1e-8
    write(HERE/'data/viewpoint_packets.json', dict(status='CPU_MATRICES_VERIFIED', front_cases=66,
        camera_matrices=198, image_conditions=396, maximum_rig_relative_transform_error=float(max(rigid_errors)), packets=packets))
    write(HERE/'cpu_inventory.json', dict(status='LOCAL_CPU_AUDIT_PASSED_REMOTE_INPUT_AUDIT_PENDING',
        **counts, metadata_views_checked=597, local_real_images_verified=117, fitting_images_local=0,
        remaining_remote_real_images=480, local_image_rows=image_rows,
        calibration_orthogonality_max_error=float(max(pose_errors)), sampler_added5k=sample_receipt(5000),
        sampler_added10k=sample_receipt(10000), sampler_5k_continuation_next40_exact=True,
        viewpoint_front_cases=66, viewpoint_camera_matrices=198,
        sources=dict(views=sha(geom/'views.json'), split=sha(geom/'split.json'),
                     original_S1_archive=sha(mv/'sources/original_S1_source.tar.gz'), native_runtime=sha(runtime_source)),
        full_remote_CPU_pending=['597 input filesets SHA/shape verification', 'fit140-only full static support and local road planes',
                                  'original checkpoint/helper identity and native source availability'],
        GPU_pending=['real600s smoke', 'full CUDA restore and update101 replay', 'formal added5K', '5K numerical/image gate', 'conditional continuation to added10K'],
        accounting=dict(new_training_updates=0, new_diffusion_calls=0, new_gpu_renders=0, ssh_calls=0, power_actions=0)))
    print('LOCAL_CPU_PREPARED', len(views), len(image_rows), len(packets)*3)


if __name__ == '__main__':
    main()
