"""提出新的5K合同并核对步数/数据划分；不实现或启动训练。"""
from pathlib import Path
import json
from collections import Counter

HERE = Path(__file__).resolve().parents[1]
OLD = HERE.parent / 'S1_full_scene_retrain_20261206'


def write(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    split = json.loads((OLD / 'data/split.json').read_text(encoding='utf-8'))
    plan = dict(
        task_id='S1-NOVEL-VIEW-20261207', run_id='proposed_geometry_aware_5k',
        status='PROPOSED_NOT_IMPLEMENTED_NOT_STARTED', scope='scene-065 原生场景新机位重建，全部车辆保留',
        parent=dict(name='S1：D＋影域修正 · 原10K',
                    sha256='f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428',
                    path='/root/autodl-tmp/_wsjob/shadow_takeover_20261201/runs/S1/complete_010000.pt',
                    optimizer='新目标使用 fresh Adam；正式累计更新10K+新增5K',
                    controls=['原S1', '已完成的三摄完整场景5K', '同位姿HUGSIM']),
        objective=dict(primary_lateral_m=[-.1, -.25, -.5, -1, .1, .25, .5, 1],
                       primary_yaw_deg=[-15, -5, -3, -1, 1, 3, 5, 15],
                       stress_lateral_m=[-2, 2], stress_orbit_deg=[-15, 15],
                       components=['道路与细杆/树干几何', '跨相机天空与颜色', '车辆已观测表面与遮挡稳定性']),
        inputs=dict(fit_times=140, fit_images=420, regression_times=39, incremental_holdout_times=20,
                    evaluation_images=177, split=split,
                    build_inputs=['fit140真实RGB/稀疏LiDAR/语义/实例', '真实曝光时刻K与相机/车辆位姿', '原S1场景参数'],
                    new_diffusion_calls=0, virtual_rgb_teacher_images=0,
                    sky_boundary_erosion_pixels=3, minimum_distinct_times=2,
                    actor_depth_current_gap='既有lidar_fast剔除标注车框内点，旧三摄5K depth loss仅instance==0；车辆新监督须重新提取',
                    actor_lidar_source='原Waymo TFRecord的5个LiDAR双回波；fit140内实例归属与规范空间融合',
                    support_initialization='复用已核验fit140几何，颜色经过新相机响应逆变换后重新聚合',
                    inherited_holdout_note='原S1可能见过incremental20，两个评价组分别报告'),
        preprocessing=[
            dict(module='相机颜色响应',
                 method='先用同刻天空重叠及可靠静态LiDAR对应点估计相机增益/偏置与已知快门的低维响应；前视参考曝光固定规范色域',
                 representation='I_c,t=diag(g_c)*(shutter_c,t/reference_shutter_c)^kappa_c*I_shared+b_c；g为正，初始范围[0.5,2]，b范围[-0.1,0.1]；每摄像头少量固定参数',
                 calibration_data='fit140；fit内部70/70诊断重放；真实留出177图仅评价',
                 query='新机位使用实体相机ID与该物理时刻的已知/插值快门；响应参数冻结，响应与偏航/横移无关'),
            dict(module='天空初始化',
                 method='三摄真实天空方向投票，排除边界/饱和/色彩冲突；规范色域稳健聚合与轻量方向平滑',
                 outputs=['共享天空立方体', '逐texel观测次数/拟合时刻数/来源相机', '低支持区域标记']),
            dict(module='道路与背景',
                 method='可靠LiDAR局部薄面；对实际遮挡道路的既有高斯建立几何/语义贡献标签；拆分大尺度错误支撑并优化其可见权重',
                 guards='地面候选由多时刻深度和语义共同决定；杆件/树干保留独立表面；三维自由空间约束作用于可见射线'),
            dict(module='原生车辆',
                 method='从原始TFRecord单独提取fit140车辆点，保留车内返回；按对应采集时刻轨迹转入规范空间，投到曝光时刻相机后约束已观测表面',
                 validity='NLZ/无效返回剔除；重叠框归属不明与路面混入剔除；至少两时刻一致；保留点的时间来源和运动不确定度，优先低运动片段',
                 cache=['actor_lidar/actor*_fit140.npz', 'actor_depth/{raw}_{camera}.npz', '点来源/时间/运动置信度'],
                 outputs=['已观测表面支撑', '表面可见性/角度覆盖', '规范空间尺度与自由空间约束'])],
        formal_budget=dict(optimizer_updates=5000, rendered_real_views=4100, rendered_virtual_geometry_views=900,
                           total_training_view_renders=5000, seed=20261207,
                           one_optimizer_update='一个训练相机的一次联合场景前向/反向；多项损失合并一次Adam.step',
                           separate_accounting=['CPU初始化与参数改写', '真实GPU smoke/恢复重放', '固定评价与同位姿HUGSIM渲染']),
        phases=[
            dict(updates=[1, 500], count=500, real=500, virtual_geometry=0,
                 train='天空/相机响应/可靠道路外观及可见权重', frozen='原生高斯中心/尺度与车辆轨迹',
                 goal='统一三摄颜色，建立共享天空与道路接管初始状态'),
            dict(updates=[501, 3500], count=3000, real=2400, virtual_geometry=600,
                 train='完整背景和车辆已观测规范空间几何/外观，局部薄面；相机响应冻结',
                 goal='修正多层错误支撑，增加可靠表面采样并优化真实可见性',
                 sampling='每5步4个真实视图+1个虚拟几何视图'),
            dict(updates=[3501, 5000], count=1500, real=1200, virtual_geometry=300,
                 train='固定拓扑下的几何/颜色细化；相机响应冻结',
                 goal='收敛并保护三摄原机位与小位移连续性', sampling='每5步4真实+1虚拟几何')],
        virtual_sampling=dict(source_times='仅fit140，使用真实曝光时刻的同一场景状态',
                              lateral_m=[-.1, -.25, -.5, .1, .25, .5], yaw_deg=[-5, -3, -1, 1, 3, 5],
                              targets='可靠局部表面深度/法线、自由空间、正确静态可见贡献、已观测车辆表面',
                              visibility='固定实测LiDAR与当前真实车辆框过滤；源视图深度一致和至少两时刻支撑；置信度分区',
                              density='有可靠表面支撑的区域才参与几何目标'),
        losses=dict(
            real_photometric='0.8 Charbonnier + 0.2 SSIM，按真实相机响应监督',
            geometry='LiDAR光学深度Huber、深度分布/自由空间、局部表面法线/厚度、错误可见贡献',
            multiview='fit图之间的实测三维对应与可见性约束；连续机位共享同一三维表面',
            sky='规范天空重投影与小权重方向平滑；逐texel支持来源记录',
            vehicles='规范空间实测表面/射线自由空间、实例归属、边界与尺度正则',
            initial_weights=dict(depth=.1, depth_spread=.025, coverage=.05, bad_visible_mass=.1,
                                 free_space=.05, surface_alignment=.05, ground_height=.15,
                                 ground_thickness=.1, camera_response=.001, sky_TV=.0001),
            implementation_freeze='CPU单位/掩码/梯度路由核验后做真实smoke；正式前冻结科学配置与阈值'),
        geometric_loss_implementation=dict(
            bad_visible_mass='可靠道路局部面内：按高斯中心离面高度和沿法线sigma生成bad_i；约束sum(alphaT_i*bad_i)/(alpha+eps)',
            free_space='在实测命中之前的可靠自由射线上，直接惩罚高斯占据/不透明度及支撑越界，而非只约束合成平均深度',
            training_feature_layout='单次24通道raster；训练专用布局复用速度通道1/2/3编码道路good/bad与已观测车面bad贡献，owner与深度槽保持',
            query_feature_layout='传感器查询使用原生完整速度/owner/depth布局；布局枚举随检查点与API回执记录',
            additional_raster_passes_per_training_step=0),
        learning_rates=dict(xyz=2e-5, xyz_final=2e-6, xyz_schedule_updates=5000,
                            f_dc=5e-4, f_rest=2.5e-5, scaling=5e-4, rotation=2.5e-4,
                            opacity=2e-3, environment=1e-3, camera_response=1e-4, dynamic_multiplier=.5,
                            position_anchor='可信既有几何保留弱锚定；实测不一致区域降低锚定，按置信度分区'),
        topology=dict(first_event=600, final_event=3400, interval=100, frozen_after=3500,
                      static_including_road_cap=1800000, dynamic_cap=1050000, total_cap=2850000,
                      trigger='原生屏幕梯度/残差+多时刻可见性+实测支撑；优先拆分过大错误支撑',
                      pruning='多时刻自由空间冲突或长期低贡献；保护有真实证据的细杆/树干',
                      global_opacity_reset=False, identity='持久UID、父子关系、owner和Adam矩随拓扑同步',
                      optimizer_migration='由统一TopologyManager替换Parameter并迁移外部Adam状态；不直接调用只更新模型内部optimizer的旧增密入口',
                      dependent_buffers=['动态actor_id/语义owner/谱系/增密统计', '道路附着行ID与目标表面映射',
                                         '阴影接收者行ID与近邻缓存', 'SGCM相关逐行元数据与静态/动态边界'],
                      restore_acceptance='跨增密事件冷恢复后下一步参数、Adam、UID、采样和RGB重放一致'),
        checkpoints=dict(steps=[0, 1000, 2500, 5000], rolling_interval=500,
                         complete_state=['场景参数/天空/相机响应', '所有Adam矩和步数', '高斯UID/owner/父子拓扑/增密统计',
                                         '道路与车辆几何支撑/来源', '采样器/RNG/正式计数/LR阶段', '源码/输入版本与物理坐标合同']),
        smoke=dict(real_gpu_minimum_seconds=600, shortened_engineering_phase_calendar=[50, 100, 150],
                   shortened_engineering_topology_events=[75, 125], formal_calendar_changed=False,
                   checks=['真实前向/反向/finite loss/数据与显存', '增密/裁剪后完整保存与恢复',
                           '真实相机+虚拟几何分支', '固定评价与传感器下一机位入口',
                           '冷启动恢复后下一步loss/参数/Adam/采样/RNG完全一致'],
                   initialization_after_smoke='正式从原S1及冻结预处理状态重新初始化；smoke单列'),
        evaluation=dict(real_images=177, real_cohorts=['regression39', 'incremental20'],
                        paired_pose_raws=[4, 39, 119, 134, 170, 194], fitted_probe_raw=170,
                        primary_cohort_raws=[4, 39, 119, 134, 194], all_cameras=True, all_actors_kept=True,
                        novel_metrics=['同位姿RGB图审', '稀疏独立静态/道路深度', '正确/错误可见贡献',
                                       '纯转头重合域单应一致性', '天空响应校正后的接缝', '车辆已观测表面形变'],
                        same_pose_hugsim=True, novel_rgb_psnr=False),
        acceptance=dict(
            original_front=dict(max_psnr_drop_db=.2, max_background_psnr_drop_db=.2, max_lpips_increase=.005),
            native_sides=dict(min_psnr_gain_vs_original_S1_db=3, max_psnr_drop_vs_archived_front3_5k_db=.2,
                              max_lpips_ratio_vs_original_S1=.8, max_lpips_ratio_vs_archived_front3_5k=1.02),
            unedited_primary_range=dict(lateral_abs_m=1, road_depth_p90_m=.5, static_depth_p90_m=.75,
                                        correct_road_visible_mass=.8, wrong_road_visible_mass_max=.15, road_alpha95_coverage=.95),
            yaw=dict(overlap_mae_1to5deg_gray=2.5, overlap_mae_15deg_gray=5, supported_sky_seam_jump_gray=8),
            visual=dict(local_abs_le_025m='原机位附近无新增结构断裂', primary_abs_le_1m='道路线连续、细杆不复制、已观测车面不分层碎裂',
                        reviewer='Codex结构化图审或用户；human_verdict保持null直到用户填写'),
            aggregation='regression39/incremental20分别判定；原生5时刻与fit170分列；正负偏移分列；2m/绕车压力组独立展示',
            failure='保留权重/失败证据并结束本轮；不自动转10K或改门限'),
        outputs=['完整5K权重与精简推理权重', '支持相机ID/显式K/T/独立时钟的原生传感器入口',
                 '相机响应/天空方向支持图/高斯几何来源与UID', '原S1/旧三摄5K/新5K/HUGSIM同位姿浏览器',
                 '0/1K/2.5K/5K原机位与新机位指标、保存恢复/资源/计算账本'],
        estimated_resources=dict(gpu='已有RTX4080 SUPER，正式与其他GPU任务错开执行',
                                 smoke_minutes=10, formal_estimated_minutes=[30, 60],
                                 evaluation_packaging_estimated_minutes=[15, 30],
                                 gpu_training_peak_target_GiB=20,
                                 runtime_loading='采用本轮逐像素复核的float32训练图像缓存；保留原冻结源码'),
        execution_authorization='本次仅诊断与方案；无重训启动器或自动排队任务',
        failure_ledger_refs=['S1-FULL-F01'])
    write('plan_5k.json', plan)
    steps = []
    camera = Counter()
    real_index = 0
    for phase in plan['phases']:
        local = []
        for i in range(phase['updates'][0], phase['updates'][1] + 1):
            virtual = i > 500 and (i - 500) % 5 == 0
            if not virtual:
                camera[['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'][real_index % 3]] += 1
                real_index += 1
            steps.append((i, virtual)); local.append(virtual)
        assert sum(local) == phase['virtual_geometry']
        assert len(local) - sum(local) == phase['real']
    assert [s for s, _ in steps] == list(range(1, 5001))
    assert sum(v for _, v in steps) == 900
    fit = set(split['fit_raw'])
    assert len(fit) == 140 and not fit & (set(split['regression_raw']) | set(split['incremental_holdout_raw']))
    assert 170 in fit and not set(plan['evaluation']['primary_cohort_raws']) & fit
    assert sum(camera.values()) == 4100 and max(camera.values()) - min(camera.values()) <= 1
    write('plan_audit.json', dict(status='PROPOSED_CONTRACT_CPU_AUDITED', optimizer_steps=5000,
        real_view_renders=4100, virtual_geometry_renders=900, real_camera_counts=dict(camera),
        fit_holdout_disjoint=True, fitted_probe_170_separated=True,
        topology_events=list(range(600, 3401, 100)), trainer_implemented=False,
        smoke_executed_for_new_method=False, formal_training_updates=0))
    print('PLAN_AUDITED', 5000, 4100, 900, dict(camera))


if __name__ == '__main__':
    main()
