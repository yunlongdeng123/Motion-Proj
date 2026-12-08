"""冻结官方配置、原始日志身份及与既有诊断完全相同的相机查询。"""
from pathlib import Path
import copy
import hashlib
import json
import sys
import numpy as np
from omegaconf import OmegaConf

ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208')
VENDOR=ROOT/'vendor/drivestudio'
PREV=Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207')


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')


def main():
    official=OmegaConf.load(VENDOR/'configs/omnire_extended_cam.yaml')
    cfg=OmegaConf.merge(official,OmegaConf.load(VENDOR/'configs/datasets/waymo/3cams.yaml'))
    cfg.pop('dataset',None)
    cfg.data.data_root=str(ROOT/'data/processed/validation');cfg.data.scene_idx=65
    cfg.data.preload_device='cpu';cfg.data.start_timestep=0;cfg.data.end_timestep=-1
    cfg.logging.saveckpt_freq=5000
    configs=ROOT/'configs';configs.mkdir(exist_ok=True)
    OmegaConf.save(cfg,configs/'omnire_full_smpl.yaml')
    # Available-data control: same official background/vehicle/deformation
    # implementation, without the unavailable human template fitting branch.
    no=copy.deepcopy(cfg);no.model.pop('SMPLNodes');no.data.pixel_source.load_smpl=False
    OmegaConf.save(no,configs/'omnire_no_smpl.yaml')
    # Data loading CPU check uses a small frame range only, not a trained model.
    cpu=copy.deepcopy(no);cpu.data.end_timestep=2;cpu.data.pixel_source.downscale_when_loading=[8,8,8]
    OmegaConf.save(cpu,configs/'cpu_loader_probe.yaml')
    E0=np.loadtxt(ROOT/'data/processed/validation/065/ego_pose/000.txt')
    world_to_omni=np.linalg.inv(E0)
    packets=json.loads((PREV/'packets.json').read_text())['packets']
    rng=np.random.default_rng(20261208);projections=[];poses=[];rows=[]
    for p in packets:
        q=copy.deepcopy(p)
        for spec in q['cameras']:
            T=np.array(spec['T_source_world_from_camera']);local=world_to_omni@T
            K=np.array(spec['K']);pc=np.c_[rng.uniform(-3,3,(80,2)),rng.uniform(3,70,80)]
            pw=pc@T[:3,:3].T+T[:3,3]
            po=pw@world_to_omni[:3,:3].T+world_to_omni[:3,3]
            recovered=(po-local[:3,3])@local[:3,:3]
            u=pc@K.T;v=recovered@K.T
            err=float(abs(u[:,:2]/u[:,2:]-v[:,:2]/v[:,2:]).max());projections.append(err)
            pe=float(abs(E0@local-T).max());poses.append(pe)
            spec.update(T_omnire_from_camera=local.tolist(),image_index=3*p['raw']+['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'].index(spec['camera']),
                native_frame_normed_time=p['raw']/198.,exposure_normed_time=(spec['model_timestamp']+1.98)/3.96)
        rows.append(q)
    assert max(projections)<1e-7 and max(poses)<1e-9
    write(ROOT/'query_packets.json',dict(packets=rows,context_id='15021599536622641101_556_150_576_150',
        origin_world_from_omnire=E0.tolist(),source_world_to_omnire=world_to_omni.tolist(),
        views=378,projection_point_checks=len(projections)*80,projection_max_error_px=max(projections),
        pose_roundtrip_max_error=max(poses),source_packets_sha256=hashlib.sha256((PREV/'packets.json').read_bytes()).hexdigest(),
        query_camera_refinement=False,affine_reference='same camera and recorded image index; independent of query displacement',
        timing_modes=['official frame-index actor state','explicit exposure-interpolated rigid pose, separately labeled']))
    contract=dict(task_id='OMNIRE-SCENE065-CPU-20261208',status='CPU_PREPARATION_GPU_NOT_EXECUTED',
        official_repo='https://github.com/ziyc/drivestudio',official_commit='e59bda4fa681f829dbb1d65f0de582b0f633c450',
        main_config='omnire_extended_cam.yaml',reason='597 images; author recommends extended config for 450+ images',
        variants={'no_smpl':'available-data background/vehicle control; pedestrians use official DeformableNodes',
                  'full_smpl':'original full model; requires actual fitted humanpose/smpl.pkl and licensed body template'},
        planned_steps=dict(last_native_step_index=40000,actual_native_optimizer_updates=40001,seed=0,
            native_loop='inclusive indices 0..40000, faithfully preserving official implementation',
            snapshots=[5000,10000,20000,40000],early_snapshot='5K is diagnostic only; final native baseline uses full official schedule'),
        data=dict(context_id='15021599536622641101_556_150_576_150',split='validation',frames=199,cameras=[0,1,2],
            images=597,train_resolution=[960,640],train_times='all 199; factual RGB is in-sample',
            query_resolution=[480,320],original_s1_sha256='f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428'),
        query=dict(raw=[4,39,119,134,170,194],views=378,poses='same 21 poses per timestamp as previous S1/HUGSIM diagnosis',
            supplemental_qualitative_raw=[0,40,80],factual_native_refined_views=18,
            factual_native_role='training loader camera and native CamPose enabled; separate from same-physical-pose queries',
            sh0=True,independent_background=True,independent_a9=True,
            outputs=['RGB','raw RGB','alpha','expected optical-z','optical-z second moment','native covariance','instance alphaT']),
        smoke=dict(minimum_actual_cuda_seconds=600,compressed_engineering_calendar=True,
            cover=['forward/backward/finite loss/data/memory','densify/cull/opacity reset','error-cache refresh',
                'complete Adam/RNG/statistics/sampler save','independent cold load and identical next update',
                'full RGB/alpha/depth and next-stage novel camera renderer'],
            formal_method_calendar_unchanged=True,formal_requires_passed_bound_receipt=True),
        current_counts=dict(gpu_renders=0,scene_training_updates=0,diffusion_calls=0),
        failure_ledger_refs=['S1-FULL-F01'],failure_ledger_delta='none',human_verdict=None)
    write(ROOT/'contract.json',contract)
    print('CONTRACT_READY',max(projections),max(poses))


if __name__=='__main__':main()
