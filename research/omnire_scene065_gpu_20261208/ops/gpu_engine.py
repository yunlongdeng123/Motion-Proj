"""GPU 待验入口：官方训练步骤 + 完整恢复侧车。CPU 准备阶段不调用。"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,copy,hashlib,json,random,subprocess,sys,time
import numpy as np
import torch
from omegaconf import OmegaConf
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
VENDOR=ROOT/'vendor/drivestudio'
sys.path.insert(0,str(VENDOR))
from full_state import pack,save,restore,cpu

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def source_id():
    files=[ROOT/'ops'/name for name in ['full_state.py','gpu_engine.py','render_queries.py']]
    return hashlib.sha256(''.join(p.name+digest(p) for p in files).encode()).hexdigest()
def seed():
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);np.random.seed(0);random.seed(0)
def load_cfg(path,smoke=False):
    cfg=OmegaConf.load(path)
    if cfg.data.pixel_source.load_smpl:
        assert (ROOT/'data/processed/validation/065/humanpose/smpl.pkl').is_file(),'full SMPL requires actual fitted human poses'
        assert (VENDOR/'smpl_models/SMPL_NEUTRAL.pkl').is_file(),'full SMPL requires licensed template'
    if smoke:
        # Short engineering calendar only. Formal loss, data, LR and calendar
        # remain byte-identical to the frozen official configuration.
        cfg.trainer.gaussian_ctrl_general_cfg.warmup_steps=10
        cfg.trainer.gaussian_ctrl_general_cfg.refine_interval=10
        cfg.trainer.gaussian_ctrl_general_cfg.reset_alpha_interval=80
        cfg.trainer.optim.cache_buffer_freq=40
        for model in cfg.model.values():
            if 'ctrl' in model:
                model.ctrl.pop('reset_alpha_interval',None)
                model.ctrl.pop('refine_interval',None)
    return cfg

def construct(cfg,state=None):
    from datasets.driving_dataset import DrivingDataset
    from utils.misc import import_str
    dataset=DrivingDataset(data_cfg=cfg.data)
    working=copy.deepcopy(cfg)
    if state:
        for k in list(working.model):
            if k not in state['model']['models']:working.model.pop(k)
    trainer=import_str(working.trainer.type)(**working.trainer,num_timesteps=dataset.num_img_timesteps,
        model_config=working.model,num_train_images=len(dataset.train_image_set),num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps,scene_aabb=state['scene_aabb'] if state else dataset.get_aabb().reshape(2,3),
        device=torch.device('cuda'))
    roster={}
    if state:
        restore(state,trainer,dataset);roster=state['roster']
    else:
        # Capture dictionary order used by the official canonical-instance
        # initializer. Do not infer point_ids from unrelated S1 actor numbers.
        for name,m in trainer.models.items():
            if name not in ['RigidNodes','DeformableNodes','SMPLNodes']:continue
            original=m.create_from_pcd
            def wrap(instance_pts_dict,original=original,name=name,**kw):
                roster[name]=[dict(model_instance=i,dataset_instance=int(k),
                    true_instance=int(dataset.pixel_source.instances_true_id[int(k)]))
                    for i,k in enumerate(instance_pts_dict)]
                return original(instance_pts_dict=instance_pts_dict,**kw)
            m.create_from_pcd=wrap
        trainer.init_gaussians_from_dataset(dataset=dataset);trainer.initialize_optimizer()
    if cfg.get('engineering_smoke',False):
        # Only affects smoke densification warm-up; enables exercising topology
        # mutation with the full scene within the short engineering calendar.
        for name in trainer.gaussian_classes:trainer.models[name].num_train_images=3
    return trainer,dataset,roster

def update(trainer,dataset,step,cache_freq):
    from models.video_utils import render_images
    trainer.set_train();trainer.preprocess_per_train_step(step=step);trainer.optimizer_zero_grad()
    im,cam=dataset.train_image_set.next(trainer._get_downscale_factor())
    im={k:v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k,v in im.items()}
    cam={k:v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k,v in cam.items()}
    out=trainer(im,cam);trainer.update_visibility_filter()
    losses=trainer.compute_losses(outputs=out,image_infos=im,cam_infos=cam)
    assert all(torch.isfinite(v).all() for v in losses.values())
    trainer.backward(losses);trainer.postprocess_per_train_step(step=step)
    if step>0 and cache_freq>0 and step%cache_freq==0:
        trainer.set_eval()
        with torch.no_grad():
            dataset.pixel_source.update_downscale_factor(1/dataset.pixel_source.buffer_downscale)
            try:rendered=render_images(trainer=trainer,dataset=dataset.full_image_set)
            finally:dataset.pixel_source.reset_downscale_factor()
            dataset.pixel_source.update_image_error_maps(rendered)
    torch.cuda.synchronize()
    return dict(step=step,image_id=int(im['img_idx'].flatten()[0]),losses={k:float(v.detach()) for k,v in losses.items()},
        gaussians=trainer.get_gaussian_count(),allocated_bytes=torch.cuda.max_memory_allocated())

def compare(a,b,path='root'):
    if torch.is_tensor(a):
        assert a.shape==b.shape and torch.equal(a.cpu(),b.cpu()),'cold replay tensor mismatch '+path
        return a.numel()
    if isinstance(a,dict):
        assert set(a)==set(b),path
        return sum(compare(a[k],b[k],path+'.'+str(k)) for k in a)
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b),path
        return sum(compare(x,y,path+f'[{i}]') for i,(x,y) in enumerate(zip(a,b)))
    if isinstance(a,np.ndarray):assert np.array_equal(a,b),path;return a.size
    assert a==b,(path,a,b)
    return 1

def cold_probe(args):
    # This is a distinct Python process and newly constructed dataset/model.
    state=torch.load(args.resume,map_location='cpu')
    cfg=OmegaConf.create(state['config']);trainer,dataset,roster=construct(cfg,state)
    before=pack(trainer,dataset,state['next_step'],state['config'],roster)
    count=compare(state,before)
    result=update(trainer,dataset,state['next_step'],cfg.trainer.optim.cache_buffer_freq)
    save(args.output,trainer,dataset,state['next_step']+1,state['config'],roster)
    write(str(args.output)+'.json',dict(status='COLD_LOAD_EXACT_BEFORE_NEXT_STEP',scalar_comparisons=count,next_step=result))

def main(args):
    assert torch.cuda.is_available() and torch.cuda.device_count()>0,'CUDA GPU required; CPU prep must not invoke training'
    assert (ROOT/'cpu_data_audit.json').is_file() and (ROOT/'cpu_loader_audit.json').is_file()
    os.chdir(VENDOR);seed()
    if args.mode=='cold':return cold_probe(args)
    cfg=load_cfg(args.config,args.mode=='smoke');out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    if args.mode=='smoke':cfg.engineering_smoke=True
    cfg.log_dir=str(out)
    if args.mode=='formal':
        gate=json.loads((ROOT/'gpu_smoke_passed.json').read_text())
        assert gate['status'] in ['PASSED','READY_WITH_NATIVE_FP32_VARIATION'] and gate['config_sha256']==digest(args.config)
        if gate['status']=='READY_WITH_NATIVE_FP32_VARIATION':
            assert gate['loaded_state_bitwise_exact'] and gate['rng_and_topology_exact']
            assert gate['fixed_input_bitwise_exact'] and gate['native_roundoff_normalized_max']<=64*torch.finfo(torch.float32).eps
        assert gate['source_id']==source_id() and gate['data_ready_sha256']==digest(ROOT/'data_ready.json')
        assert gate['gpu_name']==torch.cuda.get_device_name(0)
    state=torch.load(args.resume,map_location='cpu') if args.resume else None
    if state:
        prior=copy.deepcopy(state['config']);current=OmegaConf.to_container(cfg,resolve=True)
        prior.pop('log_dir',None);current.pop('log_dir',None)
        assert prior==current,'resume method/config changed'
    trainer,dataset,roster=construct(cfg,state)
    serialized=OmegaConf.to_container(cfg,resolve=True)
    OmegaConf.save(cfg,out/'config.yaml');write(out/'roster.json',roster)
    start=time.monotonic();start_step=state['next_step'] if state else 0;step=start_step
    smoke_topology=False;smoke_reset=False;cache_seen=False
    max_step=int(cfg.trainer.optim.num_iters)
    if args.mode=='formal' and args.stop_index is not None:max_step=min(max_step,args.stop_index)
    with (out/'train.jsonl').open('a') as log:
        while step<=max_step:
            before=trainer.get_gaussian_count()
            result=update(trainer,dataset,step,cfg.trainer.optim.cache_buffer_freq)
            smoke_topology|=result['gaussians']!=before
            smoke_reset|=step>10 and step%80==10
            cache_seen|=step>0 and step%cfg.trainer.optim.cache_buffer_freq==0
            result['elapsed_seconds']=time.monotonic()-start;log.write(json.dumps(result)+'\n');log.flush()
            print(json.dumps(result),flush=True)
            step+=1
            if args.mode=='formal' and result['step']>0 and result['step']%int(cfg.logging.saveckpt_freq)==0:
                save(out/f'full_{result["step"]:06}.pt',trainer,dataset,step,serialized,roster)
            if args.mode=='smoke' and time.monotonic()-start>=600 and smoke_topology and smoke_reset and cache_seen:
                break
    if args.mode=='formal':
        if (step-1) not in [5000,10000,20000,40000]:
            save(out/f'full_{step-1:06}.pt',trainer,dataset,step,serialized,roster)
        write(out/'training_complete.json',dict(last_step=step-1,updates=step-start_step,
            status='TRAINING_DONE_QUERY_PENDING' if step>cfg.trainer.optim.num_iters else 'STAGE_DONE_QUERY_PENDING'))
        return
    assert time.monotonic()-start>=600 and smoke_topology and smoke_reset and cache_seen
    gpu_training_seconds=time.monotonic()-start
    snap=out/'recovery_input.pt';save(snap,trainer,dataset,step,serialized,roster)
    expected_result=update(trainer,dataset,step,cfg.trainer.optim.cache_buffer_freq)
    expected=pack(trainer,dataset,step+1,serialized,roster)
    torch.save(expected,out/'expected_next.pt')
    write(out/'expected_next.json',expected_result)
    replay=out/'cold_next.pt'
    # Free original CUDA allocations before launching independent cold replay.
    del trainer,dataset;import gc;gc.collect();torch.cuda.empty_cache()
    subprocess.run([sys.executable,__file__,'cold','--resume',str(snap),'--output',str(replay)],check=True)
    actual=torch.load(replay,map_location='cpu');compared=compare(expected,actual)
    # Next-stage renderer is invoked on the replayed checkpoint before formal.
    subprocess.run([sys.executable,str(ROOT/'ops/render_queries.py'),'--checkpoint',str(replay),
        '--output',str(out/'query_smoke'),'--limit','3'],check=True)
    write(ROOT/'gpu_smoke_passed.json',dict(status='PASSED',config_sha256=digest(args.config),source_id=source_id(),
        data_ready_sha256=digest(ROOT/'data_ready.json'),gpu_name=torch.cuda.get_device_name(0),
        seconds_before_replay=gpu_training_seconds,
        engineering_updates=step+1,independent_replay_updates=1,formal_updates=0,
        next_state_scalar_comparisons=compared,topology_mutated=True,opacity_reset=True,error_cache_refreshed=True,
        smoke_calendar='compressed; model num_train_images gate=3; formal calendar unchanged'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['smoke','formal','cold'])
    p.add_argument('--config',default=str(ROOT/'configs/omnire_no_smpl.yaml'));p.add_argument('--output',required=True);p.add_argument('--resume')
    p.add_argument('--stop-index',type=int,help='stage boundary only; does not change native LR/calendar/budget')
    main(p.parse_args())
