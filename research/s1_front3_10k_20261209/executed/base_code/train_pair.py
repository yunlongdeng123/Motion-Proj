"""Matched N0/G1 pilot. CLI phase/stop controls accounting, not LR horizon."""
import argparse,hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import torch
from torch import nn
from omegaconf import OmegaConf
from scene import Scene
from scene.gaussian_model import GaussianModel,Dynamic_GaussianModel
from scene.envlight import EnvLight
from scene.paper_sgcm import create_sgcm_controller
from scene.hybrid_sgcm_helpers import enable_lineage,validate_lineage
from utils.hybrid30k_runtime import CameraSampler,preserve_rng
from utils.loss_utils import ssim,psnr
from utils.paper_checkpoint import atomic_json,_atomic_write
from editable_models import TrackBank,WorldStatic,CanonicalActors,BodyOccupancy,ATTRS,raw_of
from front3_data import CAMERAS, add_side_cameras, observation_key
from pair_render import render_pair,independent
from pair_losses import base_loss,identity_loss,routed_rgb_losses,backward_with_rgb_routing,charbonnier,erode
from pair_witness import build_witnesses
from confidence import ObservationConfidence
from ablation_models import (ConstrainedStatic, ConstrainedActors, static_geometry_loss,
                             projection_loss, confidence_routed_rgb)

def log(path,value):
    with Path(path).open('a') as f:f.write(json.dumps(value,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for folder in ['engine','code'] for p in (ROOT/folder).rglob('*.py')}
def config_hash(args):
    d=OmegaConf.to_container(args,resolve=True);d.pop('model_path',None)
    return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
def synchronize():torch.cuda.synchronize()

def write_probe(path,step,scene,static,dynamic,env,bank):
    values={}
    for prefix,model in [('static',static),('dynamic',dynamic)]:
        for name in ATTRS+['_actor_id','_sgcm_lineage_ids','_sgcm_clone_blocked','xyz_gradient_accum','t_gradient_accum','denom']:
            x=getattr(model,name,None)
            if x is None:continue
            x=x.detach().reshape(-1);count=min(512,len(x));ids=torch.arange(count,device=x.device,dtype=torch.long)*max(0,len(x)-1)//max(1,count-1)
            values[prefix+'.'+name]=x[ids].cpu()
        for i,g in enumerate(model.optimizer.param_groups):
            for name,x in model.optimizer.state.get(g['params'][0],{}).items():
                if not torch.is_tensor(x):continue
                x=x.detach().reshape(-1);count=min(512,len(x));ids=torch.arange(count,device=x.device,dtype=torch.long)*max(0,len(x)-1)//max(1,count-1)
                values[prefix+'.Adam.'+g['name']+'.'+name]=x[ids].cpu()
    values['environment']=env.base.detach().reshape(-1)[::100003].cpu()
    if bank:
        values['poses']=bank.residual.detach().cpu()
        for name,x in bank.optimizer.state.get(bank.residual,{}).items():
            if torch.is_tensor(x):values['pose.Adam.'+name]=x.detach().cpu()
    for prefix,model in [('static',static),('dynamic',dynamic)]:
        for name in ['abc_confidence','abc_birth']:
            tensor=getattr(model,name).detach()
            count=min(512,len(tensor));indices=torch.arange(count,device=tensor.device)*max(0,len(tensor)-1)//max(1,count-1)
            values[prefix+'.'+name]=tensor[indices].cpu()
    torch.save({'step':step,'values':values,'sampler':scene.hybrid_sampler.capture(),
        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},path)

def create(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    bank=TrackBank(args) if args.editable_arm=='G1' else None
    static=ConstrainedStatic(args,bank) if bank else GaussianModel(args)
    dynamic=ConstrainedActors(args,bank) if bank else Dynamic_GaussianModel(args)
    Path(args.model_path).mkdir(parents=True,exist_ok=True)
    scene=Scene(args,static,dynamic,shuffle=False)
    counts=[]
    from plyfile import PlyData
    for p in sorted(Path(args.source_path).glob('points3d_dynamic_*.ply')):
        counts.append((int(p.stem.rsplit('_',1)[1]),len(PlyData.read(str(p))['vertex'].data)))
    assert [a for a,n in counts]==list(args.dynamic_actor_ids)
    dynamic._actor_id=torch.cat([torch.full((n,),a,device='cuda',dtype=torch.long) for a,n in counts])
    assert len(dynamic._actor_id)==len(dynamic.get_xyz)
    if bank:
        assert np.allclose(bank.transform,np.loadtxt(Path(args.source_path)/'transform_matrix.txt'),atol=1e-7)
        dynamic.canonicalize()
    static.training_setup(args);dynamic.training_setup(args)
    enable_lineage(dynamic)
    for model in [static,dynamic]:model.initialize_local_state(args)
    env=EnvLight(args.env_map_res).cuda();env.training_setup(args)
    if args.get('front3_views'):
        add_side_cameras(scene,args,bank.transform)
    scene.hybrid_sampler=CameraSampler(args.seed,scene.getTrainCameras())
    sgcm=create_sgcm_controller(args.source_path,args,training_views=scene.getTrainCameras(),gaussians=static)
    train_views=sorted(observation_key(c) for c in scene.getTrainCameras())
    test_views=sorted(observation_key(c) for c in scene.getTestCameras(scale=4))
    camera_names=CAMERAS if args.get('front3_views') else CAMERAS[:1]
    train=[r for r in range(199) if r%5!=4];test=[r for r in range(199) if r%5==4]
    assert train_views==sorted((r,c) for r in train for c in camera_names)
    assert test_views==sorted((r,c) for r in test for c in camera_names)
    assert all((c.image_width,c.image_height)==(480,320) for c in scene.getTrainCameras())
    audit={'train_count':len(train),'validation_count':len(test),'train_raws':train,'validation_raws':test,
        'train_views':len(train_views),'validation_views':len(test_views),'camera_names':list(camera_names),
        'static_initial_points':len(static.get_xyz),'dynamic_initial_points':len(dynamic.get_xyz),
        'actor_seed_counts':dict(counts),'lr_horizon':args.position_lr_max_steps,
        'static_xyz_lr_step10000':float(static.xyz_scheduler_args(10000)),
        'dynamic_xyz_lr_step10000':float(dynamic.xyz_scheduler_args(10000)),
        'identity_feature_layout':{'duration':[0,1],'velocity':[1,4],'static_owner':[4,5],'actors':[5,5+len(counts)]},
        'static_initial_body_exclusions':static.init_rejected if bank else 0}
    atomic_json(Path(args.model_path)/'loaded_protocol.json',audit)
    print('LOADED_PROTOCOL '+json.dumps(audit),flush=True)
    return scene,static,dynamic,env,bank,sgcm

def move_component(value):
    values=list(value)
    for i in range(1,14):
        if torch.is_tensor(values[i]):values[i]=nn.Parameter(values[i].cuda()) if i<=9 else values[i].cuda()
    if len(values)>18 and torch.is_tensor(values[18]):values[18]=values[18].cuda()
    return tuple(values)

def save(path,iteration,scene,static,dynamic,env,bank,sgcm,args,counters):
    synchronize()
    if Path(path).exists():raise FileExistsError(path)
    state={'schema':'editable_pair.complete.v1','step':iteration,'config':OmegaConf.to_container(args,resolve=True),
        'config_sha256':config_hash(args),'source_sha256':source_hashes(),
        'static':static.capture(),'dynamic':dynamic.capture(),'environment':env.capture(),
        'sampler':scene.hybrid_sampler.capture(),'scale_index':scene.scale_index,
        'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_cpu':torch.get_rng_state(),
        'rng_cuda':torch.cuda.get_rng_state_all(),
        'static_runtime':{'no_time_split':static.no_time_split,'t_grad':static.t_grad},
        'dynamic_runtime':{'no_time_split':dynamic.no_time_split,'t_grad':dynamic.t_grad},
        'sgcm':{'model_scale':sgcm.model_scale,'plane_model':sgcm.plane_model,
            'model_to_anchor':sgcm.model_to_anchor,'regions_anchor':sgcm.regions_anchor,'metadata':sgcm.metadata},
        'bank':bank.state_dict() if bank else None,'pose_optimizer':bank.optimizer.state_dict() if bank else None,
        'birth_rejected':static.birth_rejected if bank else 0,'counters':counters,
        'ablation_state':{'static':static.local_state(),'dynamic':dynamic.local_state()}}
    _atomic_write(path,lambda f:torch.save(state,f))
    atomic_json(str(path)+'.receipt.json',{'step':iteration,'bytes':Path(path).stat().st_size,'sha256':sha(path),
        'config_sha256':state['config_sha256'],'complete':['models','Adam','poses','RNG','sampler','densification','lineage','SGCM','counters']})
    print('CHECKPOINT '+str(path),flush=True)

def restore(path,scene,static,dynamic,env,bank,sgcm,args):
    d=torch.load(path,map_location='cpu',weights_only=False)
    assert d['schema']=='editable_pair.complete.v1' and d['config_sha256']==config_hash(args)
    assert d['source_sha256']==source_hashes(),'Training code changed across resume'
    static.restore(move_component(d['static']),args);dynamic.restore(move_component(d['dynamic']),args)
    ev=list(d['environment']);ev[0]=nn.Parameter(ev[0].cuda());env.restore(tuple(ev),args)
    for model,name in [(static,'static_runtime'),(dynamic,'dynamic_runtime')]:
        for k,v in d[name].items():setattr(model,k,v)
        validate_lineage(model)
    if bank:
        bank.load_state_dict(d['bank']);bank.optimizer.load_state_dict(d['pose_optimizer']);static.birth_rejected=d['birth_rejected']
        bank.enabled_residual=d['step']>args.editable_freeze_pose_until
    for k,v in d['sgcm'].items():setattr(sgcm,k,v)
    static.restore_local_state(d['ablation_state']['static'],args,d['step'])
    dynamic.restore_local_state(d['ablation_state']['dynamic'],args,d['step'])
    scene.hybrid_sampler.restore(d['sampler']);scene.scale_index=d['scale_index']
    random.setstate(d['rng_python']);np.random.set_state(d['rng_numpy']);torch.set_rng_state(d['rng_cpu']);torch.cuda.set_rng_state_all(d['rng_cuda'])
    assert scene.hybrid_sampler.steps==d['step']
    print('RESTORED_COMPLETE_STATE '+str(d['step']),flush=True)
    return d['step'],d['counters']

def densify(model,args,step,screen,visible,radii,extent,dynamic=False):
    until=args.dynamic_densify_until_iter if dynamic else args.densify_until_iter
    cap=args.dynamic_densify_until_num_points if dynamic else args.densify_until_num_points
    changed=False
    if step<until and len(model.get_xyz)<cap:
        model.max_radii2D[visible]=torch.maximum(model.max_radii2D[visible],radii[visible])
        model.add_densification_stats(screen,visible)
        if step>args.densify_from_iter and step%args.densification_interval==0:
            threshold=args.densify_grad_threshold*(.5 if dynamic else 1.)
            size=args.size_threshold//args.resolution_scales[0] if step>args.opacity_reset_interval and args.prune_big_point>0 else None
            before=len(model.get_xyz)
            model.densify_and_prune(threshold,args.thresh_opa_prune,extent,size,args.densify_grad_t_threshold)
            # The native threshold check can overshoot the cap in one event.
            # Enforce the same declared total budget in both arms.
            if len(model.get_xyz)>cap:
                grad_score=model.get_opacity.detach().squeeze(-1)
                reject=torch.zeros(len(model.get_xyz),device='cuda',dtype=torch.bool)
                reject[grad_score.argsort(stable=True)[:len(model.get_xyz)-cap]]=True;model.prune_points(reject)
            changed=True
            print('TOPOLOGY '+json.dumps({'step':step,'branch':'dynamic' if dynamic else 'static','before':before,'after':len(model.get_xyz)}),flush=True)
    if not dynamic and step<args.densify_until_iter and step%args.opacity_reset_interval==0:model.reset_opacity()
    return changed

def slice_screen(screen,start,end):
    x=screen[start:end];x.grad=screen.grad[start:end];return x

@torch.no_grad()
def evaluate(scene,static,dynamic,env,args,step,full=False):
    from lpipsPyTorch.modules.lpips import LPIPS
    from PIL import Image
    out=Path(args.model_path)/f'eval/{step:06d}';out.mkdir(parents=True,exist_ok=True)
    groups={'validation':scene.getTestCameras(scale=4)}
    if full:groups['train']=scene.getTrainCameras()
    result={};sentinels={0,60,87,119,134,163,198}
    with preserve_rng():
        lp=LPIPS(net_type='alex',version='0.1').cuda().eval()
        for name,cams in groups.items():
            rows=[]
            for cam in sorted(cams,key=lambda c:c.timestamp):
                p=render_pair(cam,static,dynamic,args,env,aux=False);gt=cam.original_image.cuda();image=p['render'].clamp(0,1)
                owner=p['feature'][4:];labels=torch.as_tensor(cam.objects,device='cuda').reshape(1,320,480)
                row={'raw':raw_of(cam),'psnr':float(psnr(image,gt)),'ssim':float(ssim(image,gt)),
                    'lpips':float(lp(image[None]*2-1,gt[None]*2-1).mean()),'actors':{}}
                for j,a in enumerate(args.dynamic_actor_ids):
                    core=erode((labels==a).float(),2).bool()
                    if core.sum()<8:continue
                    residual=image-gt;mse=residual.square().expand_as(image)[:,core[0]].mean()
                    row['actors'][str(a)]={'pixels':int(core.sum()),'psnr':float(-10*torch.log10(mse.clamp_min(1e-12))),
                        'own_visible_weight':float(owner[j+1:j+2][core].mean()),
                        'static_visible_weight':float(owner[:1][core].mean()),
                        'other_vehicle_visible_weight':float((owner[1:].sum(0,keepdim=True)-owner[j+1:j+2])[core].mean())}
                rows.append(row)
                if raw_of(cam) in sentinels:
                    Image.fromarray((image.permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)).save(out/f'raw{raw_of(cam):03d}_joint.png')
                    for own,label in [(0,'static'),(10,'a9'),(21,'a20'),(-1,'others')]:
                        layer=independent(cam,static,dynamic,args,env,own)
                        rgb=layer['display'].clamp(0,1).permute(1,2,0).cpu().numpy()
                        Image.fromarray((rgb*255).round().astype(np.uint8)).save(out/f'raw{raw_of(cam):03d}_{label}.png')
            result[name]={'count':len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in ['psnr','ssim','lpips']},'frames':rows}
    atomic_json(out/'metrics.json',result)
    del lp;torch.cuda.empty_cache()
    print('EVALUATION '+json.dumps({k:{a:b for a,b in v.items() if a!='frames'} for k,v in result.items()}),flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['N0','G1'],required=True)
    parser.add_argument('--variant',choices=['A','B','C'],required=True)
    parser.add_argument('--phase',required=True);parser.add_argument('--until',type=int,default=10000)
    parser.add_argument('--resume');parser.add_argument('--save-at',default='5000,10000');parser.add_argument('--eval-at',default='5000,10000')
    parser.add_argument('--evaluate-only',action='store_true');parser.add_argument('--replay-probe',action='store_true')
    parser.add_argument('--min-seconds',type=float,default=0)
    cli=parser.parse_args();args=OmegaConf.load(ROOT/f'config_{cli.variant}.json')
    args.model_path=str(ROOT/f'{cli.phase}_{cli.variant}')
    out=Path(args.model_path);out.mkdir(exist_ok=True)
    if not cli.resume and (out/'steps.jsonl').exists():raise FileExistsError('Refusing to restart into previous training output')
    atomic_json(out/'effective_config.json',OmegaConf.to_container(args,resolve=True))
    scene,static,dynamic,env,bank,sgcm=create(args)
    confidence=ObservationConfidence(scene,bank,args) if args.ablation_spatial else None
    if cli.phase!='formal':
        from preflight_checks import rgb_route_check
        from ablation_preflight import check_update_control,check_soft_rgb_mask
        atomic_json(out/'local_update_self_test.json',check_update_control(args))
        if confidence:atomic_json(out/'soft_rgb_mask_self_test.json',check_soft_rgb_mask(scene,confidence))
        check=rgb_route_check(scene,static,dynamic,env,bank,args)
        atomic_json(out/'rgb_route_self_test.json',check)
        print('RGB_ROUTE_SELF_TEST '+json.dumps(check),flush=True)
    witness,wr=build_witnesses(scene,args,sgcm);atomic_json(out/'observed_witnesses.json',wr)
    torch.save(witness,out/'frozen_training_witnesses.pt')
    occupancy=BodyOccupancy(bank) if bank else None
    first=0;counters={'optimizer_updates':0,'deletion_forwards':0,'witness_updates':0,'body_updates':0,'densification_events':0,'smoke':cli.phase!='formal'}
    if cli.resume:
        first,counters=restore(cli.resume,scene,static,dynamic,env,bank,sgcm,args)
        if cli.phase=='formal' and counters['smoke']:raise ValueError('Formal training must start from initialization, never smoke checkpoints')
        write_probe(out/f'restored_{first:06d}.pt',first,scene,static,dynamic,env,bank)
    if cli.evaluate_only:
        evaluate(scene,static,dynamic,env,args,first,True);return
    save_at=set(map(int,cli.save_at.split(',')));eval_at=set(map(int,cli.eval_at.split(',')))
    start=time.time();last_progress=time.time();last_save=first
    final_step=first
    upper=max(cli.until,10000) if cli.min_seconds else cli.until
    for step in range(first+1,upper+1):
        static.update_learning_rate(step);dynamic.update_learning_rate(step)
        if bank:bank.enabled_residual=step>args.editable_freeze_pose_until
        if step%args.sh_increase_interval==0:static.oneupSHdegree();dynamic.oneupSHdegree()
        cam,time_shift=scene.hybrid_sampler.select(scene.getTrainCameras(),args.lambda_self_supervision,scene.time_interval)
        p=render_pair(cam,static,dynamic,args,env,time_shift=time_shift,training=True)
        loss,rgb,result,info=base_loss(cam,p,args,step)
        non_rgb=info['non_rgb']
        extras={};routed=env_loss=None
        for model in [static,dynamic]:model.abc_step=step
        if confidence:confidence.attach([static,dynamic],cam,p,step)
        if bank:
            if confidence:routed,env_loss,bg=confidence_routed_rgb(p,info,args,confidence,cam)
            else:routed,env_loss,bg=routed_rgb_losses(p,info,args)
            geometry,gstats=static_geometry_loss(cam,p,static,args,bank,sgcm,confidence)
            projection,pstats=projection_loss(cam,static,dynamic,env,bank,args,step)
            loss=loss+geometry+projection;non_rgb=non_rgb+geometry+projection
            extras.update(gstats);extras.update(pstats)
            ident,coverage=identity_loss(p,info['labels'],args.dynamic_actor_ids)
            iw=args.lambda_identity*min(1.,step/args.editable_identity_ramp_end)
            loss=loss+iw*ident;non_rgb=non_rgb+iw*ident;extras.update(identity=float(ident.detach()),identity_weight=iw,coverage=coverage)
            bounds,scales=dynamic.shape_regularizers()
            loss=loss+args.editable_bounds_weight*bounds+args.editable_scale_weight*scales+args.editable_pose_weight*bank.regularization()
            non_rgb=non_rgb+args.editable_bounds_weight*bounds+args.editable_scale_weight*scales+args.editable_pose_weight*bank.regularization()
            extras.update(bounds=float(bounds.detach()),scale=float(scales.detach()))
            if step%args.editable_body_interval==0:
                body,ns=occupancy(static,raw_of(cam),step)
                loss=loss+args.editable_body_weight*args.editable_body_interval*body
                non_rgb=non_rgb+args.editable_body_weight*args.editable_body_interval*body
                counters['body_updates']+=1;extras.update(body_occupancy=float(body.detach()),body_samples=ns)
            if step>=args.editable_edit_start and step%args.editable_delete_interval==0:
                target=10 if (step//args.editable_delete_interval)%2==0 else 21
                deleted=render_pair(cam,static,dynamic,args,env,time_shift=time_shift,training=True,delete=target,aux=False,env_rgb=p['env_rgb'])
                safe=erode((info['labels']!=target).float(),3)
                ramp=min(1.,(step-args.editable_edit_start)/max(1,args.editable_edit_ramp_end-args.editable_edit_start))
                ew=args.editable_edit_weight*ramp*args.editable_delete_interval
                retention=charbonnier(deleted['render'],info['gt'],safe)+.5*charbonnier(deleted['render'],p['render'].detach(),safe)
                edit_rgb=ew*retention;loss=loss+edit_rgb;rgb=rgb+edit_rgb
                routed=routed+ew*(charbonnier(deleted['render'],info['gt'],safe*bg)+.5*charbonnier(deleted['render'],p['render'].detach(),safe*bg))
                counters['deletion_forwards']+=1;extras.update(edit_retention=float(retention.detach()),delete_actor=target,edit_weight=ew)
                # Witness domain is a separately frozen, genuinely observed road domain.
                if target==10 and step%args.editable_witness_interval==0 and raw_of(cam) in witness:
                    wgt,wm=[x.cuda() for x in witness[raw_of(cam)]]
                    wl=charbonnier(deleted['render'],wgt,wm)
                    loss=loss+ew*.25*wl;rgb=rgb+ew*.25*wl;routed=routed+ew*.25*wl
                    counters['witness_updates']+=1;extras['observed_witness_loss']=float(wl.detach())
                # Retained reliable depth is preserved independently of RGB routing.
                keep_depth=p['depth']/p['alpha'].clamp_min(1e-5)
                delete_depth=deleted['depth']/deleted['alpha'].clamp_min(1e-5)
                valid=safe*(p['alpha'].detach()>.8)*(deleted['alpha'].detach()>.8)
                depth_keep=((delete_depth-keep_depth.detach()).abs()*valid).sum()/valid.sum().clamp_min(1)
                loss=loss+ew*.1*depth_keep;extras['retained_depth_loss_model']=float(depth_keep.detach())
                non_rgb=non_rgb+ew*.1*depth_keep
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at {step}')
        if bank:extras.update(backward_with_rgb_routing(loss,rgb,routed,env_loss,static,env,p,non_rgb=non_rgb))
        else:loss.backward()
        if step in args.editable_gradient_audit_steps:
            gradients={}
            for prefix,model in [('static',static),('dynamic',dynamic)]:
                for attr in ['_xyz','_opacity','_features_dc','_scaling','_rotation']:
                    g=getattr(model,attr).grad
                    if g is None or not torch.isfinite(g).all():raise FloatingPointError(f'Missing/nonfinite {prefix}.{attr} gradient')
                    gradients[prefix+attr]={'l2':float(g.norm()),'max':float(g.abs().max())}
            if bank:gradients['pose']={'l2':float(bank.residual.grad.norm()) if bank.residual.grad is not None else 0.,'enabled':bank.enabled_residual}
            log(out/'gradient_audit.jsonl',{'step':step,'gradients':gradients,'extras':extras})
        ns=len(static.get_xyz);nd=len(dynamic.get_xyz)
        with torch.no_grad():
            # Match native optimizer/topology ordering, including densification's
            # optimizer-aware replacement of parameter tensors.
            if not bank and step>args.densify_until_iter*args.time_split_frac:static.no_time_split=False
            a=densify(static,args,step,slice_screen(p['viewspace_points'],0,ns),p['visibility_filter'][:ns],p['radii'][:ns],scene.cameras_extent)
            b=densify(dynamic,args,step,slice_screen(p['viewspace_points'],ns,ns+nd),p['visibility_filter'][ns:],p['radii'][ns:],scene.cameras_extent,True)
            counters['densification_events']+=int(a)+int(b)
            static_step=static.controlled_optimizer_step();static.optimizer.zero_grad(set_to_none=True)
            dynamic_step=dynamic.controlled_optimizer_step();dynamic.optimizer.zero_grad(set_to_none=True)
            extras['static_update_control']=static_step;extras['dynamic_update_control']=dynamic_step
            env.optimizer.step();env.optimizer.zero_grad(set_to_none=True)
            if bank:
                if bank.enabled_residual:bank.optimizer.step()
                bank.optimizer.zero_grad(set_to_none=True);dynamic.constrain()
            stats=sgcm.refine(static,p['radii'][:ns],step,visibility_filter=p['visibility_filter'][:ns])
            if stats:
                log(out/'sgcm.jsonl',dict(step=step,**stats))
                # A rejected SGCM birth is removed before any render can use it.
                bad=static.get_opacity[:,0]<1e-10
                if bank and bad.any():static.prune_points(bad)
        counters['optimizer_updates']+=1
        row={'step':step,'raw':raw_of(cam),'time_shift':time_shift,'loss':float(loss.detach()),
            'losses':result.log_values(),'extras':extras,'static_points':len(static.get_xyz),'dynamic_points':len(dynamic.get_xyz),
            'lr_static_xyz':float(static.xyz_scheduler_args(step)),'lr_dynamic_xyz':float(dynamic.xyz_scheduler_args(step)),
            'memory_allocated_mb':torch.cuda.memory_allocated()/2**20,'memory_reserved_mb':torch.cuda.memory_reserved()/2**20,
            'memory_peak_mb':torch.cuda.max_memory_allocated()/2**20,'wall_seconds':time.time()-start}
        log(out/'steps.jsonl',row)
        if step%25==0 or time.time()-last_progress>30:
            atomic_json(out/'status.json',dict(row,counters=counters,pid=os.getpid(),phase=cli.phase,arm=cli.arm))
            print('PROGRESS '+json.dumps({k:row[k] for k in ['step','raw','loss','static_points','dynamic_points','memory_peak_mb','wall_seconds']}),flush=True)
            last_progress=time.time()
        if step in eval_at:
            evaluate(scene,static,dynamic,env,args,step,full=step in [2000,5000,10000])
            if cli.phase=='formal' and step in [2000,5000,10000]:
                from pair_export import export_all
                if step==2000:
                    train_method=scene.getTrainCameras;test_method=scene.getTestCameras
                    selected={38,119,134,170}
                    scene.getTrainCameras=lambda:[c for c in train_method() if raw_of(c) in selected]
                    scene.getTestCameras=lambda scale=4:[c for c in test_method(scale) if raw_of(c) in selected]
                    try:export_all(scene,static,dynamic,env,bank,args,step,witness)
                    finally:scene.getTrainCameras=train_method;scene.getTestCameras=test_method
                else:export_all(scene,static,dynamic,env,bank,args,step,witness)
        if step in [600,611]:write_probe(out/f'probe_{step:06d}.pt',step,scene,static,dynamic,env,bank)
        if step in save_at:
            save(out/f'complete_{step:06d}.pt',step,scene,static,dynamic,env,bank,sgcm,args,counters);last_save=step
        # Release all graph references before the next iteration allocates them.
        del p,loss,rgb,result,info,non_rgb
        if bank:
            del routed,env_loss
            if 'deleted' in locals():del deleted
        if step%100==0:torch.cuda.empty_cache()
        final_step=step
        if step>=cli.until and time.time()-start>=cli.min_seconds:break
    if cli.min_seconds and final_step not in eval_at:evaluate(scene,static,dynamic,env,args,final_step)
    if final_step!=last_save and not cli.replay_probe:
        save(out/f'complete_{final_step:06d}.pt',final_step,scene,static,dynamic,env,bank,sgcm,args,counters);last_save=final_step
    atomic_json(out/'finished.json',{'step':final_step,'pid':os.getpid(),'counters':counters,'wall_seconds':time.time()-start,'last_saved_step':last_save})
    print('FINISHED '+str(final_step),flush=True)

if __name__=='__main__':main()
