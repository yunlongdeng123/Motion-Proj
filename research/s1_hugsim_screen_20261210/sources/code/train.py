"""From-scratch road prior and scheduled layer interventions; exact shared2K prefix."""
import argparse,sys,os,time,math,copy,shutil,random,hashlib,json
from pathlib import Path
import numpy as np,torch
from common import *
sys.path[:0]=[str(ROOT/'base_code'),str(ROOT/'engine')]
from omegaconf import OmegaConf
import train_pair as native
from models import RoadStatic,ResearchActors,UniqueRows
from ablation_models import ConstrainedStatic,static_geometry_loss,projection_loss,confidence_routed_rgb
from confidence import ObservationConfidence
from editable_models import BodyOccupancy,raw_of
from front3_data import CAMERAS,historical_front
from initial_static_screen import screen_initial_static
from pair_losses import base_loss,identity_loss,charbonnier,erode,backward_with_rgb_routing
from pair_render import render_pair
from pair_witness import build_witnesses
from rendering import FullRenderer
from occupancy import PreparedOccupancy
from checkpoint import save,restore
from research_evaluate import evaluate,export
from handoff import audit
from phase_barrier import phase
from utils.hybrid30k_runtime import preserve_rng
from utils.sh_utils import C0
from shadow_objectives import rgb_preservation_mask

class NativeStatic(UniqueRows,ConstrainedStatic):pass

def setup(cli,out,*,write_restore_probe=True):
    native.ROOT=ROOT;native.source_hashes=sources
    args=OmegaConf.load(ROOT/'config_C.json');args.model_path=str(out)
    if cli.method!='C20':
        args.densify_until_num_points=3000000-2048;args.dynamic_densify_until_num_points=1000000-2048
    vetted_static_only=args.get('hugsim_static_seed_only',False)
    native.ConstrainedStatic=NativeStatic if vetted_static_only or cli.method=='C20' else RoadStatic
    native.ConstrainedActors=ResearchActors
    bootstrap=None
    if vetted_static_only:
        source_path=Path(args.source_path)
        bootstrap_path=source_path.parent/'checks/hugsim_static_bootstrap.json'
        bootstrap=json.loads(bootstrap_path.read_bytes())
        initial_ply=source_path/'points3d.ply'
        if (args.initialization or args.random_init_point!=0 or bootstrap['status']!='HUGSIM_STATIC_BOOTSTRAP_VERIFIED'
                or bootstrap['installed_static_ply']!=str(initial_ply)
                or bootstrap['installed_static_ply_sha256']!=sha(initial_ply)):
            raise ValueError('Native initialization does not match the vetted HUGSIM PLY receipt')
    with phase(True,'initialize_restore'):
        scene,s,d,env,bank,sgcm=native.create(args)
        if bootstrap is not None:
            if len(s.get_xyz)!=bootstrap['static_rows'] or s.init_rejected or getattr(s,'initial_road_seed_count',0):
                raise ValueError('Native S1 initialization changed the vetted HUGSIM seed population')
            if cli.resume is None and not cli.evaluate_only:
                restored_rgb=np.rint((s._features_dc.detach().cpu().numpy().squeeze(1)*C0+.5)*255).astype(np.uint8)
                rgb_sha=hashlib.sha256(restored_rgb.tobytes()).hexdigest()
                if rgb_sha!=bootstrap['installed_rgb8_sha256']:
                    raise ValueError('Native S1 initialized SH colors differ from the vetted PLY RGB')
                atomic(out/'vetted_static_bootstrap.json',{
                    'status':'HUGSIM_STATIC_NATIVE_INITIALIZATION_VERIFIED','step':0,
                    'source_receipt_sha256':sha(bootstrap_path),'source_ply_sha256':bootstrap['installed_static_ply_sha256'],
                    'static_rows_before_optional_screen':len(s.get_xyz),'installed_rgb8_sha256':rgb_sha,
                    'source_ground_rows':bootstrap['ground_rows'],'source_background_rows':bootstrap['background_rows'],
                    'legacy_appended_road_rows':0,'native_init_body_rejections':s.init_rejected,
                })
        screen_settings=args.get('initial_static_screen')
        if screen_settings is not None and cli.resume is None and not cli.evaluate_only:
            receipt=screen_initial_static(s,bank.scale,screen_settings)
            atomic(out/'initial_static_screen.json',receipt)
        bundle=FullRenderer(scene,s,d,env,bank,args,cli.method,out,cli.shadow_geometry)
        bundle.shadow_variant=cli.shadow_objective
        if cli.phase in ['smoke','replay']:bundle.shadow_start=400
        witness={}
        if not (args.get('front3_views') and cli.evaluate_only):
            witness_args=args
            witness_source=args.get('initial_screen_witness_source_path')
            if witness_source is not None:
                witness_args=copy.deepcopy(args)
                witness_args.source_path=witness_source
            witness,wr=build_witnesses(scene,witness_args,sgcm)
            if witness_source is not None:
                witness_ply=Path(witness_source)/'points3d.ply'
                wr['source_ply']=str(witness_ply)
                wr['source_ply_sha256']=sha(witness_ply)
            atomic(out/'observed_witnesses.json',wr);torch.save(witness,out/'frozen_training_witnesses.pt')
        counters={'optimizer_updates':0,'deletion_forwards':0,'witness_updates':0,'body_updates':0,'densification_events':0,'smoke':cli.phase in ['smoke','replay']}
        origin={'mode':'from_original_initialization','seed':0,'base_train_step':0,'pretrained_C_parameters_used':False}
        first=0
        if cli.resume:
            first,counters,old_origin=restore(cli.resume,bundle,scene,sgcm,cli.shared,cli.method=='C20' and not cli.resume.endswith('last.pt') and 'formal_C/complete_010000.pt' in cli.resume)
            if cli.shared:origin={'mode':'shared_exact_from_scratch_0_to_2K','source':cli.resume,'sha256':sha(cli.resume),'shared_updates':2000,'pretrained_C_parameters_used':False}
            elif cli.method=='C20':origin={'mode':'original_C10K_to20K','source':cli.resume,'base_train_step':10000,'pretrained_C_parameters_used':True}
            else:origin=old_origin
        if cli.phase=='formal' and counters['smoke']:raise RuntimeError('Smoke state cannot seed formal training.')
        if cli.resume and write_restore_probe:
            save(out/'restore_probe_complete.pt',bundle,scene,sgcm,counters,origin)
    atomic(out/'effective_protocol.json',{'method':cli.method,'phase':cli.phase,'start_step':first,'stop_step':cli.until,'origin':origin,'protocol_sha256':sha(ROOT/'protocol.json'),'shadow_geometry':cli.shadow_geometry,'shadow_objective':cli.shadow_objective,'shadow_evidence_sha256':sha(ROOT/'evidence/shadow_evidence.json')})
    return scene,bundle,sgcm,counters,origin,first,witness

def routing_backward(loss,static_loss,env_loss,bundle,pkg):
    static_parameters=[getattr(bundle.static,k) for k in ['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']]
    if bundle.handoff is not None and bundle.handoff.mode=='split':static_parameters+=list(bundle.handoff.road.parameters())
    screen=pkg['viewspace_points'];direct=torch.autograd.grad(static_loss,static_parameters+[screen],retain_graph=True,allow_unused=True)
    ep=list(bundle.env.parameters());eg=torch.autograd.grad(env_loss,ep,retain_graph=True,allow_unused=True)
    screen.grad=None;loss.backward()
    with torch.no_grad():
        for p,g in zip(static_parameters,direct[:-1]):p.grad=g.detach().clone() if g is not None else torch.zeros_like(p)
        for p,g in zip(ep,eg):p.grad=g.detach().clone() if g is not None else torch.zeros_like(p)
        if direct[-1] is not None:screen.grad[:len(bundle.static.get_xyz)]=direct[-1][:len(bundle.static.get_xyz)]

def separation(bundle,cam,pkg):
    labels=torch.as_tensor(cam.objects,device='cuda');owner=pkg['feature'][4:];values=[]
    for j,a in enumerate(ACTORS):
        mask=labels==a
        if mask.sum()<8:continue
        values.append(-torch.log((owner[j+1][mask]+.001)/1.001).mean()+.2*owner[0][mask].mean())
    return (.03*torch.stack(values).mean() if values else owner.sum()*0)+bundle.handoff.regularizer(bundle.step,bundle.scale)

def perform_stages(bundle,step,engineering):
    h=bundle.handoff
    if h is None:return
    calendar=[200,600,1000] if engineering else [2000,5000,8000]
    for index,(when,quota) in enumerate(zip(calendar,[512,768,768])):
        if step>=when and not h.completed_stages[index]:
            with phase(True,'true_contribution_attribution'):
                with preserve_rng():
                    bundle.set_step(step);meta=audit(bundle,when,quota,engineering)
                    cam=bundle.scene.get(112)
                    with torch.no_grad():before=bundle.render(cam,aux=False)['render'].clone()
                    h.populate(meta,when,index);h.constrain(bundle.scale)
                    rows,_=h.live_parents(bundle.static);bundle.static._sgcm_clone_blocked[rows]=True
                    with torch.no_grad():after=bundle.render(cam,aux=False)['render'];error=float((after-before).abs().max())
                    assert error<1e-5,('Nonzero transfer initialization',error)
                    atomic(bundle.out/f'event_{when:06d}.json',{'stage':when,'count':len(meta['parents']),'zero_effect_max_rgb_error':error,'active_slots':int(h.active.sum())})

def persist(bundle,scene,sgcm,counters,origin,permanent=False):
    out=bundle.out;step=bundle.step
    target=out/f'complete_{step:06d}.pt' if permanent else out/f'rolling/step_{step:06d}.pt';target.parent.mkdir(exist_ok=True)
    if not target.exists():save(target,bundle,scene,sgcm,counters,origin)
    atomic(out/'last_checkpoint.json',{'step':step,'path':str(target),'sha256':sha(target)})
    # Only explicitly temporary rolling states in this attempt are rotated.
    rolling=sorted((out/'rolling').glob('step_*.pt'))
    for old in rolling[:-1]:
        old.unlink();Path(str(old)+'.json').unlink(missing_ok=True)
    return target

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['R','RB','RS','SH','C20'],required=True);ap.add_argument('--phase',choices=['warmup','formal','smoke','replay'],required=True)
    ap.add_argument('--until',type=int,required=True);ap.add_argument('--output',required=True);ap.add_argument('--resume');ap.add_argument('--shared',action='store_true');ap.add_argument('--min-seconds',type=float,default=0)
    ap.add_argument('--shadow-geometry',choices=['R','RB','RS'],default='R');ap.add_argument('--evaluate-only',action='store_true');ap.add_argument('--full-interface',action='store_true')
    ap.add_argument('--shadow-objective',choices=['legacy','domain','handoff'],default='legacy')
    ap.add_argument('--checkpoint-only',action='store_true',
                    help='save full checkpoints and skip the legacy interface exports and evaluations')
    cli=ap.parse_args()
    if cli.phase=='formal' and cli.until>10000:raise ValueError('This revision stops at10K;20K is not in the current contract.')
    if cli.method=='SH' and cli.shadow_objective=='legacy':raise ValueError('Select domain or handoff explicitly for the corrected experiment.')
    if cli.evaluate_only and cli.checkpoint_only:raise ValueError('Choose evaluation or checkpoint-only training.')
    if not torch.cuda.is_available():raise RuntimeError('Real CUDA device required; physical device numbering need not be nvidia0.')
    torch.set_num_threads(2);out=Path(cli.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'steps.jsonl').exists():raise FileExistsError('Preserve existing attempt; resume into a new attempt directory.')
    scene,b,sgcm,counters,origin,first,witness=setup(cli,out)
    args=b.args;static,dynamic,env,bank=b.static,b.dynamic,b.env,b.bank
    confidence=ObservationConfidence(scene,bank,args);occupancy=PreparedOccupancy(bank)
    engineering=cli.phase in ['smoke','replay']
    if cli.evaluate_only:
        with phase(True,'evaluation_interface'):evaluate(b,first);export(b,first,frames=None if cli.full_interface else SENTINELS)
        atomic(out/'evaluation_complete.json',{'status':'PASS_EVALUATION_AND_INTERFACE','step':first});return
    perform_stages(b,first,engineering)
    start=time.time();upper=max(cli.until,first+10000) if cli.min_seconds else cli.until;rolling=[]
    iteration_wall_total=0.
    cuda_event_total=0.
    event_start=torch.cuda.Event(enable_timing=True)
    event_end=torch.cuda.Event(enable_timing=True)
    for step in range(first+1,upper+1):
        iteration_start=time.perf_counter()
        event_start.record()
        perform_stages(b,step-1,engineering);b.set_step(step)
        static.update_learning_rate(step);dynamic.update_learning_rate(step);bank.enabled_residual=step>args.editable_freeze_pose_until
        if step%args.sh_increase_interval==0:static.oneupSHdegree();dynamic.oneupSHdegree()
        cam,shift=scene.hybrid_sampler.select(scene.getTrainCameras(),args.lambda_self_supervision,scene.time_interval);cam.raw=raw_of(cam)
        if step%args.editable_body_interval==0 and cli.method!='C20':occupancy.prepare(b,cam.raw)
        with phase(False,'optimizer_iteration'):
            p=render_pair(cam,static,dynamic,args,env,time_shift=shift,training=True) if cli.method=='C20' else b.render(cam,time_shift=shift,training=True)
            loss,rgb,result,info=base_loss(cam,p,args,step);non_rgb=info['non_rgb'];stats={}
            for model in [static,dynamic]:model.abc_step=step
            confidence.attach([static,dynamic],cam,p,step);routed,env_loss,bg=confidence_routed_rgb(p,info,args,confidence,cam)
            geo,gstats=static_geometry_loss(cam,p,static,args,bank,sgcm,confidence);proj,pstats=projection_loss(cam,static,dynamic,env,bank,args,step)
            ident,coverage=identity_loss(p,info['labels'],ACTORS);bounds,scales=dynamic.shape_regularizers()
            extra=geo+proj+args.lambda_identity*min(1.,step/args.editable_identity_ramp_end)*ident+args.editable_bounds_weight*bounds+args.editable_scale_weight*scales+args.editable_pose_weight*bank.regularization()
            loss+=extra;non_rgb+=extra;stats.update(gstats);stats.update(pstats)
            if cli.method!='C20':
                if historical_front(cam):
                    road,rstats=b.road_support.loss(b,cam,p);loss+=road;non_rgb+=road;stats.update(rstats)
                if b.handoff is not None:
                    sep=separation(b,cam,p);loss+=sep;non_rgb+=sep
            if step%args.editable_body_interval==0:
                body,ns=(BodyOccupancy(bank)(static,cam.raw,step) if cli.method=='C20' else occupancy.loss(b))
                extra_body=args.editable_body_weight*args.editable_body_interval*body;loss+=extra_body;non_rgb+=extra_body;counters['body_updates']+=1
            if historical_front(cam) and step>=args.editable_edit_start and step%args.editable_delete_interval==0:
                target=10 if (step//args.editable_delete_interval)%2==0 else 21
                deleted=(render_pair(cam,static,dynamic,args,env,time_shift=shift,training=True,delete=target,aux=False,env_rgb=p['env_rgb']) if cli.method=='C20' else b.render(cam,time_shift=shift,training=True,delete=target,aux=False,env_rgb=p['env_rgb']))
                safe=erode((info['labels']!=target).float(),3);ramp=min(1.,(step-args.editable_edit_start)/max(1,args.editable_edit_ramp_end-args.editable_edit_start));weight=args.editable_edit_weight*ramp*args.editable_delete_interval
                color_safe=safe
                if b.shadow_enabled and b.shadow_variant in ['domain','handoff']:
                    domain=b.shadow_evidence.domain(cam.raw,target,b)
                    color_safe=rgb_preservation_mask(safe,info['labels'],domain)
                    stats['target_shadow_edit_pixels']=int((safe-color_safe).sum())
                retention=charbonnier(deleted['render'],info['gt'],color_safe)+.5*charbonnier(deleted['render'],p['render'].detach(),color_safe)
                edit=weight*retention;loss+=edit;rgb+=edit;routed+=weight*(charbonnier(deleted['render'],info['gt'],color_safe*bg)+.5*charbonnier(deleted['render'],p['render'].detach(),color_safe*bg))
                counters['deletion_forwards']+=1
                if target==10 and step%args.editable_witness_interval==0 and cam.raw in witness:
                    gt,mask=[x.cuda() for x in witness[cam.raw]]
                    if b.shadow_enabled and b.shadow_variant in ['domain','handoff']:mask=mask*(~domain.bool())
                    wl=weight*.25*charbonnier(deleted['render'],gt,mask);loss+=wl;rgb+=wl;routed+=wl;counters['witness_updates']+=1
                dep=p['depth']/p['alpha'].clamp_min(1e-5);dd=deleted['depth']/deleted['alpha'].clamp_min(1e-5);valid=safe*(p['alpha'].detach()>.8)*(deleted['alpha'].detach()>.8)
                keep=weight*.1*((dd-dep.detach()).abs()*valid).sum()/valid.sum().clamp_min(1);loss+=keep;non_rgb+=keep
            if b.shadow_enabled:
                loss+=b.shadow.regularizer()
                if historical_front(cam):
                    shadow_loss,shadow_stats=b.shadow_evidence.loss(b,cam,p,shift)
                    loss+=shadow_loss;non_rgb+=shadow_loss;stats.update(shadow_stats)
            if not torch.isfinite(loss):raise FloatingPointError(('nonfinite_loss',step))
            if cli.method=='C20':backward_with_rgb_routing(loss,rgb,routed,env_loss,static,env,p,non_rgb=non_rgb)
            else:routing_backward(loss,non_rgb+routed,env_loss,b,p)
            for model in [static,dynamic]:
                for attr in ['_xyz','_opacity','_features_dc','_scaling','_rotation']:
                    g=getattr(model,attr).grad
                    if g is not None and not torch.isfinite(g).all():raise FloatingPointError(('nonfinite_gradient',step,attr))
            for module in ([b.handoff] if b.handoff else [])+([b.shadow] if b.shadow_enabled else []):
                for parameter in module.parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():raise FloatingPointError(('nonfinite_auxiliary_gradient',step))
            if step in [first+1,501,1001]:
                gradients={prefix+'.'+attr:float(getattr(model,attr).grad.norm()) if getattr(model,attr).grad is not None else None for prefix,model in [('static',static),('dynamic',dynamic)] for attr in ['_xyz','_opacity','_scaling','_features_dc']}
                log(out/'gradient_audit.jsonl',{'step':step,'gradients':gradients})
            ns,nd=len(static.get_xyz),len(dynamic.get_xyz);offset=ns+(2048 if b.handoff is not None and b.handoff.mode=='split' else 0)
            with torch.no_grad():
                a=native.densify(static,args,step,native.slice_screen(p['viewspace_points'],0,ns),p['visibility_filter'][:ns],p['radii'][:ns],scene.cameras_extent)
                c=native.densify(dynamic,args,step,native.slice_screen(p['viewspace_points'],offset,offset+nd),p['visibility_filter'][offset:offset+nd],p['radii'][offset:offset+nd],scene.cameras_extent,True)
                counters['densification_events']+=int(a)+int(c)
                static.controlled_optimizer_step();static.optimizer.zero_grad(set_to_none=True);dynamic.controlled_optimizer_step();dynamic.optimizer.zero_grad(set_to_none=True)
                env.optimizer.step();env.optimizer.zero_grad(set_to_none=True)
                if bank.enabled_residual:bank.optimizer.step()
                bank.optimizer.zero_grad(set_to_none=True);dynamic.constrain()
                if b.handoff is not None:
                    old=b.handoff.gate.clone();b.handoff.optimizer.step();b.handoff.constrain(b.scale);b.handoff.gate.copy_(torch.minimum(b.handoff.gate,old+1/800));b.handoff.optimizer.zero_grad(set_to_none=True)
                if b.shadow_enabled:b.shadow_optimizer.step();b.shadow.constrain();b.shadow_optimizer.zero_grad(set_to_none=True)
                radii=p['radii'][:ns];visible=p['visibility_filter'][:ns]
                if b.handoff is not None:
                    radii=radii.clone();visible=visible.clone();protected=b.handoff.protected_mask(static)
                    if len(protected)==len(radii):radii[protected]=0;visible[protected]=False
                sgstats=sgcm.refine(static,radii,step,visibility_filter=visible)
                if sgstats:log(out/'sgcm.jsonl',dict(step=step,**sgstats));bad=static.get_opacity[:,0]<1e-10;static.prune_points(bad) if bad.any() else None
            counters['optimizer_updates']+=1
            event_end.record()
            event_end.synchronize()
            iteration_wall=time.perf_counter()-iteration_start
            iteration_wall_total+=iteration_wall
            cuda_event_seconds=event_start.elapsed_time(event_end)/1000
            cuda_event_total+=cuda_event_seconds
            name=getattr(cam,'camera_name',CAMERAS[0])
            row={'step':step,'raw':cam.raw,'loss':float(loss.detach()),'static_points':len(static.get_xyz),'dynamic_points':len(dynamic.get_xyz),
                'camera_name':name,'observation_id':getattr(cam,'observation_id',f'{cam.raw:03d}/{name}'),
                'pose_timestamp':float(cam.timestamp),'time_shift':None if shift is None else float(shift),
                'iteration_wall_seconds':iteration_wall,'training_iteration_wall_seconds':iteration_wall_total,
                'iteration_cuda_event_seconds':cuda_event_seconds,'training_cuda_event_seconds':cuda_event_total,
                'active_transfer_slots':int(b.handoff.active.sum()) if b.handoff else 0,'shadow_active':b.shadow_enabled,
                'shadow_objective':b.shadow_variant,'shadow_strength_A9':float(b.shadow.strength[ACTORS.index(10)]),
                'shadow_strength_A20':float(b.shadow.strength[ACTORS.index(21)]),'shadow_receivers':len(b.receivers),
                'memory_peak_mib':torch.cuda.max_memory_allocated()/2**20,'memory_reserved_mib':torch.cuda.memory_reserved()/2**20,
                'wall_seconds':time.time()-start,'stats':stats}
            log(out/'steps.jsonl',row)
            if step%25==0:atomic(out/'status.json',dict(row,pid=os.getpid(),method=cli.method,phase=cli.phase,counters=counters));print('PROGRESS',json.dumps({k:v for k,v in row.items() if k!='stats'}),flush=True)
            del loss,rgb,result,info,non_rgb,routed,env_loss,extra,p
            if 'deleted' in locals():del deleted
            if step%100==0:torch.cuda.empty_cache()
        milestones=[600,611,1200] if engineering else [2000,5000,10000,20000]
        if step in milestones:
            with phase(True,'checkpoint_evaluation_export'):
                persist(b,scene,sgcm,counters,origin,True)
                if not cli.checkpoint_only:
                    evaluate(b,step,frames=[38,112,119,170] if engineering or step<10000 else None)
                    export(b,step,frames=[38,112,119,170] if engineering else (None if step in [10000,20000] else SENTINELS))
        elif step%1000==0:
            with phase(True,'rolling_checkpoint'):persist(b,scene,sgcm,counters,origin)
        elapsed=iteration_wall_total if cli.checkpoint_only else time.time()-start
        if step>=cli.until and elapsed>=cli.min_seconds:break
    with phase(True,'final_save_evaluation'):
        target=persist(b,scene,sgcm,counters,origin,True)
        if not cli.checkpoint_only:
            if not (out/f'eval/{step:06d}/metrics.json').exists():evaluate(b,step,frames=[38,112,119,170] if engineering or cli.phase=='warmup' else None)
            if not (out/f'interfaces/{step:06d}/summary.json').exists():export(b,step,frames=[38,112,119,170] if engineering or cli.phase=='warmup' else None)
    atomic(out/'finished.json',{'status':'TRAIN_CHECKPOINT_COMPLETE' if cli.checkpoint_only else 'TRAIN_EVAL_EXPORT_COMPLETE',
        'method':cli.method,'phase':cli.phase,'step':step,'wall_seconds':time.time()-start,
        'training_iteration_wall_seconds':iteration_wall_total,'training_cuda_event_seconds':cuda_event_total,
        'counters':counters,'checkpoint':str(target),'origin':origin})
    print('FINISHED',cli.method,step,flush=True)

if __name__=='__main__':main()
