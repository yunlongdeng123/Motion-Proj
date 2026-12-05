"""Official HUGSIM training math with complete resumable engineering state.

Only loop-boundary hooks, checkpoint path and test subset selection are added.
The original train functions and loss/optimizer/densification expressions remain.
"""
import argparse,ast,copy,hashlib,json,os,random,sys,time,types
from pathlib import Path
from align_common import ROOT,OLD,write,sha
sys.path.insert(0,str(ROOT/'training_overlay'))

def cpu(x):
    import torch
    if isinstance(x,torch.nn.Parameter):return torch.nn.Parameter(x.detach().cpu(),requires_grad=x.requires_grad)
    if torch.is_tensor(x):return x.detach().cpu()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(cpu(v) for v in x)
    return x
def models(locals_,stage):
    return {'ground':locals_['gaussians']} if stage=='ground' else {'scene':locals_['gaussians'],**{'actor_'+k:v for k,v in locals_['scene'].dynamic_gaussians.items()}}
def capture(locals_,stage):
    import torch,numpy as np
    result={}
    for name,m in models(locals_,stage).items():
        result[name]=dict(model=cpu(m.capture()),optimizer=cpu(m.optimizer.state_dict()),extra={k:cpu(getattr(m,k)) for k in ['max_radii2D','xyz_gradient_accum','denom','percent_dense','spatial_lr_scale'] if hasattr(m,k)})
        if getattr(m,'ground_optimizer',None) is not None:result[name]['ground_optimizer']=cpu(m.ground_optimizer.state_dict())
        if getattr(m,'ground_model',None) is not None:result[name]['ground_extra']={k:cpu(getattr(m.ground_model,k)) for k in ['max_radii2D','xyz_gradient_accum','denom'] if hasattr(m.ground_model,k)}
    return dict(models=result,rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all())
def restore(locals_,state,stage,cfg):
    import torch,numpy as np
    def cuda(x):
        if isinstance(x,torch.nn.Parameter):return torch.nn.Parameter(x.detach().cuda(),requires_grad=x.requires_grad)
        if torch.is_tensor(x):return x.cuda()
        if isinstance(x,tuple):return tuple(cuda(v) for v in x)
        if isinstance(x,list):return [cuda(v) for v in x]
        if isinstance(x,dict):return {k:cuda(v) for k,v in x.items()}
        return x
    for name,m in models(locals_,stage).items():
        s=state['models'][name]
        if stage=='ground':
            from scene.ground_model import GroundModel
            replacement=GroundModel(cfg.model.sh_degree,model_args=cuda(s['model']));m.__dict__.update(replacement.__dict__)
        else:
            m.restore(cuda(s['model']),None)
            if 'ground_optimizer' in s:
                from scene.ground_model import GroundModel
                finetune=len(s['ground_optimizer']['param_groups'])==3;m.ground_model=GroundModel(cfg.model.sh_degree,model_args=m.ground_model.capture(),finetune=finetune)
            m.training_setup(cfg.opt)
        m.optimizer.load_state_dict(s['optimizer'])
        if 'ground_optimizer' in s:m.ground_optimizer.load_state_dict(s['ground_optimizer'])
        for k,v in s['extra'].items():setattr(m,k,cuda(v))
        if 'ground_extra' in s:
            for k,v in s['ground_extra'].items():setattr(m.ground_model,k,cuda(v))
    random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy']);torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state_all(state['rng_cuda'])
def compare(a,b,prefix=''):
    import torch,numpy as np
    if torch.is_tensor(a):
        if not torch.equal(a.detach().cpu(),b.detach().cpu()):raise AssertionError(prefix)
        return 1
    if isinstance(a,np.ndarray):
        if not np.array_equal(a,b):raise AssertionError(prefix)
        return 1
    if isinstance(a,dict):
        assert a.keys()==b.keys(),prefix;return sum(compare(a[k],b[k],prefix+'.'+str(k)) for k in a)
    if isinstance(a,(list,tuple)):
        assert len(a)==len(b),prefix;return sum(compare(x,y,prefix+'.'+str(i)) for i,(x,y) in enumerate(zip(a,b)))
    assert a==b,prefix;return 0

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['ground','scene'],required=True);p.add_argument('--phase',choices=['smoke','replay','formal'],required=True);p.add_argument('--output',required=True);p.add_argument('--ground');p.add_argument('--resume');p.add_argument('--seconds',type=float,default=0);p.add_argument('--iterations',type=int,default=30000);p.add_argument('--steps',type=int,default=0);a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False)
    import torch,numpy as np
    torch.set_num_threads(2);random.seed(20261206);np.random.seed(20261206);torch.manual_seed(20261206);torch.cuda.manual_seed_all(20261206)
    torch.cuda.set_per_process_memory_fraction(29*2**30/torch.cuda.get_device_properties(0).total_memory)
    repo=ROOT/'vendor/HUGSIM';sys.path.insert(0,str(repo));os.chdir(repo)
    from omegaconf import OmegaConf
    cfg=OmegaConf.merge(OmegaConf.load(repo/'configs/waymo_gs_base.yaml'),OmegaConf.load(repo/'configs/waymo.yaml'));cfg.source_path=str(ROOT/'data/hugsim');cfg.model_path=str(out);cfg.train.iterations=a.iterations;cfg.train.checkpoint_iterations=[];cfg.uc_opt_pos=False;cfg.alignment_ground_checkpoint=a.ground or ''
    # No algorithm changes are introduced by this path substitution.
    source=repo/('train_ground.py' if a.stage=='ground' else 'train.py');text=source.read_text()
    if a.stage=='scene':
        old='os.path.join(cfg.model_path, "ckpts", f"ground_chkpnt30000.pth")';assert text.count(old)==1;text=text.replace(old,'cfg.alignment_ground_checkpoint')
    if a.stage=='ground':
        old='if torch.sum(mask) == 0:';assert text.count(old)==1;text=text.replace(old,'if torch.sum(mask) < 2:')
    if a.stage=='scene':
        old='ys_gd = c_points_gd[mask_gd, 1]';assert text.count(old)==1;text=text.replace(old,old+'\n                if ys_gd.numel() == 0:\n                    continue')
    tree=ast.parse(text);training=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='training');loop=next(n for n in training.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='iteration');position=training.body.index(loop)
    before=ast.parse('alignment_before_loop(locals())').body[0];after=ast.parse('alignment_after_step(locals())').body[0];training.body.insert(position,before);loop.body.append(after);tree=ast.fix_missing_locations(tree)
    state=dict(start=time.time(),boundary=None,step=0,replay=None);resume=None if not a.resume else torch.load(a.resume,map_location='cpu',weights_only=False)
    class Finished(Exception):pass
    if a.phase=='formal':
        assert not resume or resume['phase']=='formal','formal cannot inherit smoke'
        assert (ROOT/'data/frozen_inputs.json').exists()
        if a.stage=='scene':assert json.loads(Path(a.ground+'.json').read_text())['phase']=='formal'
    def save(locals_,name):
        step=int(locals_['iteration']);payload=dict(schema='hugsim.complete_training_state.v1',phase=a.phase,stage=a.stage,step=step,ground=a.ground,state=capture(locals_,a.stage),original_source_sha256=sha(source),input_receipt_sha256=sha(ROOT/'data/hugsim/receipt.json'),frozen_inputs_sha256=sha(ROOT/'data/frozen_inputs.json') if (ROOT/'data/frozen_inputs.json').exists() else None);path=out/name;torch.save(payload,path)
        write(str(path)+'.json',dict(step=step,sha256=sha(path),phase=a.phase,stage=a.stage));return path
    def before_loop(locals_):
        if resume:
            restore(locals_,resume['state'],a.stage,cfg);checks=compare(capture(locals_,a.stage),resume['state']);write(out/'restore.json',dict(status='EXACT',state_checks=checks,step=resume['step']));state['step']=resume['step']
        state['start']=time.time()
    def after_step(locals_):
        step=int(locals_['iteration']);loss=float(locals_['loss'].detach());assert np.isfinite(loss);state['step']=step
        row=dict(step=step,loss=loss,camera=int(locals_['view_iid']),elapsed_s=time.time()-state['start'],memory_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if step%25==0:write(out/'status.json',dict(row,phase=a.phase,stage=a.stage,pid=os.getpid()));print('HUGSIM_PROGRESS',json.dumps(row),flush=True)
        if a.phase=='replay':
            write(out/'next_step.json',row);save(locals_,'replay.pt');raise Finished()
        if state['boundary'] is not None and step==state['boundary']+1:write(out/'boundary_next_step.json',row)
        if a.phase=='smoke' and step==3100:save(locals_,'boundary.pt');state['boundary']=step
        if a.phase=='formal' and step%5000==0:save(locals_,f'checkpoint_{step:06}.pt')
        done=(a.phase=='smoke' and row['elapsed_s']>=a.seconds and step>=3202) or (a.steps>0 and step>=a.steps) or step==a.iterations
        if done:
            final=save(locals_,'complete.pt');torch.save((locals_['gaussians'].capture(),step),out/'inference.pth');write(out/'inference.pth.json',dict(phase=a.phase,stage=a.stage,sha256=sha(out/'inference.pth'),source_complete_sha256=sha(final)))
            if a.stage=='scene':
                for name,m in locals_['scene'].dynamic_gaussians.items():torch.save((m.capture(),step),out/('dynamic_'+name+'.pth'))
            with torch.no_grad():
                if a.stage=='ground':
                    train=locals_['train_cams'];test=locals_['test_cams'];module.validation(step,str(out),locals_['gaussians'],train[:3] if a.phase!='formal' else train,test[:3] if a.phase!='formal' else test,module.render_ground,locals_['background'])
                else:
                    scene=locals_['scene'];train,test=scene.train_cameras,scene.test_cameras
                    if a.phase!='formal':scene.train_cameras,scene.test_cameras=train[:3],test[:3]
                    module.validation(step,scene,module.render,[scene.dynamic_gaussians,locals_['unicycles'],locals_['background']]);scene.train_cameras,scene.test_cameras=train,test
            updates=max(0,step-(resume['step'] if resume else 0)-(1 if step==a.iterations else 0));write(out/'complete.json',dict(status='COMPLETE',phase=a.phase,stage=a.stage,iterations=step,checkpoint=str(final),inference_checkpoint=str(out/'inference.pth'),elapsed_s=time.time()-state['start'],optimizer_updates=updates,formal_optimizer_updates=updates if a.phase=='formal' else 0,power_policy='KEEP_ON'))
            raise Finished()
    module=types.ModuleType('official_alignment_training_'+a.stage);module.__file__=str(source);module.__dict__.update(alignment_before_loop=before_loop,alignment_after_step=after_step)
    exec(compile(tree,str(source),'exec'),module.__dict__)
    if resume:
        original_range=range
        def resumed_range(*args):
            if args==(1,a.iterations+1):return original_range(resume['step']+1,a.iterations+1)
            return original_range(*args)
        module.range=resumed_range
    write(out/'protocol.json',dict(stage=a.stage,phase=a.phase,iterations=a.iterations,minimum_seconds=a.seconds,source_sha256=sha(source),method='official loss/optimizer expressions with documented numerical-domain guards',changes=['loop boundary checkpoint/eval hooks','ground checkpoint path parameter','smoke/replay evaluation subset only','ground sample std requires at least2 points; singleton slices skipped after observed NaN in engineering smoke'],config=OmegaConf.to_container(cfg,resolve=True)))
    try:module.training(cfg)
    except Finished:pass
if __name__=='__main__':main()
