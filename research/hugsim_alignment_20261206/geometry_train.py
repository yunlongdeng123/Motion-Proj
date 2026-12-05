"""Staged road2K/actors2K/joint1K from the original undiffused S1, complete restore."""
import argparse,json,os,random,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from scipy.spatial import cKDTree
from align_common import ROOT,MV,write,sha
from geometry_model import GeometryModel

class Data:
    def __init__(self):
        self.views=json.loads((ROOT/'data/geometry/views.json').read_text());self.train=[v for v in self.views if v['train']];self.crops=[v for v in json.loads((ROOT/'data/geometry/crops.json').read_text()) if v['train']];self.rng=np.random.default_rng(20261206);self.draws=0;self.cache={}
    def next(self,phase):
        usecrop=phase=='actors' or (phase=='joint' and self.draws%2==1);self.draws+=1
        if usecrop:
            # A9 receives60% of actor samples; remaining supported near actors share40%.
            aid=int(self.rng.choice([10,21,4,8],p=[.6,.2,.1,.1]));candidates=[v for v in self.crops if v['actor_id']==aid];v=candidates[int(self.rng.integers(len(candidates)))];return v,True
        candidates=[v for v in self.train if v['camera']==['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'][self.draws%3]];return candidates[int(self.rng.integers(len(candidates)))],False
    def get(self,v,crop,r):
        key=(v['raw'],v['camera'],v.get('actor_id'));cam=r.camera(v['raw'],np.array(v['K']),np.array(v.get('T_source_world_from_camera',v['T_world_from_camera'])),v['W'],v['H'],v['model_timestamp'])
        if key not in self.cache:
            path=ROOT/v['image'] if crop else MV/v['image'];rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB).transpose(2,0,1).astype('float32')/255
            if crop:depth=np.zeros(rgb.shape[1:],'float32');valid=np.ones_like(depth,bool);road=np.zeros_like(valid)
            else:
                depth=np.load(ROOT/'data/geometry/depth'/f'{v["raw"]:03}_{v["camera"]}.npz')['depth'];valid=cv2.imread(str(MV/'data'/f'{v["camera"]}_valid.png'),0)>0;semantic=np.load(ROOT/'data/hugsim/semantics'/v['camera']/f'{v["raw"]:06}.npy');road=(semantic==0)&(depth>.2)&(depth<30)&valid
            self.cache[key]=(rgb,valid,depth,road)
        return cam,[torch.tensor(x,device='cuda') for x in self.cache[key]]

def save(path,m,data,phase,step,formal):
    state=dict(schema='S1.local_geometry.complete.v1',phase=phase,step=step,formal=formal,parent_sha256=m.r.checkpoint_sha256,model=m.payload(),sampler=data.rng.bit_generator.state,draws=data.draws,rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),input_sha256=sha(ROOT/'data/geometry/receipt.json'),split_sha256=sha(ROOT/'data/geometry/split.json'))
    torch.save(state,path);write(str(path)+'.json',dict(phase=phase,step=step,formal=formal,sha256=sha(path),parent_sha256=state['parent_sha256']));return state
def load(path,m,data,reset_stage=False):
    state=torch.load(path,map_location='cpu',weights_only=False);m.load_payload(state['model']);data.rng.bit_generator.state=state['sampler'];data.draws=state['draws'];random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy']);torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state_all(state['rng_cuda']);m.r.bundle.step=10000+state['step'];return state
def train_step(m,data,phase):
    from utils.loss_utils import ssim
    v,crop=data.next(phase);cam,(gt,valid,depth,road)=data.get(v,crop,m.r);p=m.r.bundle.render(cam,aux=False);mask=valid[None];rgb=p['render'];photo=(torch.sqrt((rgb-gt).square()+1e-6)*mask).sum()/(3*mask.sum()).clamp_min(1);structure=1-ssim(rgb*mask,gt*mask);pred=p['depth'][0]/p['alpha'][0].clamp_min(1e-6)/m.scale
    geom=(pred[road]-depth[road]).abs().clamp_max(5).mean() if road.any() else photo*0;coverage=(1-p['alpha'][0][road]).clamp_min(0).mean() if road.any() else photo*0
    contribution=photo*0
    if phase in ['road','joint'] and road.any() and data.draws%5==0:
        mass=m.good_road_mass(cam);contribution=(.9-mass[road]/p['alpha'][0][road].detach().clamp_min(1e-6)).clamp_min(0).mean()
    loss=.8*photo+.2*structure+.1*geom+.05*coverage+.1*contribution+m.regularizer()
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite geometry loss')
    loss.backward()
    for param in m.parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():raise FloatingPointError('nonfinite geometry gradient')
    row=dict(raw=v['raw'],camera=v['camera'],crop=crop,actor_id=v.get('actor_id'),loss=float(loss.detach()),photo=float(photo.detach()),structure=float(structure.detach()),depth_m=float(geom.detach()),coverage=float(coverage.detach()),road_mass_deficit=float(contribution.detach()),memory_peak_mib=torch.cuda.max_memory_allocated()/2**20);m.step();return row

def evaluate(m,out,quick=False):
    out.mkdir(parents=True,exist_ok=False);rows=[];split=json.loads((ROOT/'data/geometry/split.json').read_text());raws=([4,39,119] if quick else split['regression_raw']+split['incremental_holdout_raw']);views=[v for v in json.loads((ROOT/'data/geometry/views.json').read_text()) if v['raw'] in raws];data=Data();b=m.r.bundle
    from PIL import Image
    for v in views:
        cam,(gt,valid,depth,road)=data.get(v,False,m.r)
        with torch.no_grad():
            p=b.render(cam,aux=False);rgb=p['render'].clamp(0,1);mse=(rgb[:,valid]-gt[:,valid]).square().mean();psnr=-10*torch.log10(mse.clamp_min(1e-12));pred=p['depth'][0]/p['alpha'][0].clamp_min(1e-6)/m.scale;errors=(pred[road]-depth[road]).abs();coverage=float((p['alpha'][0][road]>=.95).float().mean()) if road.any() else None
            labels=cv2.imread(str(MV/'data/masks'/f'{v["raw"]:03}_{v["camera"]}.png'),0);outside=torch.tensor(labels==0,device='cuda')&valid;outmse=(rgb[:,outside]-gt[:,outside]).square().mean()
            row=dict(raw=v['raw'],camera=v['camera'],psnr=float(psnr),outside_psnr=float(-10*torch.log10(outmse.clamp_min(1e-12))),road_depth_median_m=None if not errors.numel() else float(errors.median()),road_depth_p90_m=None if not errors.numel() else float(torch.quantile(errors,.9)),road_coverage_ratio=coverage,incremental_holdout=v['raw'] in split['incremental_holdout_raw']);rows.append(row)
            Image.fromarray(np.rint(rgb.permute(1,2,0).cpu().numpy()*255).astype('uint8')).save(out/f'{v["raw"]:03}_{v["camera"]}.png')
    write(out/'metrics.json',dict(rows=rows,scope='actual original RGB and held-out measured depth; per-camera and per-time cohorts separate'));return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['road','actors','joint'],required=True);p.add_argument('--phase',choices=['smoke','replay','formal'],required=True);p.add_argument('--output',required=True);p.add_argument('--parent');p.add_argument('--resume');p.add_argument('--steps',type=int,default=2000);p.add_argument('--seconds',type=float,default=0);a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(27*2**30/torch.cuda.get_device_properties(0).total_memory)
    sys.path.insert(0,str(MV/'code'));from runtime import Runtime
    r=Runtime(out/'runtime');init=None
    if a.parent or a.resume:
        init=torch.load(a.resume or a.parent,map_location='cpu',weights_only=False);assert init['input_sha256']==sha(ROOT/'data/geometry/receipt.json');assert init['split_sha256']==sha(ROOT/'data/geometry/split.json');assert init['parent_sha256']==r.checkpoint_sha256
        if a.phase=='formal':assert init['formal'],'formal fitting cannot inherit a smoke checkpoint'
    m=GeometryModel(r,state=None if init is None else init['model']);m.bind();data=Data();step=0
    if a.parent:load(a.parent,m,data);m.set_phase(a.stage)
    elif a.resume:
        state=load(a.resume,m,data);m.set_phase(a.stage);step=state['step']
        from train_hugsim import compare
        checks=compare(m.payload(),state['model']);checks+=compare(data.rng.bit_generator.state,state['sampler']);checks+=compare(random.getstate(),state['rng_python']);checks+=compare(np.random.get_state(),state['rng_numpy']);checks+=compare(torch.get_rng_state(),state['rng_cpu']);checks+=compare(torch.cuda.get_rng_state_all(),state['rng_cuda']);assert data.draws==state['draws'];write(out/'exact_restore.json',dict(status='EXACT',state_checks=checks,stage=a.stage,step=step,sampler_and_rng=True))
    else:m.set_phase(a.stage)
    write(out/'protocol.json',dict(stage=a.stage,phase=a.phase,formal_budget=a.steps,parent_original_S1=r.checkpoint_sha256,diffusion_supervision_count=0,train_times=140,regression_times=39,incremental_holdout_times=20,geometry_trainable=['local centres','anisotropic scales','rotations','opacity','local appearance'],trajectory_trainable=False,loss_weights=dict(photo=.8,structure=.2,depth=.1,coverage=.05),split_parent_count=len(m.split_parents),split_children=4*len(m.split_parents),measured_surface_seeds=m.seed_count,optimizer_topology='fixed pre-training split children; parent Adam retained, new children Adam zero initialized; logical pruning preserves storage',minimum_smoke_seconds=a.seconds))
    start=time.time()
    while True:
        row=train_step(m,data,a.stage);step+=1;r.bundle.step=10000+step;row.update(step=step,elapsed_s=time.time()-start)
        with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if a.phase=='replay':write(out/'next_step.json',row);save(out/'replay.pt',m,data,a.stage,step,False);break
        if step%25==0:write(out/'status.json',dict(row,pid=os.getpid(),phase=a.phase,stage=a.stage));print('GEOMETRY_PROGRESS',json.dumps(row),flush=True)
        if a.phase=='smoke' and step==100:
            save(out/'boundary.pt',m,data,a.stage,step,False)
            # A logical prune must survive a real render and exact state restore.
            with torch.no_grad():
                v=data.train[0];cam,_=data.get(v,False,r);before=r.bundle.render(cam,aux=False)['render'].clone();old=m.active_extra.clone();m.active_extra[:min(1000,m.seed_count)]=False;pruned=r.bundle.render(cam,aux=False)['render'];change=float((before-pruned).abs().max());m.active_extra.copy_(old);restored=r.bundle.render(cam,aux=False)['render'];error=float((before-restored).abs().max());assert error==0;write(out/'prune_restore.json',dict(pruned_rows=min(1000,m.seed_count),pruned_render_max_change=change,restored_max_difference=error,topology_storage_preserved=True))
        if a.phase=='smoke' and step==101:write(out/'boundary_next_step.json',row)
        if a.phase=='formal' and step%500==0:save(out/f'checkpoint_{step:06}.pt',m,data,a.stage,step,True)
        done=(step>=a.steps and time.time()-start>=a.seconds)
        if done:
            save(out/'complete.pt',m,data,a.stage,step,a.phase=='formal');metrics=evaluate(m,out/'evaluation',quick=a.phase=='smoke');write(out/'complete.json',dict(status='COMPLETE',stage=a.stage,phase=a.phase,steps=step,elapsed_s=time.time()-start,checkpoint=str(out/'complete.pt'),finite_loss=True,power_policy='KEEP_ON'));break
    print('GEOMETRY_STAGE_COMPLETE',a.stage,a.phase,step,flush=True)
if __name__=='__main__':main()
