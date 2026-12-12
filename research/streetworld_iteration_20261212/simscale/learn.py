"""Sample-matched, paired-seed CPU trajectory learning. No test rollouts here."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import time
import torch
import numpy as np

from prepare import DEST,emit,read,sha

SEEDS=(41,157,419)
POOLS=('mini','pdm','recovery')
N=1920
BS=64
EPOCHS=30
STEPS=EPOCHS*(N//BS)
ARMS={'real':(N,0,0),'pdm':(960,960,0),'recovery':(960,0,960),
      'both':(960,480,480),'light':(1440,240,240)}
WEIGHTS=(.50,.25,.25)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

class Planner(torch.nn.Module):
    """Predict acceleration and yaw rate. Integrate eight 0.5s intervals."""
    def __init__(self):
        super().__init__()
        self.register_buffer('scales',torch.tensor([12.,1.,.15,10.,.5,2.,1.]))
        self.net=torch.nn.Sequential(torch.nn.Linear(28,64),torch.nn.SiLU(),
                    torch.nn.Linear(64,64),torch.nn.SiLU(),torch.nn.Linear(64,16))
        self.net[-1].weight.data.mul_(.2)
        self.net[-1].bias.data.zero_()
    def forward(self,x):
        z=torch.clamp(x/self.scales,-6.,6.).flatten(1)
        raw=self.net(z).view(-1,8,2)
        accel=5*torch.tanh(raw[:,:,0])
        v0=x[:,-1:,3].clamp(0,40)
        v=(v0+.5*torch.cumsum(accel,dim=1)).clamp(0,40)
        mid=.5*(v+torch.cat((v0,v[:,:-1]),dim=1))
        omega=.5*torch.tanh(raw[:,:,1])*torch.clamp(mid/3,max=1.)
        yaw=.5*torch.cumsum(omega,dim=1)
        heading=yaw-.25*omega
        dx=.5*mid*torch.cos(heading)
        dy=.5*mid*torch.sin(heading)
        return torch.stack([dx.cumsum(1),dy.cumsum(1),yaw],dim=-1)

def fingerprint(model):
    return sha256(b''.join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest()

def source(k):
    p=DEST/(k+'.npz')
    assert sha(p)==read(DEST/(k+'_receipt.json'))['sha256']
    with np.load(p,allow_pickle=False) as z:
        return dict(z)

def pools():
    db={k:source(k) for k in POOLS}
    r=read(DEST/'split.json')
    groups={name:set() for name in ('train','dev','audit')}
    for z in db.values():
        for s in groups:groups[s].update(z['session'][z['split']==s])
    assert not (groups['train']&groups['dev'] or groups['train']&groups['audit'] or groups['dev']&groups['audit'])
    assert not set.union(*groups.values()).intersection(r['test_recordings'])
    return db

def choose(db,arm,seed):
    out=[]
    used=set()
    ids=set()
    chosen=[]
    for j,(source_name,n) in enumerate(zip(POOLS,ARMS[arm])):
        z=db[source_name]
        order=np.random.default_rng(seed+1009*j).permutation(np.flatnonzero(z['split']=='train'))
        keep=[]
        for i in order:
            if len(keep)==n:break
            if z['digest'][i] in used or z['anchor'][i] in ids:continue
            keep.append(i)
            used.add(z['digest'][i]);ids.add(z['anchor'][i])
        assert len(keep)==n
        chosen.extend([source_name+'/'+str(z['token'][i]) for i in keep])
        out.append((z['x'][keep],z['y'][keep]))
    assert len(ids)==len(used)==len(chosen)==N
    x,y=(torch.from_numpy(np.concatenate(v)) for v in zip(*out))
    return x,y,chosen

def metrics(model,db,split):
    model.eval()
    out={}
    for label,z in db.items():
        keep=z['split']==split
        x=torch.from_numpy(z['x'][keep]);y=torch.from_numpy(z['y'][keep])
        with torch.no_grad():
            p=model(x)
        assert torch.isfinite(p).all()
        err=torch.linalg.vector_norm(p[:,:,:2]-y[:,:,:2],dim=-1).numpy()
        groups=z['session'][keep]
        per_recording={str(name):float(err[groups==name].mean()) for name in np.unique(groups)}
        out[label]=dict(n=len(x),sessions=len(per_recording),ade=float(err.mean()),
                        final_de=float(err[:,-1].mean()),log_ade=float(np.mean(list(per_recording.values()))),
                        by_session=per_recording)
    return out

def new_model(seed):
    torch.manual_seed(seed)
    model=Planner()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    gen=torch.Generator().manual_seed(30000+seed)
    return model,opt,gen

def save(folder,model,opt,gen,step,arm,seed,order):
    partial=Path(str(folder)+'.writing')
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),batch_rng=gen.get_state(),
                   torch_rng=torch.get_rng_state(),step=step,arm=arm,seed=seed,order=order),partial)
    partial.replace(folder)

def restore(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    m,o,g=new_model(state['seed'])
    m.load_state_dict(state['model']);o.load_state_dict(state['optimizer'])
    g.set_state(state['batch_rng']);torch.set_rng_state(state['torch_rng'])
    return m,o,g,state['step'],state['order']

def step(model,opt,gen,i,order,x,y):
    model.train()
    if i%(N//BS)==0:
        order=torch.randperm(N,generator=gen).view(-1,BS)
    b=order[i%(N//BS)]
    opt.param_groups[0]['lr']=.0001+.00095*(1+math.cos(math.pi*i/STEPS))
    opt.zero_grad(set_to_none=True)
    prediction=model(x[b])
    error=(prediction-y[b])*torch.tensor([1.,1.25,3.])
    loss=torch.nn.functional.smooth_l1_loss(error,torch.zeros_like(error),beta=.5)
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
    opt.step()
    return order,float(loss.detach()),float(norm)

def run(db,arm,seed,root,check=False):
    ts=time.monotonic()
    root=Path(root)
    prefix=f'{arm}_{seed}'
    exp=root/prefix
    exp.mkdir(parents=True,exist_ok=False)
    x,y,chosen=choose(db,arm,seed)
    emit(exp/'train_tokens.json',chosen)
    m,o,g=new_model(seed)
    start=fingerprint(m)
    losses=[]
    max_norm=0.
    order=None
    probe=0
    for i in range(STEPS):
        if check and i==N//BS:
            # Boundary forces a fresh random permutation after a cold restore.
            save(exp/'smoke.pt',m,o,g,i,arm,seed,order)
            before=fingerprint(m)
            _,l0,n0=step(m,o,g,i,order,x,y)
            after=fingerprint(m)
            probe+=1
            m,o,g,j,order=restore(exp/'smoke.pt')
            assert j==i and fingerprint(m)==before
        order,loss,norm=step(m,o,g,i,order,x,y)
        if check and i==N//BS:
            assert loss==l0 and norm==n0 and fingerprint(m)==after
        losses.append(loss)
        max_norm=max(max_norm,norm)
    dev=metrics(m,db,'dev')
    final=fingerprint(m)
    save(exp/'end.pt',m,o,g,STEPS,arm,seed,order)
    rm,ro,rg,n,_=restore(exp/'end.pt')
    assert n==STEPS and final==fingerprint(rm) and dev==metrics(rm,db,'dev')
    dev_score=sum(w*dev[k]['log_ade'] for w,k in zip(WEIGHTS,POOLS))
    rep=dict(arm=arm,seed=seed,init_sha=start,model_sha=final,
             checkpoint_sha=sha(exp/'end.pt'),data_sha=sha(exp/'train_tokens.json'),
             unique_examples=N,unique_anchor_ids=N,epochs=EPOCHS,steps=STEPS,total_draws=STEPS*BS,
             sources=dict(zip(POOLS,ARMS[arm])),step_replays=probe,finite=True,
             model_params=sum(p.numel() for p in m.parameters()),
             loss_first_epoch=float(np.mean(losses[:N//BS])),loss_last_epoch=float(np.mean(losses[-N//BS:])),
             max_preclip_grad=max_norm,dev=dev,dev_score=dev_score,seconds=time.monotonic()-ts)
    emit(exp/'report.json',rep)
    print(prefix,'dev',round(dev_score,5),[round(dev[k]['log_ade'],4) for k in POOLS],
          round(rep['seconds'],2),flush=True)
    return rep

def train(args):
    db=pools()
    root=Path(args.out)
    arms=args.arms.split(',')
    seeds=[int(s) for s in args.seeds.split(',')]
    plan=dict(arms={k:ARMS[k] for k in arms},seeds=seeds,epochs=EPOCHS,batch_size=BS,
              updates=STEPS,examples=N,draws=STEPS*BS,pooled_dev_weights=dict(zip(POOLS,WEIGHTS)),
              criterion='Lowest mean across seeds of weighted per-recording ADE on dev clips only. Lock before audit.',
              training_script=sha(__file__),preparation_script=sha('prepare.py'),
              input_sha256={k:sha(DEST/(k+'.npz')) for k in POOLS},split_sha=sha(DEST/'split.json'))
    root.mkdir(exist_ok=False,parents=True)
    emit(root/'protocol.json',plan)
    reports=[]
    for seed in seeds:
        for k in arms:reports.append(run(db,k,seed,root,check=args.check))
        assert len({r['init_sha'] for r in reports if r['seed']==seed})==1
    means={k:float(np.mean([r['dev_score'] for r in reports if r['arm']==k])) for k in arms}
    picked=min([k for k in arms if k!='real'],key=means.get)
    selection=dict(arms=['real',picked],seeds=seeds,criterion=plan['criterion'],dev_mean=means,
                   protocol_sha=sha(root/'protocol.json'),score_input='Four ego states, no command, no sensor, no map.',
                   fingerprints={r['arm']+'_'+str(r['seed']):r['model_sha'] for r in reports})
    emit(root/'selection.json',selection)
    print('chosen',picked,means,flush=True)
    emit(root/'development.json',reports)
    if not args.check:
        audit={}
        for k in ('real',picked):
            for seed in seeds:
                key=k+'_'+str(seed)
                m,*_=restore(root/key/'end.pt')
                assert fingerprint(m)==selection['fingerprints'][key]
                audit[key]=metrics(m,db,'audit')
        emit(root/'audit.json',audit)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--arms',default=','.join(ARMS))
    parser.add_argument('--seeds',default=','.join(map(str,SEEDS)))
    parser.add_argument('--check',action='store_true')
    train(parser.parse_args())
