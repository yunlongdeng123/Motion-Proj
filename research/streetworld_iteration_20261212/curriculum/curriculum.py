"""Keep initial parameters, examples, update rule and every sample count fixed. Change order only."""
import math
import os
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
import learn
from prepare import read,emit,sha,DEST

S=Path("../simscale")
ROOT=Path("fit")
TAILS=(0,90,150,225,300,450)
SEEDS=learn.SEEDS
assert learn.STEPS==900 and learn.N==1920 and learn.BS==64
assert not torch.cuda.is_available() and len(os.sched_getaffinity(0))<=2


def schedule(seed,tail):
    # Same within-real and within-simulation sample streams as the original run.
    gen=torch.Generator().manual_seed(30000+seed)
    base=torch.cat([torch.randperm(learn.N,generator=gen) for _ in range(learn.EPOCHS)])
    kind=base<960
    cut=(learn.STEPS-tail)*learn.BS
    real=kind.clone()
    count=int((~kind[cut:]).sum())
    previous=torch.nonzero(real[:cut],as_tuple=True)[0]
    loc=torch.randperm(len(previous),generator=torch.Generator().manual_seed(seed+51771))
    real[previous[loc[:count]]]=False
    real[cut:]=True
    order=torch.empty_like(base)
    order[real]=base[kind]
    order[~real]=base[~kind]
    assert torch.equal(order[real],base[kind]) and torch.equal(order[~real],base[~kind])
    assert (torch.bincount(order,minlength=1920)==30).all()
    if not tail:assert torch.equal(order,base)
    return order.view(-1,64)


def update(m,o,batch,i,x,y):
    # Exact same numerical operations as the native learn.step after permutation.
    m.train()
    o.param_groups[0]["lr"]=.0001+.00095*(1+math.cos(math.pi*i/900))
    o.zero_grad(set_to_none=True)
    p=m(x[batch])
    e=(p-y[batch])*torch.tensor([1.,1.25,3.])
    loss=torch.nn.functional.smooth_l1_loss(e,torch.zeros_like(e),beta=.5)
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),10.,error_if_nonfinite=True)
    o.step()
    return float(loss.detach()),float(norm)


def run(db,seed,tail):
    started=time.monotonic()
    name=f"tail{tail}_{seed}"
    exp=ROOT/name
    if (exp/"report.json").exists():
        row=read(exp/"report.json")
        assert sha(exp/"end.pt")==row["checkpoint_sha"]
        return row
    exp.mkdir(parents=True,exist_ok=True)
    old=S/f"formal/both_{seed}"
    report=read(old/"report.json")
    assert sha(old/"end.pt")==report["checkpoint_sha"]
    x,y,tokens=learn.choose(db,"both",seed)
    assert tokens==read(old/"train_tokens.json")
    m,o,g=learn.new_model(seed)
    init=learn.fingerprint(m)
    assert init==report["init_sha"]
    order=schedule(seed,tail)
    losses=[]
    norms=[]
    checkpoint=900-tail if tail else 450
    for i,batch in enumerate(order):
        if i==checkpoint:
            # Real stage boundary recovery, including the future sampling stream.
            learn.save(exp/"boundary.pt",m,o,g,i,name,seed,order)
            before=learn.fingerprint(m)
            expected=update(m,o,batch,i,x,y)
            after=learn.fingerprint(m)
            m,o,g,j,staged=learn.restore(exp/"boundary.pt")
            assert i==j and torch.equal(staged,order) and learn.fingerprint(m)==before
        result=update(m,o,batch,i,x,y)
        if i==checkpoint:
            assert result==expected and learn.fingerprint(m)==after
        losses.append(result[0]);norms.append(result[1])
    learn.save(exp/"end.pt",m,o,g,900,name,seed,order)
    rm,_,_,n,ord2=learn.restore(exp/"end.pt")
    assert n==900 and torch.equal(ord2,order) and learn.fingerprint(m)==learn.fingerprint(rm)
    if tail==0:assert learn.fingerprint(m)==report["model_sha"]
    dev=learn.metrics(rm,db,"dev")
    assert dev==learn.metrics(m,db,"dev")
    v={k:dev[k]["log_ade"] for k in learn.POOLS}
    weighted=float(sum(w*v[k] for w,k in zip(learn.WEIGHTS,learn.POOLS)))
    if not tail:assert dev==report["dev"]
    prefix=order[:900-tail]
    out=dict(arm=f"tail{tail}",seed=seed,tail=tail,steps=900,replay_updates=1,observations=57600,
             unique_anchors=len(tokens),repeat_each=30,source_exposures=[28800,14400,14400],batch=64,
             changed_prefix_real_fraction=float((prefix<960).float().mean()),dev_log_ade=v,weighted_dev=weighted,
             finite=True,max_grad=max(norms),end_loss=float(np.mean(losses[-30:])),
             init_sha=init,model_sha=learn.fingerprint(m),data_sha=report["data_sha"],
             checkpoint_sha=sha(exp/"end.pt"),transition_sha=sha(exp/"boundary.pt"),
             recovered=True,seconds=time.monotonic()-started)
    emit(exp/"report.json",out)
    print(name,round(v["mini"],5),round(weighted,5),round(out["seconds"],1),flush=True)
    return out


def main():
    ROOT.mkdir(exist_ok=True)
    contract=dict(tails=TAILS,seeds=SEEDS,selection="minimum mean recording-averaged ADE on real mini dev, nonzero tail",
             confirm="compare once with previously observed 8 and 9 real recording sets",
             native="if improved development ADE and at least one lower real evaluation mean, evaluate all 34 frozen groups",
             budgets="900 updates x 64, all 1920 anchors exactly 30 times, same within-source streams",
             source={p.name:sha(p) for p in [S/"learn.py",S/"prepare.py",S/"formal/selection.json",S/"preregistered.json",
                S/"native.py",S/"smoke/completed.json",Path(__file__),Path("cpu.sh")]},
             frozen_at=read("method.json")["frozen_at"] if Path("method.json").exists() else datetime.now(timezone.utc).isoformat())
    emit("method.json",contract)
    db=learn.pools()
    rows=[run(db,seed,t) for seed in SEEDS for t in TAILS]
    table={}
    for tail in TAILS:
        selected=[r for r in rows if r["tail"]==tail]
        table[f"tail{tail}"]=dict(log_ade={k:float(np.mean([r["dev_log_ade"][k] for r in selected])) for k in learn.POOLS},
              seed_ade=[r["dev_log_ade"]["mini"] for r in selected],weighted=float(np.mean([r["weighted_dev"] for r in selected])))
    pick=min((f"tail{k}" for k in TAILS if k),key=lambda k:table[k]["log_ade"]["mini"])
    frozen=dict(arms=[pick],seeds=SEEDS,method_sha=sha("method.json"),development=table,
        fingerprints={f'{r["arm"]}_{r["seed"]}':r["model_sha"] for r in rows},updates=900*len(rows),
        duplicate_baseline_updates=3*900,boundary_replays=len(rows))
    emit(ROOT/"selection.json",frozen)
    emit("development.json",dict(selection=frozen,rows=rows))
    print("locked",pick,table,flush=True)


if __name__=="__main__":main()
