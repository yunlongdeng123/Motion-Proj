"""Read only trained states. Validate the exposure stream and report the two-stage tradeoff."""
from curriculum import *
from collections import Counter


def inspect():
    selected=read(ROOT/"selection.json")
    dep=read("method.json")
    assert sha("method.json")==selected["method_sha"]
    db=learn.pools()
    lrs=.0001+.00095*(1+np.cos(np.pi*np.arange(900)/900))
    profile={}
    baseline={}
    for tail in TAILS:
        logs=[]
        for seed in SEEDS:
            run=ROOT/f"tail{tail}_{seed}"
            meta=read(run/"report.json")
            assert sha(run/"boundary.pt")==meta["transition_sha"]
            assert sha(run/"end.pt")==meta["checkpoint_sha"]
            m,_,_,step,order=learn.restore(run/"end.pt")
            m.eval()
            b,_,_,boundary,current=learn.restore(run/"boundary.pt")
            assert torch.equal(order,current) and torch.equal(order,schedule(seed,tail))
            assert step==900 and boundary==(900-tail if tail else 450)
            assert learn.fingerprint(m)==meta["model_sha"]==selected["fingerprints"][run.name]
            assert np.unique(order.numpy(),return_counts=True)[1].tolist()==[30]*1920
            stream=order.numpy()
            real=stream<960
            if tail==0:baseline[seed]=stream
            for mask in (True,False):
                assert np.array_equal(stream[real==mask],baseline[seed][(baseline[seed]<960)==mask])
            assert real[boundary:].all() or tail==0
            assert np.isfinite(lrs).all()
            before=learn.metrics(b,db,"dev")
            after=learn.metrics(m,db,"dev")
            assert all(after[name]["log_ade"]==meta["dev_log_ade"][name] for name in learn.POOLS)
            logs.append(dict(seed=seed,order_sha=learn.sha256(stream.tobytes()).hexdigest(),
                 before={k:before[k]["log_ade"] for k in learn.POOLS},after=meta["dev_log_ade"],
                 real_lr_share=float(lrs@real.mean(axis=1)/lrs.sum()),
                 real_prefix_share=float(real[:boundary].mean()),size=int(stream.size),step=boundary,
                 real=int(real.sum()),pdm=int(((stream>=960)&(stream<1440)).sum()),
                 recovery=int((stream>=1440).sum()),checkpoint=meta["checkpoint_sha"]))
        both={phase:{name:float(np.mean([d[phase][name] for d in logs])) for name in learn.POOLS}
             for phase in ("before","after")}
        profile[f"tail{tail}"]=dict(logs=logs,lr_share=float(np.mean([v["real_lr_share"] for v in logs])),
                                   summary=both)
    emit("profile.json",dict(models=profile,sha=sha(__file__),steps_replayed=0,
            source_exposure_verified=True,baseline_individual_anchor_order_verified=True))
    print("ORDER_AND_COUNTS_PASS",profile[selected["arms"][0]]["summary"])


if __name__=="__main__":inspect()
