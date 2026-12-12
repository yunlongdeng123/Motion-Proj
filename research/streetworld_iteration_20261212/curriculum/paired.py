"""Independently rebuild all combined and stage-wise metrics from native per-scene scores."""
from curriculum import *
from prepare import recording
from native import INDEX,COLS
from collections import Counter
import hashlib


def recompute(model,group):
    tokens={r["token"]:r for r in model["token_rows"]}
    required={group["main"],group["prev"]}|{t for row in group["second"] for t in row}
    assert set(tokens)==required and len(model["token_rows"])==len(tokens)
    score=lambda row:np.array([row[c] for c in COLS],dtype=float)
    val=[]
    for j,key in enumerate(("main","prev")):
        fst=score(tokens[group[key]])
        subset=[tokens[r[j]] for r in group["second"]]
        weights=np.array([r["weight"] for r in subset])
        assert np.isfinite(weights).all() and (weights>=0).all() and abs(weights.sum()-1)<1.e-9
        second=weights@np.stack([score(r) for r in subset])
        val.append([fst*second,fst,second])
    out=np.mean(val,axis=0)
    old=np.stack([score(model[k]) for k in ("combined","stage1","stage2")])
    assert np.isfinite(out).all()
    return out,float(np.max(abs(old-out)))


def compare(vals,reference):
    # Shape [groups, seeds, metrics]. Resample entire recordings with all seeds paired.
    diff=vals-reference
    paired=diff[:,:,COLS.index("score")].mean(axis=1)
    n=len(paired)
    ix=np.random.default_rng(41731).integers(0,n,(10000,n))
    boot=paired[ix].mean(axis=1)
    return dict(diff=dict(zip(COLS,diff.mean(axis=(0,1)).tolist())),
         interval95=np.percentile(boot,[2.5,97.5]).tolist(),seed_delta=diff[:,:,COLS.index("score")].mean(axis=0).tolist(),
         better=int((paired>1.e-12).sum()),worse=int((paired< -1.e-12).sum()),
         tied=int((abs(paired)<=1.e-12).sum()))


def main():
    done=read("screen_done.json")
    contract=read("scores/contract.json")
    assert sha("scores/contract.json")==done["contract"]
    assert sha(S/"scores/contract.json")==contract["baseline_contract_sha"]
    assert sha("audit.json")==contract["audit_sha"] and sha(ROOT/"selection.json")==contract["selection_sha"]
    picked=read(ROOT/"selection.json")["arms"][0]
    keys=("real","both",picked)
    receipts=read(S/"delivery/screen.json")
    measured=[]
    meta=[]
    current=hashlib.sha256()
    previous=hashlib.sha256()
    sessions=[]
    cities=[]
    err=0.
    seen=set()
    for i in contract["groups"]:
        a=S/f"scores/{i:03d}.json"
        b=Path(f"scores/{i:03d}.json")
        new,old=read(b),read(a)
        current.update(b.read_bytes());previous.update(a.read_bytes())
        assert old["contract"]==contract["baseline_contract_sha"] and new["contract"]==done["contract"]
        assert old["history_sha"]==new["history_sha"]
        group=INDEX["groups"][i]
        assert new["log"]==old["log"]==group["log"] and new["group"]==old["group"]==i
        ids={group["main"],group["prev"]}|{t for r in group["second"] for t in r}
        assert not ids.intersection(seen)
        seen.update(ids)
        assert len(ids)==new["tokens"]==old["tokens"]
        sessions.append(recording(group["log"]))
        cities.append(group["city"])
        values=[]
        for arm in keys:
            arm_rows=[]
            rows=new if arm==picked else old
            for seed in SEEDS:
                scores,delta=recompute(rows["models"][f"{arm}_{seed}"],group)
                err=max(err,delta)
                arm_rows.append(scores)
            values.append(arm_rows)
        measured.append(values)
        meta.append(dict(group=i,recording=sessions[-1],city=group["city"],n=len(ids),
             score={k:np.array(v)[:,0,COLS.index("score")].tolist() for k,v in zip(keys,values)}))
    assert len(set(sessions))==len(sessions)==34 and len(seen)==844 and err<1.e-10
    assert previous.hexdigest()==receipts["raw_receipt_chain_sha256"]
    # Match the reference's np.unique recording order in every bootstrap draw.
    # The compact per-mapping table retains original pre-registration order.
    arr=np.array(measured)[np.argsort(sessions)]
    assert arr.shape==(34,3,3,3,len(COLS))
    out={}
    indices=np.random.default_rng(41731).integers(0,len(sessions),(10000,len(sessions)))
    for stage,name in enumerate(("combined","stage1","stage2")):
        tab={}
        for m,arm in enumerate(keys):
            x=arr[:,m,:,stage,:]
            allmeans=dict(zip(COLS,x.mean(axis=(0,1)).tolist()))
            if arm!=picked:
                assert all(abs(allmeans[k]-receipts[name][arm][k])<1.e-10 for k in COLS)
            recording_scores=x[:,:,COLS.index("score")].mean(axis=1)
            draws=recording_scores[indices].mean(axis=1)
            tab[arm]=dict(mean=allmeans,seeds=x[:,:,COLS.index("score")].mean(axis=0).tolist(),
                          interval95=np.percentile(draws,[2.5,97.5]).tolist())
        tab["both_minus_real"]=compare(arr[:,1,:,stage,:],arr[:,0,:,stage,:])
        np.testing.assert_allclose(tab["both_minus_real"]["interval95"],
                 receipts[name]["paired_recording_bootstrap_95_percent"],atol=1.e-12,rtol=0)
        for m,reference in enumerate(keys[:2]):
            tab["minus_"+reference]=compare(arr[:,2,:,stage,:],arr[:,m,:,stage,:])
        out[name]=tab
    emit("maps.json",dict(arm_order=keys,seed_order=SEEDS,measurements=meta))
    emit("paired.json",dict(groups=34,recordings=34,scenes=844,stage1_scenes=68,stage2_scenes=776,
        seeds=SEEDS,actual_new_evaluations=2532,verified_baseline_evaluations=5064,city_groups=Counter(cities),
        screen_contract=contract,screen_receipt_sha=sha("screen_done.json"),
        maximum_component_error=err,all_histories_match=True,paired_sha=sha("maps.json"),native_chain_sha=current.hexdigest(),
        old_chain_sha=previous.hexdigest(),summary=out,calculation_sha=sha(__file__),
        resampling=dict(seed=41731,replicates=10000,unit="one full recording with all seeds and all arms paired",
            groups_per_recording=1,percentiles=[2.5,97.5],bootstrap_indices_sha=hashlib.sha256(indices.tobytes()).hexdigest())))
    print("PAIRED_PASS",err,[(a,out["combined"][a]["mean"]["score"]) for a in keys],flush=True)


if __name__=="__main__":main()
