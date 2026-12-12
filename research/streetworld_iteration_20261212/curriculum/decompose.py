"""Symmetric product differences, using only existing per-scene score receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


read=lambda f:json.loads(Path(f).read_text(encoding="utf-8"))
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
NAMES=("s1","s2","s2_candidate","s2_weight","s2_fix_old","s2_fix_new",
       "overall","overall_s1","overall_candidate","overall_weight","weight_total_variation")


def measures(model,group,k):
    rows={s["token"]:s for s in model["token_rows"]}
    first=rows[group[("main","prev")[k]]]["score"]
    choices=[rows[x[k]] for x in group["second"]]
    weight=np.array([v["weight"] for v in choices])
    score=np.array([v["score"] for v in choices])
    assert abs(weight.sum()-1.)<1.e-9 and (weight>=0).all()
    return first,score,weight


def decompose(base,new):
    a,x,w=base
    b,y,v=new
    u=w@x
    z=v@y
    delta=z-u
    # Distribute each interaction in half at the two nested product levels.
    fixed_old=w@(y-x)
    fixed_new=v@(y-x)
    candidate=(fixed_old+fixed_new)/2.
    weight=(v-w)@((x+y)/2.)
    s1=(b-a)*(z+u)/2.
    s2=(a+b)/2.
    total=b*z-a*u
    assert abs(candidate+weight-delta)<1.e-12
    assert abs(total-s1-s2*candidate-s2*weight)<1.e-12
    return np.array([b-a,delta,candidate,weight,fixed_old,fixed_new,total,
                     s1,s2*candidate,s2*weight,np.abs(v-w).sum()/2.])


def collect(paired,table):
    assert sha("prepared/navhard.json")==paired["screen_contract"]["index_sha"]
    groups=read("prepared/navhard.json")["groups"]
    hashes=[hashlib.sha256() for i in range(2)]
    records={}
    residual=0.
    for cell in table["measurements"]:
        i=cell["group"]
        group=groups[i]
        a,b=(Path(p)/f"{i:03d}.json" for p in ("../simscale/scores","scores"))
        for file,h in zip((a,b),hashes):h.update(file.read_bytes())
        base,new=read(a)["models"],read(b)["models"]
        result={}
        for ref in ("real","both"):
            recv=[]
            for seed in table["seed_order"]:
                old=base[f"{ref}_{seed}"]
                fresh=new[f"tail450_{seed}"]
                delta=np.mean([decompose(measures(old,group,k),measures(fresh,group,k)) for k in (0,1)],axis=0)
                for name,field in zip(("stage1","stage2","combined"),("s1","s2","overall")):
                    check=fresh[name]["score"]-old[name]["score"]
                    residual=max(residual,abs(delta[NAMES.index(field)]-check))
                recv.append(delta)
            result[ref]=np.mean(recv,axis=0).tolist()
        records[str(i)]=result
    assert len(records)==34 and residual<1.e-10
    assert [h.hexdigest() for h in hashes]==[paired["old_chain_sha"],paired["native_chain_sha"]]
    return records,residual


def stats(rows,src,paired):
    order=sorted(src["measurements"],key=lambda s:s["recording"])
    boot=np.random.default_rng(41731).integers(0,len(rows),(10000,len(rows)))
    assert hashlib.sha256(boot.tobytes()).hexdigest()==paired["resampling"]["bootstrap_indices_sha"]
    assert len(order)==len(rows)==34
    result={}
    for ref in ("real","both"):
        vals=np.array([rows[str(r["group"])][ref] for r in order])
        assert vals.shape==(34,len(NAMES)) and np.isfinite(vals).all()
        assert np.max(np.abs(vals[:,1]-vals[:,2:4].sum(axis=1)))<1.e-10
        assert np.max(np.abs(vals[:,6]-vals[:,7:10].sum(axis=1)))<1.e-10
        out={}
        for j,label in enumerate(NAMES):
            val=vals[:,j]
            out[label]=dict(point=float(val.mean()),
                    interval95=np.percentile(val[boot].mean(axis=1),[2.5,97.5]).tolist())
        for name,key in zip(("stage1","stage2","combined"),("s1","s2","overall")):
            comp=paired["summary"][name]["minus_"+ref]
            assert abs(comp["diff"]["score"]-out[key]["point"])<1.e-10
            np.testing.assert_allclose(comp["interval95"],out[key]["interval95"],rtol=0,atol=1.e-12)
        result[ref]=out
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-light",action="store_true")
    args=parser.parse_args()
    file=Path("decomposition.json")
    paired=read("paired.json")
    table=read("maps.json")
    assert sha("maps.json")==paired["paired_sha"]
    if args.verify_light:
        saved=read(file)
        assert saved["paired_sha"]==sha("paired.json") and saved["script_sha"]==sha(__file__)
        assert saved["columns"]==list(NAMES) and saved["max_error"]<1.e-10
        check=stats(saved["recordings"],table,paired)
        for ref,keys in check.items():
            for k,row in keys.items():
                expect=saved["summary"][ref][k]
                np.testing.assert_allclose([row["point"],*row["interval95"]],
                                           [expect["point"],*expect["interval95"]],rtol=0,atol=1.e-12)
        print("DECOMPOSITION_LIGHT_PASS")
        return
    rows,err=collect(paired,table)
    summary=stats(rows,table,paired)
    payload=dict(columns=NAMES,recordings=rows,summary=summary,paired_sha=sha("paired.json"),
        comparison="tail450 minus reference",max_error=err,script_sha=sha(__file__),
        method="midpoint difference for candidate scores and weights then midpoint difference for s1 and s2")
    text=json.dumps(payload,sort_keys=True,allow_nan=False,indent=1)+"\n"
    if file.exists():assert file.read_text(encoding="utf-8")==text
    else:file.write_bytes(text.encode())
    print("DECOMPOSITION_PASS",err)
    for k,row in summary["both"].items():
        print(k,"%.5f"%(100*row["point"]),["%.5f"%(v*100) for v in row["interval95"]])


if __name__=="__main__":main()
