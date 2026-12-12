"""Paired evaluation after recording-mean real development selection."""
from curriculum import *
from adapt import holdout
import collections


def contrasts(report):
    out={}
    for arm,table in report.items():
        sessions=sorted(table[0]["by_session"])
        mat=np.array([[r["by_session"][k] for k in sessions] for r in table])
        out[arm]=dict(n=int(table[0]["n"]),groups=len(sessions),recording_ade=float(mat.mean()),
             per_seed=mat.mean(1).tolist(),pooled_ade=float(np.mean([r["ade"] for r in table])),
             pooled_final=float(np.mean([r["final_de"] for r in table])))
        for ref in ("real","both"):
            bas=np.array([[r["by_session"][k] for k in sessions] for r in report[ref]])
            delta=(mat-bas).mean(axis=0)
            boot=np.random.default_rng(41731).choice(delta,size=(10000,len(delta))).mean(axis=1)
            out[arm][f"minus_{ref}"]=dict(delta=float(delta.mean()),recordings_better=int((delta<0).sum()),
                recording_interval95=np.percentile(boot,[2.5,97.5]).tolist())
    return out


def main():
    selected=read(ROOT/"selection.json")
    choice=selected["arms"][0]
    assert sha("method.json")==selected["method_sha"] and selected["seeds"]==list(SEEDS)
    db=learn.pools()
    extra,rejections=holdout(read(S/"followup/plan.json"))
    report={k:{} for k in ("audit_real","extra_real","audit_pdm","audit_recovery")}
    dep={}
    test=S/"delivery/followup.json"
    control=read(test)
    for ref in ("real","both",choice):
        arm=S/"formal" if ref in ("real","both") else ROOT
        models=read(arm/"selection.json")
        for k in report:report[k][ref]=[]
        for seed in SEEDS:
            key=f"{ref}_{seed}"
            path=arm/key/"end.pt"
            m,*_=learn.restore(path)
            assert learn.fingerprint(m)==models["fingerprints"][key]
            dep[key]=sha(path)
            extra_result=learn.metrics(m,{"test":extra},"new")["test"]
            audit=learn.metrics(m,db,"audit")
            if ref=="real":assert extra_result==control["per_seed"][key]
            if ref in ("real","both"):assert audit==read(S/"formal/audit.json")[key]
            for label,k in (("mini","audit_real"),("pdm","audit_pdm"),("recovery","audit_recovery")):
                report[k][ref].append(audit[label])
            report["extra_real"][ref].append(extra_result)
    table={key:contrasts(v) for key,v in report.items()}
    improve=any(table[k][choice]["minus_both"]["delta"]<0 for k in ("audit_real","extra_real"))
    better=selected["development"][choice]["log_ade"]["mini"]<selected["development"]["tail0"]["log_ade"]["mini"]
    emit("sessions.json",report)
    emit("audit.json",dict(results=table,choice=choice,dev_improved=better,real_improved=improve,
        eligible_for_screen=better and improve,selection_sha=sha(ROOT/"selection.json"),session_sha=sha("sessions.json"),
        data_status="Both real sets previously scored in the original experiment; not new blind holdouts.",
        checkpoint_sha=dep,additional_rejected=rejections,script_sha=sha(__file__)))
    for k,v in table.items():
        print(k,[(n,round(d["recording_ade"],5)) for n,d in v.items()],v[choice]["minus_both"],flush=True)


if __name__=="__main__":main()
