"""Use the existing native scorer unmodified on the exact, previously observed 34 groups."""
from curriculum import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from native import INDEX,work
import subprocess


def main():
    assert len(os.sched_getaffinity(0))<=2 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    selection=read(ROOT/"selection.json")
    audit=read("audit.json")
    assert sha(ROOT/"selection.json")==audit["selection_sha"] and audit["eligible_for_screen"]
    smoke=read(S/"smoke/completed.json")
    assert smoke["status"]=="PASS" and smoke["active_seconds"]>=600
    assert smoke["learning_sha"]==sha(S/"learn.py") and smoke["native_sha"]==sha(S/"native.py")
    assert read(S/"parity/receipt.json")["status"]=="PASS"
    assert subprocess.check_output(["git","-C","upstream","rev-parse","HEAD"],text=True).strip()==read(S/"preregistered.json")["upstream"]
    inputs=read(S/"preregistered.json")["start"]
    # The registered launcher sorts the frozen group set by decreasing pair count.
    assert inputs==sorted(INDEX["screen"],key=lambda i:-len(INDEX["groups"][i]["second"])) and len(inputs)==34
    dst=Path("scores")
    dst.mkdir(exist_ok=True)
    contract=dict(groups=inputs,upstream=read(S/"preregistered.json")["upstream"],
                  selection_sha=sha(ROOT/"selection.json"),audit_sha=sha("audit.json"),gate_sha=sha(S/"smoke/completed.json"),
                  index_sha=sha(DEST/"navhard.json"),native_sha=sha(S/"native.py"),
                  baseline_contract_sha=sha(S/"scores/contract.json"),worker_sha=sha(__file__))
    emit(dst/"contract.json",contract)
    chk=sha(dst/"contract.json")
    t=time.monotonic()
    # Largest groups first prevents a tail dominated by a single long mapping.
    pending=[]
    for i in inputs:
        path=dst/f"{i:03d}.json"
        if path.exists():
            assert read(path)["contract"]==chk
        else:pending.append(i)
    pending.sort(key=lambda i:-len(INDEX["groups"][i]["second"]))
    print("START",time.ctime(),len(pending),selection["arms"],flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(work,(ROOT,i,dst,chk,False)):i for i in pending}
        for j,f in enumerate(as_completed(jobs)):
            idx,n,sec=f.result()
            r=read(dst/f"{idx:03d}.json")
            base=read(S/f"scores/{idx:03d}.json")
            assert base["history_sha"]==r["history_sha"] and r["tokens"]==base["tokens"]
            print("DONE",time.ctime(),34-len(pending)+j+1,idx,n,round(sec,2),round(time.monotonic()-t,2),flush=True)
    rows=[read(dst/f"{i:03d}.json") for i in inputs]
    assert sum(r["tokens"] for r in rows)==844
    assert all(set(r["models"])=={f'{audit["choice"]}_{s}' for s in SEEDS} for r in rows)
    emit("screen_done.json",dict(n=34,count=844,scored=2532,contract=chk,seconds=time.monotonic()-t,
            worker_seconds=sum(r["seconds"] for r in rows),finished=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":main()
