"""Run exact 5K continuations, with held-out RGB, SSIM and artifact checks at each boundary."""
from collections import Counter
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from entry import HERE, PARENT, PARENT_SHA, ROOT, read, sha, write
from run_front3 import checkpoint, equal_saved_state, rows

RUN = ROOT/"runs/adaptive_r1"
LOGS = ROOT/"logs"
POLICY = {"psnr_gain_db":0.15,"ssim_gain":0.002,"camera_loss_db":0.20,
          "near_weight_jump":0.10,"raw039_mae_jump":5.0,"raw054_right_loss_db":2.0,
          "color_area_growth_pixels":120,"color_area_growth_ratio":2.0,"max_step":40000}
state = {}


def status(phase, **fields):
    state.update(phase=phase,updated_unix=time.time(),**fields)
    write(HERE/"state.json",state)


def run_process(label, args, directory):
    logs = LOGS / f"adaptive_r1_{label}"
    index = 1
    while Path(f"{logs}.{index}.log").exists():
        index += 1
    dest = Path(f"{logs}.{index}.log")
    with dest.open("xb") as log:
        child = subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        status(label,worker_pid=child.pid,active_run=str(directory),active_log=str(dest))
        if child.wait():
            raise RuntimeError(f"{label} failed, see {dest}")
    status(label+"_finished",worker_pid=None,active_run=None)


def slot():
    while True:
        apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
        if not apps:
            return
        status("waiting_for_gpu",other_gpu_pids=apps)
        time.sleep(15)


def render(parent, step, engineering=False):
    folder = HERE/"media"/("smoke" if engineering else f"step_{step:06}")
    if not (folder/"manifest.json").is_file():
        slot()
        run_process(folder.name+"_render",[HERE/"render.py",parent,folder,*(["--probes"] if engineering else [])],folder)
    result = read(folder/"manifest.json")
    assert result["step"] == step and result["sha256"] == read(parent.with_suffix(".pt.json"))["sha256"]
    assert result["engineering"] == engineering
    return result


def smoke():
    s = RUN/"smoke"
    launch = read(HERE/"launch.json")
    assert launch["boot_id"] == state["boot_id"] or (s/"finished.json").is_file()
    # The first worker started as soon as the GPU was available. Its file lock is released on exit.
    proc = Path("/proc")/str(launch["gpu_worker_pid"])/"cmdline"
    while not (s/"finished.json").is_file():
        if not proc.exists() or b"entry.py" not in proc.read_bytes():
            raise RuntimeError("Detached smoke stopped before committing its complete checkpoint")
        status("engineering_smoke",worker_pid=launch["gpu_worker_pid"],active_run=str(s))
        time.sleep(12)
    return s


def verify_smoke(s):
    path = HERE/"smoke_passed.json"
    if path.exists():
        proof=read(path)
        assert proof["parent_sha256"]==PARENT_SHA and proof["formal_updates"]==0
        return
    done = read(s/"finished.json")
    assert done["training_iteration_wall_seconds"] >= 600
    anchor = checkpoint(s,20100)
    replay_dirs = sorted(RUN.glob("replay_*"))
    replay = next((p for p in replay_dirs if (p/"finished.json").is_file()),None)
    if replay is None:
        replay = RUN/f"replay_{len(replay_dirs)+1:02}"
        slot()
        run_process("smoke_replay",[HERE/"entry.py","replay",anchor,20111,replay],replay)
    checkpoint(replay,20111)
    exact_parent = equal_saved_state(PARENT,s/"restore_probe_complete.pt")
    exact_anchor = equal_saved_state(anchor,replay/"restore_probe_complete.pt")
    hist = rows(s/"steps.jsonl")
    second = rows(replay/"steps.jsonl")
    by_step = {r["step"]:r for r in hist}
    assert list(by_step) == list(range(20001,done["step"]+1))
    assert [r["step"] for r in second] == list(range(20101,20112))
    assert all(r["raw"] % 5 != 4 and math.isfinite(r["loss"]) for r in hist+second)
    errors = []
    for row in second:
        old = by_step[row["step"]]
        assert all(row[k] == old[k] for k in ("raw","camera_name","time_shift","pose_timestamp"))
        errors.append(abs(row["loss"]-old["loss"]))
    assert max(errors) <= .002 and len(set(r["camera_name"] for r in hist))==3
    last=checkpoint(s,done["step"])
    eval_proof=render(last,done["step"],engineering=True)
    write(path,dict(parent_sha256=PARENT_SHA,formal_updates=0,smoke_updates=len(hist),cold_replay_updates=len(second),
          parent_state_exact=exact_parent,anchor_state_exact=exact_anchor,max_replay_loss_error=max(errors),
          iteration_seconds=done["training_iteration_wall_seconds"],cuda_seconds=done["training_cuda_event_seconds"],
          peak_reserved_mib=max(r["memory_reserved_mib"] for r in hist),rendered_camera_images=3*len(eval_proof["frames"])))


def valid(marker):
    blob = marker.with_suffix("")
    record = read(marker)
    return (blob.is_file() and record["bytes"]==blob.stat().st_size and
            record["status"]=="COMPLETE_STATE_SAVED" and sha(blob)==record["sha256"])


def train(parent, start, target):
    dirs = sorted(RUN.glob(f"formal_{target:06}_r*"))
    ancestry = {parent.resolve():start}
    records = {}
    latest = parent
    for folder in dirs:
        if not (folder/"entry.json").is_file():
            continue
        info = read(folder/"entry.json")
        resume = Path(info["resume"]).resolve()
        assert info["mode"] == "formal" and info["until"] == target and info["parent_20k_sha256"] == PARENT_SHA
        assert resume in ancestry and ancestry[resume] == info["start_step"]
        if (folder/"steps.jsonl").is_file():
            records[folder] = rows(folder/"steps.jsonl")
        for marker in [*folder.glob("complete_*.pt.json"),*(folder/"rolling").glob("*.pt.json")]:
            if valid(marker):
                blob=marker.with_suffix("").resolve()
                ancestry[blob] = read(marker)["step"]
                if ancestry[blob]>ancestry[latest]:
                    latest=blob
    if ancestry[latest] < target:
        assert shutil.disk_usage(ROOT).free > 6*2**30, "Insufficient space for the next native save"
        folder = RUN / f"formal_{target:06}_r{len(dirs)+1:02}"
        slot()
        run_process(f"formal_{target:06}",[HERE/"entry.py","formal",latest,target,folder],folder)
        final=checkpoint(folder,target)
        records[folder]=rows(folder/"steps.jsonl")
    else:
        final=latest
    # Collect exactly the accepted history, including a potential interrupted prefix.
    hist=[]
    ptr=final
    end=target
    while end>start:
        folder=ptr.parent.parent if ptr.parent.name=="rolling" else ptr.parent
        entry=read(folder/"entry.json")
        segment=[r for r in records[folder] if entry["start_step"]<r["step"]<=end]
        assert [r["step"] for r in segment]==list(range(entry["start_step"]+1,end+1))
        hist=segment+hist
        end,ptr=entry["start_step"],Path(entry["resume"])
    assert end==start and ptr==parent and len(hist)==target-start
    assert all(r["raw"]%5!=4 and math.isfinite(r["loss"]) for r in hist)
    cams=Counter(r["camera_name"] for r in hist)
    assert len(cams)==3
    write(HERE/f"fit_{target}.json",dict(start=start,end=target,updates=len(hist),parent=str(parent),
          checkpoint=str(final),sha256=read(final.with_suffix(".pt.json"))["sha256"],camera_counts=cams,
          peak_reserved_mib=max(r["memory_reserved_mib"] for r in hist),
          iteration_seconds=sum(r["iteration_wall_seconds"] for r in hist)))
    return final


def decide(a,b):
    x,y=a["summary"],b["summary"]
    previous={(r["raw"],r["camera"]):r for r in a["heldout"]}
    paired=[]
    for r in b["heldout"]:
        old=previous[(r["raw"],r["camera"])]
        assert all(r[k]==old[k] for k in ("valid_pixels","valid_sha","gt_rgb_sha"))
        paired.append(r["psnr"]-old["psnr"])
    assert len(previous)==len(paired)==117
    delta={g:{m:y[g][m]-x[g][m] for m in ("psnr","ssim","mae")} for g in x}
    warnings=[g for g in x if g!="all" and delta[g]["psnr"] < -POLICY["camera_loss_db"]]
    p,q=a["probes"],b["probes"]
    if q["raw039_left_near_static_weight"]-p["raw039_left_near_static_weight"]>POLICY["near_weight_jump"] or q["raw039_left_mae"]-p["raw039_left_mae"]>POLICY["raw039_mae_jump"]:
        warnings.append("raw039 left occlusion")
    if p["raw054_right_psnr"]-q["raw054_right_psnr"]>POLICY["raw054_right_loss_db"]:
        warnings.append("raw054 right")
    for name in ("raw044_magenta","raw049_magenta"):
        old,new=p[name]["largest_pixels"],q[name]["largest_pixels"]
        if new>max(old*POLICY["color_area_growth_ratio"], old+POLICY["color_area_growth_pixels"]):
            warnings.append(name)
    useful=delta["all"]["psnr"]>=POLICY["psnr_gain_db"] or delta["all"]["ssim"]>=POLICY["ssim_gain"]
    if warnings:
        action="stop_for_regression_review"
    elif b["step"]==40000:
        action="stop_at_budget"
    elif b["step"]>=30000 and not useful:
        action="stop_small_gain"
    else:
        action="continue"
    return dict(previous_step=a["step"],step=b["step"],delta=delta,paired_psnr_improved=sum(d>0 for d in paired),
                measured_views=len(paired),warnings=warnings,action=action,useful_gain=useful)


def main():
    boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    state.update(controller_pid=os.getpid(),boot_id=boot,policy=POLICY,power_policy="KEEP_ON",power_actions=0,
                 parent_20k_sha256=PARENT_SHA,milestones=[],worker_pid=None)
    with (HERE/"controller.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            s=smoke()
            with (ROOT/"run.lock").open("a") as native:
                fcntl.flock(native,fcntl.LOCK_EX)
                assert sha(PARENT)==PARENT_SHA
                verify_smoke(s)
                parent,previous=PARENT,render(PARENT,20000)
                for target in (25000,30000,35000,40000):
                    path=train(parent,previous["step"],target)
                    current=render(path,target)
                    decision=decide(previous,current)
                    write(HERE/f"decision_{target}.json",decision)
                    state["milestones"].append(decision)
                    status("evaluated",last_formal_step=target)
                    if decision["action"]!="continue":
                        chosen=previous if (decision["warnings"] or (decision["delta"]["all"]["psnr"]<0 and decision["delta"]["all"]["ssim"]<=0)) else current
                        write(HERE/"selected.json",dict(step=chosen["step"],checkpoint=chosen["checkpoint"],
                              sha256=chosen["sha256"],decision=decision,policy=POLICY,power_policy="KEEP_ON"))
                        status("training_and_native_render_complete",selected_step=chosen["step"])
                        return
                    parent,previous=path,current
        except BaseException as e:
            status("requires_recovery",error=repr(e),worker_pid=None)
            traceback.print_exc()
            raise


if __name__=="__main__":
    main()
