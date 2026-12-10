"""Follow the selected model into a clean ReCam clip and the per-frame Qwen edit pilot."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from entry import HERE, ROOT, read, sha, write

BASE=ROOT.parent/"NovelView_video_priors_20261209"
FIXED=ROOT.parent/"S1_fixed_reference_108_complete_20261205"
DEST=HERE/"video_pilot"
DRIVE=Path("/root/autodl-tmp/envs/drivingeditor/bin/python")
QWEN=Path("/root/autodl-tmp/envs/qwen-image21/bin/python")
RECAM=BASE/"env/bin/python"
RAWS=list(range(64,185))


def state(phase,**extra):
    write(DEST/"state.json",dict(phase=phase,pid=os.getpid(),updated_unix=time.time(),power_policy="KEEP_ON",**extra))


def invoke(name,cmd,env=None):
    log=ROOT/"logs"/f"adaptive_video_{name}_{time.time_ns()}.log"
    with log.open("xb") as handle:
        proc=subprocess.Popen(list(map(str,cmd)),cwd=ROOT,stdin=subprocess.DEVNULL,stdout=handle,
                              stderr=subprocess.STDOUT,env=env or os.environ)
        state(name,worker_pid=proc.pid,log=str(log))
        if proc.wait():
            raise RuntimeError(f"{name} failed, see {log}")


def pair(root,edited):
    selected=read(HERE/"selected.json")
    inputs=read(root/"inputs.json")
    assert inputs["checkpoint_sha256"]==selected["sha256"]
    data={(r["role"],r["raw"]):r for r in inputs["rows"]}
    case="delete_a9_qwen" if edited else "keep"
    repaired={}
    if edited:
        assert read(root/"qwen/all_complete.json")["calls"]==242
        repair_path=root/"edited_visibility/comparison.json"
        repair=read(repair_path)
        assert repair["checkpoint_sha256"]==selected["sha256"] and repair["predictions_reused"]==242
        repaired={(f["role"],f["raw"]):f["sha256"] for f in repair["metrics"]}
        assert set(repaired)==set(data)
    target=root/"pairs"/case
    target.mkdir(parents=True,exist_ok=True)
    ffmpeg=subprocess.check_output([str(RECAM),"-c","import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"],text=True).strip()
    result=dict(case=case,checkpoint_sha256=selected["sha256"],raw=RAWS,fps=10,offset_m=1)
    if edited:
        result["repair_manifest_sha256"]=sha(repair_path)
    for role,key in (("source","source"),("target","condition")):
        folder=target/role
        folder.mkdir(exist_ok=True)
        for raw in RAWS:
            row=data[(role,raw)]
            if edited:
                path=root/"edited_visibility"/role/f"raw{raw:03}.png"
                assert sha(path)==repaired[role,raw]
            elif role=="source":
                path=Path(row["reference_path"])
                assert sha(path)==row["reference_sha"]
            else:
                path=root/row["names"]["keep"]
                assert sha(path)==row["files"][row["names"]["keep"]]
            ref=folder/f"raw{raw:03}.png"
            if not ref.exists(): ref.symlink_to(path.resolve(strict=True))
            assert ref.resolve(strict=True)==path.resolve(strict=True)
        video=target/f"{key}.mp4"
        temp=target/f"{key}.building.mp4"
        invoke("encode_"+case+"_"+key,[ffmpeg,"-v","error","-y","-framerate","10","-start_number","64","-i",
               folder/"raw%03d.png","-frames:v","121","-c:v","libx264rgb","-crf","0","-pix_fmt","rgb24",
               "-threads","3","-movflags","+faststart",temp])
        temp.replace(video)
        result[key]=str(video)
        result[key+"_sha256"]=sha(video)
        result[key+"_processing"]="per_frame_qwen_with_visibility_corrected_mask" if edited else ("actual" if role=="source" else "native_keep")
    path=target/"pair.json"
    write(path,result)
    return path


def recam(root,edited):
    binding=pair(root,edited)
    case=read(binding)["case"]
    runs=root/"recam"/case
    smoke=root/"recam/keep/engineering"
    if not edited:
        invoke("recam_smoke",[RECAM,HERE/"recam_pass.py",binding,smoke,12])
        duration=read(smoke/"result.json")["cuda_sampling_seconds"]
        i=0
        while not i or duration<600:
            i+=1
            replay=runs/f"cold_replay_{i}"
            invoke(f"recam_cold_{i}",[RECAM,HERE/"recam_pass.py",binding,replay,12,"--restore",smoke])
            duration+=read(replay/"result.json")["cuda_sampling_seconds"]
        write(runs/"smoke_passed.json",dict(iteration_seconds=duration,cold_replays=i,exact_decoded_frames=121))
    assert read(smoke.parent/"smoke_passed.json")["iteration_seconds"]>=600
    invoke("recam_"+case+"_50",[RECAM,HERE/"recam_pass.py",binding,runs/"formal50",50])


def qwen(root,full):
    environment={**os.environ,"PYTHONPATH":os.pathsep.join(str(p) for p in
             (FIXED/"code",ROOT.parent/"S1_qwen_probe_20261201/compat",ROOT.parent/"S1_qwen_probe_20261201/runtime")),
             "HF_HUB_OFFLINE":"1","PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1",
             "TOKENIZERS_PARALLELISM":"false","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True","OMP_NUM_THREADS":"4"}
    cmd=[QWEN,"-Bu",HERE/"qwen_frames.py"]
    if full:
        assert read(root/"qwen_smoke.json")["real_inference_seconds"]>=600
        invoke("qwen_complete_context",[*cmd,"--full"],environment)
        return
    invoke("qwen_call_preflight",[*cmd,"--dry-run"],environment)
    invoke("qwen_six_pilot_frames",cmd,environment)
    def inference_seconds(folder):
        receipts=[read(p) for p in (folder/"output").glob("*/*.json")]
        assert receipts and all(r["status"]=="prediction_complete" and r["num_steps"]==40 for r in receipts)
        return sum(r["seconds"] for r in receipts)
    seconds=inference_seconds(root/"qwen")
    count=0
    while not count or seconds<600:
        count+=1
        invoke("qwen_cold_replay",[*cmd,"--cold","--repetition",count],environment)
        folder=root/("qwen_cold" if count==1 else f"qwen_cold_{count}")
        seconds+=inference_seconds(folder)
    write(root/"qwen_smoke.json",dict(pilot_calls=6,cold_exact_replays=count,real_inference_seconds=seconds))


def main(expand):
    DEST.mkdir(exist_ok=True)
    with (DEST/"controller.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            state("waiting_for_selected_s1")
            while not (HERE/"selected.json").exists():
                time.sleep(45)
            selected=read(HERE/"selected.json")
            root=DEST/selected["sha256"][:16]
            with (ROOT/"run.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                while subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():
                    state("waiting_for_available_gpu");time.sleep(20)
                invoke("render_selected_video_inputs",[DRIVE,HERE/"video_inputs.py"])
                if expand:
                    pilot=root/"edited_visibility_pilot/comparison.json"
                    review=read(root/"edited_visibility_pilot/review.json")
                    assert review["passed"] and review["checkpoint_sha256"]==selected["sha256"] and review["pilot_sha256"]==sha(pilot)
                    invoke("render_edit_visibility",[DRIVE,HERE/"edit_visibility.py","--full"])
                    qwen(root,True)
                    invoke("apply_edit_visibility",[DRIVE,HERE/"repair_edit_mask.py","--full"])
                    recam(root,True)
                    state("edited_recam_clip_complete",root=str(root))
                else:
                    recam(root,False)
                    qwen(root,False)
                    state("clean_recam_and_qwen_pilot_ready_for_image_review",root=str(root),raws=[104,119,143])
        except Exception as e:
            state("requires_recovery",error=repr(e))
            raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expand-reviewed-edit",action="store_true")
    main(p.parse_args().expand_reviewed_edit)
