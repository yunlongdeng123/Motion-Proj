"""Run native Group C fixed-reference Qwen on the selected edit at both camera positions."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

from entry import HERE, ROOT, read, sha, write

FIXED=ROOT.parent/"S1_fixed_reference_108_complete_20261205"
PILOT=(104,119,143)
MODEL=Path("/root/autodl-tmp/models/Qwen/Qwen-Image-2.1")


def path_for(row):
    return f"{row['role']}/raw{row['raw']:03}.png"


def run(full=False,cold=False,dry=False,repetition=1):
    from motion_proj.worldsim_v9.reference_inference import run as infer
    selected=read(HERE/"selected.json")
    root=HERE/"video_pilot"/selected["sha256"][:16]
    bound=read(root/"inputs.json")
    assert bound["checkpoint_sha256"]==selected["sha256"]
    work=root/(("qwen_cold" if repetition==1 else f"qwen_cold_{repetition}") if cold else "qwen")
    work.mkdir(exist_ok=True)
    recipe=read(FIXED/"run/manifest.json")
    if not (work/"manifest.json").exists():
        template=next(j for j in recipe["jobs"] if j["group"]=="C" and j["layer"]=="static")
        joblist=[]
        ordered=sorted(bound["rows"],key=lambda r:(r["raw"] not in PILOT,r["raw"],r["role"]))
        if cold:
            offset=(repetition-1)%6
            ordered=ordered[offset:offset+1]
        for row in ordered:
            raw=row["raw"]
            original=root/row["names"]["static"]
            assert sha(original)==row["files"][row["names"]["static"]]
            primary="input/"+path_for(row)
            final="output/"+path_for(row)
            p=work/primary
            p.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(original) as img:
                resized=np.asarray(img.convert("RGB").resize((1536,886),Image.Resampling.LANCZOS))
                padded=np.pad(resized,((69,69),(0,0),(0,0)),mode="edge")
                Image.fromarray(padded).save(p,compress_level=2)
            joblist.append(dict(group="C",window="raw064_184",layer="static",raw=raw,role=row["role"],
                       primary=primary,prompt=template["prompt"],output=final,bypass=None,
                       geometry_sha256=bound["checkpoint_sha256"]))
        fixed=FIXED/"run"/recipe["references"]["static"]
        shutil.copyfile(fixed,work/"road_reference.png")
        write(work/"manifest.json",dict(jobs=joblist,model_recipe=recipe["model_recipe"],seed=recipe["seed"],
              num_inference_steps=recipe["num_inference_steps"],sampling=recipe["sampling"],references={"static":"road_reference.png"},
              fixed_reference_sha256=sha(fixed),native_inputs_sha256=sha(root/"inputs.json"),compose_after_prediction=False))
    manifest=read(work/"manifest.json")
    assert manifest["native_inputs_sha256"]==sha(root/"inputs.json")
    limit=1 if cold else (len(manifest["jobs"]) if full else 6)
    # The native inference runner limits new calls, so pass it exactly the chosen frame prefix on retries.
    allowed=manifest["jobs"][:limit]
    pending=sum(not (work/j["output"]).exists() for j in allowed)
    if pending or dry:
        infer(work,"C",pending if not dry else limit,model=MODEL,
              model_receipt=MODEL/"download_receipt_20261201.json",cap_gib=27,dry_run=dry)
    if dry:return
    records={(r["role"],r["raw"]):r for r in bound["rows"]}
    for job in allowed:
        row=records[job["role"],job["raw"]]
        predicted=work/job["output"]
        receipt=read(predicted.with_suffix(".json"))
        assert receipt["job"]==job and receipt["num_steps"]==40
        if cold:
            with Image.open(predicted) as a, Image.open(root/"qwen"/job["output"]) as b:
                assert a.tobytes()==b.tobytes()
            continue
        def image(name):
            with Image.open(root/row["names"][name]) as img: return np.asarray(img,dtype=np.float32)
        mask=image("mask")[:,:,None]/255
        static=image("static")
        delete=image("delete")
        with Image.open(predicted) as edited:
            assert edited.size==(1536,1024)
            corrected=edited.convert("RGB").crop((0,69,1536,955)).resize((832,480),Image.Resampling.LANCZOS)
            repaired=np.clip(delete+np.asarray(corrected)-static,0,255)
        if row["role"]=="source":
            assert sha(Path(row["reference_path"]))==row["reference_sha"]
            with Image.open(row["reference_path"]) as reference: background=np.asarray(reference.convert("RGB"),dtype=np.float32)
        else:
            background=delete
        protected=mask[:,:,0]==0
        result=np.rint(background+mask*(repaired-background)).clip(0,255).astype(np.uint8)
        assert np.array_equal(result[protected],background[protected])
        frame=root/"edited"/path_for(row)
        frame.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(result).save(frame,compress_level=3)
    write(work/("all_complete.json" if full else "pilot_complete.json"),dict(calls=len(allowed),cold_replay=cold,
          checkpoint_sha256=selected["sha256"],raws=sorted({j["raw"] for j in allowed}),
          source_and_target_separate=True,unchanged_outside_mask=not cold))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full",action="store_true");p.add_argument("--cold",action="store_true");p.add_argument("--dry-run",action="store_true")
    p.add_argument("--repetition",type=int,default=1)
    a=p.parse_args()
    run(a.full,a.cold,a.dry_run,a.repetition)
