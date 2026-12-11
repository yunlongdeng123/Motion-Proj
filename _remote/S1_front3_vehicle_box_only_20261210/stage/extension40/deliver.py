"""Mirror only the rendered triplets and light metrics, and publish frame-exact playback locally."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import time

from PIL import Image

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
sys.path.insert(0,str(STAGE/"ops"))
from fetch_paired import bounded_path, link_directory, read_remote, SSH, write

NAME=STAGE.parent.name
WORK=STAGE.parents[2]
ABC=WORK/"deliverables/editable_abc_20261128/evaluation_ABC"
REPORT=WORK/"deliverables/research"/NAME
ROOT=PurePosixPath("/root/autodl-tmp/_wsjob")/NAME/"extension40"
D=Path("D:/worldsim_artifacts")/NAME
MEDIA=D/"three_view"
LINK="s1_three_view_media"
CAMS=("CAM_FRONT_LEFT","CAM_FRONT","CAM_FRONT_RIGHT")
HOLDOUT=list(range(4,199,5))
STEPS=(20000,25000,30000,35000,40000)


def read(path):
    return json.loads(path.read_bytes())


def emit(path,obj):
    write(path,(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf8"))


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def bootstrap():
    link_directory(MEDIA,ABC/LINK)
    for name,is_reference in (("truth_holdout",True),("s1_20k_holdout",False)):
        dest=MEDIA/name
        dest.mkdir(exist_ok=True)
        for raw in HOLDOUT:
            path=dest/f"raw{raw:03}.png"
            if path.is_file():
                continue
            strip=Image.new("RGB",(1440,320))
            for index,cam in enumerate(CAMS):
                suffix="_gt" if is_reference else ""
                with Image.open(D/"step_020000/trial"/f"{raw:03}_{cam}{suffix}.png") as rgb:
                    assert rgb.size==(480,320) and rgb.mode=="RGB"
                    strip.paste(rgb,(480*index,0))
            buffer=io.BytesIO()
            strip.save(buffer,format="PNG",compress_level=3)
            write(path,buffer.getvalue())


def fetch(step,manifest):
    folder=f"step_{step:06}"
    target=MEDIA/folder
    target.mkdir(exist_ok=True)
    frames=manifest["frames"]
    assert manifest["cameras"]==list(CAMS) and manifest["size"]==[1440,320]
    assert manifest["fps"]==10 and not manifest["engineering"] and manifest["step"]==step
    assert [r["raw"] for r in frames]==list(range(199)) and len(manifest["heldout"])==117
    assert all(r["file"]==f"raw{r['raw']:03}.png" and 0<r["bytes"]<2000000 for r in frames)
    missing={r["file"]:r for r in frames if not (target/r["file"]).is_file() or digest((target/r["file"]).read_bytes())!=r["sha256"]}
    if missing:
        cmd=f"cd {bounded_path(ROOT/'media'/folder)} && tar -cf - --no-recursion --verbatim-files-from -T -"
        with subprocess.Popen([*SSH,cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
            proc.stdin.write(("\n".join(missing)+"\n").encode("ascii"))
            proc.stdin.close()
            seen=set()
            with tarfile.open(fileobj=proc.stdout,mode="r|") as archive:
                for item in archive:
                    assert item.name in missing and item.name not in seen and item.isfile()
                    spec=missing[item.name]
                    assert item.size==spec["bytes"]
                    blob=archive.extractfile(item).read()
                    assert digest(blob)==spec["sha256"]
                    with Image.open(io.BytesIO(blob)) as image:
                        assert image.size==(1440,320) and image.mode=="RGB" and image.format=="PNG"
                        image.load()
                    write(target/item.name,blob)
                    seen.add(item.name)
            assert not proc.stdout.read().strip(b"\x00") and proc.wait(timeout=60)==0 and seen==set(missing)
    video=target/"three_view_10hz.mp4"
    if not video.exists():
        temp=target/"three_view_10hz.building.mp4"
        subprocess.run(["ffmpeg","-v","error","-y","-framerate","10","-start_number","0","-i",
                        str(target/"raw%03d.png"),"-frames:v","199","-c:v","libx264","-crf","17","-g","1",
                        "-pix_fmt","yuv420p","-movflags","+faststart","-threads","3",str(temp)],check=True)
        temp.replace(video)
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
          "-show_entries","stream=width,height,avg_frame_rate,nb_read_frames,duration","-of","json",str(video)]))["streams"][0]
    assert [probe["width"],probe["height"],probe["nb_read_frames"],probe["avg_frame_rate"]]==[1440,320,"199","10/1"]
    assert abs(float(probe["duration"])-19.9)<1e-5
    # Cross-check fitted-to-held-out orientation and synchronization against independent archived 20K RGB.
    if step==20000:
        for raw in HOLDOUT:
            n=f"raw{raw:03}.png"
            with Image.open(target/n) as a, Image.open(MEDIA/"s1_20k_holdout"/n) as b:
                assert a.tobytes()==b.tobytes()
    emit(REPORT/"continuation"/f"{folder}.json",manifest)
    emit(target/"verified.json",dict(step=step,checkpoint_sha256=manifest["sha256"],rgb_triplets=199,
          video_sha256=digest(video.read_bytes()),video=probe))


def index():
    best=[]
    def option(key,label,raw,folder,video=False,video_only=False):
        base=LINK+"/"+folder
        return dict(key=key,label=label,raw=raw,folder=base,video=base+"/three_view_10hz.mp4" if video else None,videoOnly=video_only)
    base=read(REPORT/"step_020000/delivery_analysis.json")["mean_valid_psnr"]
    history_path=REPORT/"continuation/historical_scores.json"
    history=read(history_path) if history_path.is_file() else {}
    values=[]
    for step in (5000,10000):
        if str(step) in history:
            item=history[str(step)]["summary"]
            values.append(dict(label=f"{step//1000}K",psnr=[item[g]["psnr"] for g in (*CAMS,"all")],ssim=item["all"]["ssim"]))
        elif step==10000:
            values.append(dict(label="10K",psnr=[base[g]["control_db"] for g in (*CAMS,"all")],ssim=None))
    for step in STEPS:
        folder=f"step_{step:06}"
        label=f"车辆框版 S1 · {step//1000}K"
        exact=(MEDIA/folder/"verified.json").is_file()
        if exact or (MEDIA/folder/"movie.json").is_file():
            data=read(REPORT/"continuation"/f"{folder}.json")
            scores=data["summary"]
            best.append(option(str(step),label,list(range(199)),folder,True,not exact))
            values.append(dict(label=f"{step//1000}K",psnr=[scores[g]["psnr"] for g in (*CAMS,"all")],ssim=scores["all"]["ssim"]))
        elif step==20000:
            best.append(option(str(step),label+" · 留出",HOLDOUT,"s1_20k_holdout"))
            ssim=history.get("20000",{}).get("summary",{}).get("all",{}).get("ssim")
            values.append(dict(label="20K",psnr=[base[g]["trial_db"] for g in (*CAMS,"all")],ssim=ssim))
    preferred=best[-1]["key"]
    selected=REPORT/"continuation/selected.json"
    if selected.is_file() and str(read(selected)["step"]) in {s["key"] for s in best}:
        preferred=str(read(selected)["step"])
        portable=MEDIA/f"step_{int(preferred):06}"/"three_view_preview.mp4"
        if portable.is_file():
            next(s for s in best if s["key"]==preferred)["portableVideo"]=f"{LINK}/{portable.parent.name}/{portable.name}"
    best.reverse()
    best.append(option("actual","实拍 · 留出",HOLDOUT,"truth_holdout"))
    payload=json.dumps(dict(preferred=preferred,series=best,metrics=values),ensure_ascii=False,allow_nan=False)
    write(ABC/"s1_three_view_data.js",("window.S1ThreeView = "+payload+";\n").encode("utf8"))


def snapshot():
    code="""import json,pathlib
p=pathlib.Path.cwd()
s=json.loads((p/'state.json').read_bytes())
d=pathlib.Path(s['active_run'])/'status.json' if s.get('active_run') else None
if d and d.is_file():
 r=json.loads(d.read_bytes()); s['last_observation']={k:r.get(k) for k in ('step','loss','camera_name','memory_reserved_mib')}
print(json.dumps(dict(state=s,media=[int(m.parent.name[5:]) for m in (p/'media').glob('step_*/manifest.json')],small=[x.name for x in p.glob('*.json')],video=[x.name for x in (p/'video_pilot').glob('*.json')])) )"""
    packed=base64.b64encode(code.encode()).decode()
    command=f"cd {bounded_path(ROOT)} && /usr/bin/python3 -c \"import base64;exec(base64.b64decode('{packed}'))\""
    raw=subprocess.check_output([*SSH,command],stdin=subprocess.DEVNULL,timeout=40)
    return json.loads(raw)


def tick(metadata_only=False):
    info=snapshot()
    status=info["state"]
    emit(REPORT/"continuation/state.json",status)
    active=status.get("last_observation",{})
    stream=dict(phase=status["phase"],step=active.get("step"),latest=status.get("last_formal_step",20000))
    write(ABC/"s1_three_view_status.js",("window.S1ThreeViewStatus = "+json.dumps(stream)+";\n").encode())
    history=REPORT/"continuation/historical_scores.json"
    if not history.exists() and "historical_scores.json" in info["small"]:
        blob=read_remote(ROOT/"historical_scores.json",optional=True)
        if blob:
            write(history,blob)
    for name in ("smoke_passed","formal_start","decision_25000","decision_30000","decision_35000","decision_40000","selected"):
        path=REPORT/"continuation"/(name+".json")
        if not path.is_file() and (name+".json") in info["small"]:
            write(path,read_remote(ROOT/(name+".json")))
    for name in ("route","state"):
        path=REPORT/"continuation"/("video_"+name+".json")
        if (name=="state" or not path.exists()) and (name+".json") in info["video"]:
            write(path,read_remote(ROOT/"video_pilot"/(name+".json")))
    if not metadata_only:
        for step in info["media"]:
            folder=f"step_{step:06}"
            if step not in STEPS or (MEDIA/folder/"verified.json").exists():
                continue
            if not (MEDIA/folder/"movie.json").exists():
                remote_dir=bounded_path(ROOT/"media"/folder)
                scope=bounded_path(ROOT)
                command=(f"test -f {remote_dir}/movie.json || "
                    f"/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209/env/bin/python -B {scope}/encode_movie.py {step}")
                subprocess.run([*SSH,command],stdin=subprocess.DEVNULL,check=True,timeout=210)
                from preview import preview
                preview(step)
            fetch(step,json.loads(read_remote(ROOT/"media"/folder/"manifest.json")))
            index()
            print("Published native three-view sequence",step,flush=True)
    return status["phase"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap",action="store_true")
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--status",action="store_true")
    args=parser.parse_args()
    bootstrap()
    index()
    if not args.bootstrap:
        while True:
            try:
                phase=tick(args.status)
                index()
                if args.status:
                    break
                completed=[s for s in STEPS if (MEDIA/f"step_{s:06}"/"verified.json").is_file()]
                label=("selected" if phase=="training_and_native_render_complete" else
                       ("native_20k" if completed==[20000] else f"{completed[-1]//1000}k") if completed else "launch")
                receipt=REPORT/"continuation"/("git_"+label+".json")
                if not receipt.exists() and (REPORT/"continuation/historical_scores.json").exists():
                    subprocess.run([sys.executable,"-B",str(HERE/"browser.py")],check=True,timeout=210)
                    subprocess.run([sys.executable,"-B",str(HERE/"publish.py"),label],check=True,timeout=400)
                if phase=="training_and_native_render_complete" or not args.watch:
                    break
            except Exception as err:
                if not args.watch: raise
                print(type(err).__name__,str(err),flush=True)
            time.sleep(60)
