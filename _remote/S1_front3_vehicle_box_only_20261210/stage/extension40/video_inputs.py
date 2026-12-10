"""Bind selected S1 weights to the two video routes and render the matched front-camera pilot."""
import argparse
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from entry import HERE, ROOT, read, sha, write

BASE=ROOT.parent/"NovelView_video_priors_20261209"
FIXED=ROOT.parent/"S1_fixed_reference_108_complete_20261205"
TRI=("CAM_FRONT_LEFT","CAM_FRONT","CAM_FRONT_RIGHT")
RAWS=list(range(64,185))
UUID="NTjq-OhZ_97OMJ4xwJAxXg"
DEST=HERE/"video_pilot"


def inspect():
    cfg=read(ROOT/"config_C.json")
    file=Path(cfg["front3_views"])
    assert sha(file)==cfg["front3_views_sha256"]
    views={(v["raw"],v["camera"]):v for v in read(file)}
    source_rows={r["raw"]:r for r in read(BASE/"prepared/source_frames.json")}
    qfile=BASE/"prepared/target_queries.json"
    assert sha(qfile)=="fcb1d3405c215ef7f955a998e6c5b0229d7437a67640c8cf19a602f595189a56"
    queries={r["raw"]:r for r in read(qfile)["queries"] if r["case"]=="right+1"}
    track={r["raw"]:r for r in read(BASE/"prepared/target_track_projections.json") if r["case"]=="right+1"}
    assert set(queries)==set(RAWS)==set(track)
    sys.path.insert(0,str(BASE/"ops"))
    import prepare_scene_cpu as dataset
    _,instances=dataset.inputs()
    actor=instances["3"]
    assert actor["id"]==UUID
    by_raw={}
    for raw in RAWS:
        v=views[raw,"CAM_FRONT"]
        q=queries[raw]
        real=source_rows[raw]
        assert v["timestamp_s"]==q["timestamp_s"]==real["timestamp_s"]
        assert q["K"]==real["K"] and (q["width"],q["height"])==(832,480)
        assert sha(Path(real["path"]))==real["sha256"] and track[raw]["target_track_uuid"]==UUID
        pose=np.asarray(v["T_source_world_from_camera"])
        target=np.asarray(q["T_source_world_from_camera"])
        assert np.allclose(pose[:3,:3],target[:3,:3],atol=1e-7,rtol=0)
        delta=target[:3,3]-pose[:3,3]
        relative={cam:(np.asarray(views[raw,cam]["T_source_world_from_camera"])[:3,:3].T@delta).tolist() for cam in TRI}
        assert np.linalg.norm(relative["CAM_FRONT"]-np.array([1,0,0]))<.01
        corners=dataset.box_at(actor,raw)
        box=dataset.project(corners,pose,np.asarray(q["K"])) if corners is not None else None
        by_raw[raw]=dict(K=q["K"],pose0=pose.tolist(),pose1=target.tolist(),real=real["path"],real_sha=real["sha256"],
            native_time=v["model_timestamp"],time_s=v["timestamp_s"],relative_cam_xyz=relative,
            source_box=box,target_box=track[raw]["expected_projection"])
    archive=read(FIXED/"run/manifest.json")
    assert archive["num_inference_steps"]==40 and archive["seed"]==42
    repofile=Path("/root/autodl-tmp/models/Qwen/Qwen-Image-2.1/download_receipt_20261201.json")
    receipt=read(repofile)
    assert receipt["complete"] and receipt["revision"]==archive["model_recipe"]["revision"]
    model=BASE/"weights/ReCamDriving.ckpt"
    vae=BASE/"weights/Wan2.1_VAE.pth"
    assert model.is_file() and vae.is_file()
    import subprocess
    vendor=BASE/"vendor/ReCamDriving"
    rev=subprocess.check_output(["git","-C",str(vendor),"rev-parse","HEAD"],text=True).strip()
    assert rev.startswith("f4ef01ed") and not subprocess.check_output(["git","-C",str(vendor),"status","--porcelain"])
    DEST.mkdir(exist_ok=True)
    proof=dict(native_three_view_times=list(range(199)),pilot_camera="CAM_FRONT",context=RAWS,
        evaluate=list(range(104,144)),fps=10,native_recam_steps=50,offset_m=1,recam_vendor=rev,
        qwen_model=receipt["repo"],qwen_revision=receipt["revision"],qwen_steps=40,qwen_seed=42,
        camera_queries_sha256=sha(qfile),views_sha256=sha(file),scene="scene-065",target_track=UUID,
        native_actor_id=10,dataset_instance=3,raw119_camera_displacements=by_raw[119]["relative_cam_xyz"],
        clean_route=["actual reference at source","selected S1 keep condition at target","ReCamDriving"],
        edited_route=["selected S1 deletion at source and target","per-frame Qwen on independent static layers",
                      "local replacement with surviving actors protected","edited reference and edited target condition","ReCamDriving"],
        side_view_note="The synchronized native viewer uses the rigid rig. Public ReCam camera conditioning supports a scalar camera-X displacement; a shared vehicle offset has longitudinal components in the side camera frames.")
    write(DEST/"route.json",proof)
    return by_raw,archive


def scaled_camera(base, query, pose, transform, scale):
    import torch
    from utils.graphics_utils import getProjectionMatrixCenterShift
    world=transform@np.asarray(pose)
    world[:3,:3]/=scale
    view=np.linalg.inv(world)
    cam=copy.copy(base)
    cam.R,cam.T=view[:3,:3].T.copy(),view[:3,3].copy()
    cam.image_width,cam.image_height=832,480
    cam.resolution=(832,480)
    k=np.asarray(query["K"])
    cam.fx,cam.fy,cam.cx,cam.cy=k[0,0],k[1,1],k[0,2],k[1,2]
    cam.FoVx,cam.FoVy=2*np.arctan(832/(2*cam.fx)),2*np.arctan(480/(2*cam.fy))
    cam.world_view_transform=torch.tensor(view.T.copy(),device="cuda",dtype=torch.float32)
    cam.c2w=torch.tensor(world,device="cuda",dtype=torch.float32)
    cam.camera_center=cam.c2w[:3,3].contiguous()
    cam.projection_matrix=getProjectionMatrixCenterShift(cam.znear,cam.zfar,cam.cx,cam.cy,cam.fx,cam.fy,832,480).T.cuda()
    cam.full_proj_transform=cam.world_view_transform@cam.projection_matrix
    y,x=torch.meshgrid(torch.arange(480,device="cuda"),torch.arange(832,device="cuda"),indexing="ij")
    cam.grid=torch.stack((x,y),-1).float()
    assert abs(cam.timestamp-query["native_time"])<1e-8
    return cam


def save(path, array):
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(array).save(path,compress_level=3)


def prepare():
    records,archive=inspect()
    import torch
    sys.path.insert(0,str(ROOT/"review"))
    from screen_geometry import DIAG,STANDARD,load_pinned
    audit,native=load_pinned("vid_audit",DIAG),load_pinned("vid_rgb",STANDARD)
    selected=read(HERE/"selected.json")
    checkpoint=Path(selected["checkpoint"])
    assert sha(checkpoint)==selected["sha256"] and read(checkpoint.with_suffix(".pt.json"))["step"]==selected["step"]
    base=DEST/selected["sha256"][:16]
    base.mkdir(exist_ok=True)
    if (base/"inputs.json").exists():
        manifest=read(base/"inputs.json")
        assert manifest["checkpoint_sha256"]==selected["sha256"] and len(manifest["rows"])==242
        for r in manifest["rows"]:
            assert all(sha(base/p)==v for p,v in r["files"].items())
        return
    rows=[]
    with TemporaryDirectory(dir=ROOT/"tmp") as tmp:
        scratch=Path(tmp)
        train,isolated,transform=audit.frozen_runtime(ROOT,scratch)
        out=scratch/"setup"
        out.mkdir()
        cli=SimpleNamespace(method="SH",phase="formal",output=str(out),until=selected["step"],resume=str(checkpoint),
            shared=False,min_seconds=0,shadow_geometry="R",shadow_objective="domain",evaluate_only=True,full_interface=False,checkpoint_only=True)
        with isolated:
            _,bundle,_,counters,_,step,_=train.setup(cli,out,write_restore_probe=False)
        assert counters["optimizer_updates"]==step==selected["step"]
        bundle.set_step(step)
        for model in (bundle.static,bundle.dynamic): model.optimizer.state.clear()
        with torch.no_grad():
            native_ref=bundle.scene.get_physical(119,"CAM_FRONT")
            original=native.rgb(bundle.render(native_ref,aux=False)["render"])
            with Image.open(HERE/"media"/f"step_{step:06}"/"raw119.png") as im:
                assert np.array_equal(original,np.asarray(im.crop((480,0,960,320))))
            for raw in RAWS:
                query=records[raw]
                physical=bundle.scene.get_physical(raw,"CAM_FRONT")
                for role,pose_key,box_key in (("source","pose0","source_box"),("target","pose1","target_box")):
                    cam=scaled_camera(physical,query,query[pose_key],transform,bundle.scale)
                    keep=bundle.render(cam,aux=False)
                    deleted=bundle.render(cam,delete=10,aux=True)
                    owner=4+1+train.ACTORS.index(10)
                    assert float(deleted["feature"][owner].amax())<1e-6
                    a9=keep["feature"][owner].cpu().numpy()
                    other=deleted["feature"][5:].sum(0).cpu().numpy()
                    rgb=native.rgb(keep["render"])
                    after=native.rgb(deleted["render"])
                    static=native.rgb(deleted["render_s"])
                    box=query[box_key]
                    footprint=a9>.02
                    if box is not None:
                        x,y,x1,y1=box["canvas_bbox"]
                        footprint[max(0,int(y)):min(480,int(np.ceil(y1))+1),max(0,int(x)):min(832,int(np.ceil(x1))+1)]=True
                    footprint |= np.abs(rgb.astype(np.int16)-after).max(axis=2)>8
                    # The full independent static image is given to Qwen. Only the edit domain
                    # can be written back. Native joint actor weights protect foreground occluders.
                    alpha=cv2.GaussianBlur(cv2.dilate(footprint.astype(np.float32),np.ones((7,7),np.uint8)),(7,7),1.5)
                    alpha*=np.clip(1-other,0,1)
                    alpha[other>.95]=0
                    prefix=f"{role}/raw{raw:03}"
                    names={k:f"{prefix}_{k}.png" for k in ("keep","delete","static","mask")}
                    for key,val in (("keep",rgb),("delete",after),("static",static),("mask",np.rint(alpha*255).astype(np.uint8))):
                        save(base/names[key],val)
                    rows.append(dict(raw=raw,role=role,box=box,names=names,files={p:sha(base/p) for p in names.values()},
                                reference_path=query["real"],reference_sha=query["real_sha"],mask_pixels=int((alpha>.01).sum())))
    write(base/"inputs.json",dict(checkpoint_sha256=selected["sha256"],step=selected["step"],rows=rows,
          route_sha256=sha(DEST/"route.json"),renderer_sha256=sha(Path(__file__)),optimizer_updates=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight",action="store_true")
    if p.parse_args().preflight: inspect()
    else: prepare()
