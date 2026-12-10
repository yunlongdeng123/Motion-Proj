"""Run the released 121-frame video-to-video model, binding both videos to one selected checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from entry import HERE, ROOT, read, sha, write

BASE=ROOT.parent/"NovelView_video_priors_20261209"
sys.path.insert(0,str(BASE/"vendor/ReCamDriving/src"))


def run(pair, output, steps, restored=None):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from recamdriving.pipeline import ReCamDrivingPipeline, PipelineConfig
    from recamdriving.video import load_video_tensor,validate_video_pair,save_video
    package=read(pair)
    selected=read(HERE/"selected.json")
    assert package["checkpoint_sha256"]==selected["sha256"]
    for role in ("source","condition"):
        assert sha(Path(package[role]))==package[role+"_sha256"]
    assert package["case"] in ("keep","delete_a9_qwen")
    if package["case"]=="delete_a9_qwen":
        assert package["source_processing"]==package["condition_processing"]=="per_frame_qwen_with_visibility_corrected_mask"
        assert len(package["repair_manifest_sha256"])==64
    identity=dict(pair_sha=sha(pair),steps=steps,offset_m=1.0,seed=0,case=package["case"],
                  checkpoint_sha256=selected["sha256"],model_sha=sha(BASE/"weights/ReCamDriving.ckpt"),
                  vae_sha=sha(BASE/"weights/Wan2.1_VAE.pth"))
    source,condition=Path(package["source"]),Path(package["condition"])
    for info in validate_video_pair(source,condition):
        assert (info.frame_count,info.width,info.height,info.fps)==(121,832,480,10)
    output.mkdir(parents=True,exist_ok=True)
    proof=output/"result.json"
    if proof.exists():
        existing=read(proof)
        assert existing["identity"]==identity and sha(output/"result.mp4")==existing["video_sha256"]
        return
    torch.set_num_threads(4)
    p=ReCamDrivingPipeline.from_pretrained(BASE/"weights/ReCamDriving.ckpt",vae_path=BASE/"weights/Wan2.1_VAE.pth",device="cuda")
    native_forward=p.model.forward
    def observed(*args,**kwargs):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
            return native_forward(*args,**kwargs)
    p.model.forward=observed
    torch.cuda.synchronize()
    started=time.monotonic()
    with torch.inference_mode():
        if restored:
            assert read(restored/"result.json")["identity"]==identity
            frozen=restored/"engineering_encoded.pt"
            assert sha(frozen)==read(restored/"result.json")["encoded_sha256"]
            latents=torch.load(frozen,map_location="cpu",weights_only=True)
            a,b=(v.to("cuda",dtype=p.dtype) for v in latents)
        else:
            a=p.encode_video(load_video_tensor(source))
            b=p.encode_video(load_video_tensor(condition))
        assert all(tuple(v.shape)==(1,16,31,60,104) and torch.isfinite(v).all() for v in (a,b))
        encoded=None
        if steps==12 and not restored:
            f=output/"engineering_encoded.pt"
            torch.save([a.detach().cpu(),b.detach().cpu()],f)
            encoded=sha(f)
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        frames=p.generate_from_latents(a,b,1.0,config=PipelineConfig(num_inference_steps=steps,seed=0))
        end.record();end.synchronize()
    assert len(frames)==121 and all(f.size==(832,480) for f in frames)
    import numpy as np
    hashes=[hashlib.sha256(np.asarray(f.convert("RGB")).tobytes()).hexdigest() for f in frames]
    if restored:
        assert hashes==read(restored/"result.json")["frame_rgb_sha256"]
    save_video(frames,output/"result.mp4",fps=10)
    for i in range(40,80):
        frame_path=output/"evaluation"/f"raw{64+i:03}.png"
        frame_path.parent.mkdir(exist_ok=True)
        frames[i].save(frame_path)
    write(proof,dict(identity=identity,frame_rgb_sha256=hashes,encoded_sha256=encoded,
         video_sha256=sha(output/"result.mp4"),cuda_sampling_seconds=begin.elapsed_time(end)/1000.,
         wall_seconds=time.monotonic()-started,decoded_frames=121,evaluate=list(range(104,144)),restored_from=str(restored) if restored else None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair",type=Path);p.add_argument("output",type=Path);p.add_argument("steps",type=int,choices=[12,50])
    p.add_argument("--restore",type=Path)
    a=p.parse_args()
    run(a.pair,a.output,a.steps,a.restore)
