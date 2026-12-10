"""Publish the validated all-intra movie while native lossless frames are being mirrored."""
import json
from pathlib import Path
import subprocess
import sys

from deliver import MEDIA, ROOT, REPORT, digest, index, read_remote, write


def preview(step):
    tag=f"step_{step:06}"
    remote=ROOT/"media"/tag
    movie=read_remote(remote/"movie.json")
    native=read_remote(remote/"manifest.json")
    proof=json.loads(movie)
    manifest=json.loads(native)
    assert proof["step"]==manifest["step"]==step and proof["checkpoint_sha256"]==manifest["sha256"]
    assert proof["decoded"]==proof["native_triplets"]==199 and proof["size"]==[1440,320] and proof["fps"]==10
    assert proof["filename"]=="three_view_10hz.mp4" and proof["gop"]==1 and 0<proof["bytes"]<30_000_000
    folder=MEDIA/tag
    folder.mkdir(parents=True,exist_ok=True)
    video=folder/proof["filename"]
    if not (video.is_file() and digest(video.read_bytes())==proof["sha256"]):
        temp=folder/"preview.part.mp4"
        subprocess.run(["scp","-q","-o","BatchMode=yes","-o","ConnectTimeout=10",
            "wm-vgpu-1011:"+str(remote/proof["filename"]),str(temp)],check=True,timeout=420)
        assert temp.stat().st_size==proof["bytes"] and digest(temp.read_bytes())==proof["sha256"]
        temp.replace(video)
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
          "-show_entries","stream=width,height,avg_frame_rate,nb_read_frames,duration","-of","json",str(video)]))["streams"][0]
    assert [stream[k] for k in ("width","height","avg_frame_rate","nb_read_frames")]==[1440,320,"10/1","199"]
    write(REPORT/"continuation"/(tag+".json"),native)
    write(folder/"movie.json",movie)
    index()
    print(step,stream,flush=True)


if __name__=="__main__": preview(int(sys.argv[1]))
