"""Encode the 199 validated triplets as a single all-intra 10 Hz review movie."""
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
from entry import HERE, read, sha, write


def encode(step):
    folder=HERE/"media"/f"step_{step:06}"
    m=read(folder/"manifest.json")
    assert m["step"]==step and [r["raw"] for r in m["frames"]]==list(range(199))
    for raw,r in enumerate(m["frames"]):
        assert r["file"]==f"raw{raw:03}.png" and sha(folder/r["file"])==r["sha256"]
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    tmp=folder/"three_view.building.mp4"
    final=folder/"three_view_10hz.mp4"
    subprocess.run([exe,"-nostdin","-v","error","-y","-framerate","10","-start_number","0","-i",str(folder/"raw%03d.png"),
          "-frames:v","199","-c:v","libx264","-crf","17","-g","1","-pix_fmt","yuv420p",
          "-threads","3","-movflags","+faststart",str(tmp)],check=True)
    md5=subprocess.check_output([exe,"-nostdin","-v","error","-i",str(tmp),"-f","framemd5","-"]).decode().splitlines()
    assert sum(line.startswith("0,") for line in md5)==199
    tmp.replace(final)
    write(folder/"movie.json",dict(step=step,checkpoint_sha256=m["sha256"],filename=final.name,sha256=sha(final),
          bytes=final.stat().st_size,native_triplets=199,decoded=199,fps=10,size=[1440,320],gop=1))


if __name__=="__main__":encode(int(sys.argv[1]))
