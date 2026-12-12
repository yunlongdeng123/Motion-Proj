"""Frozen RGB-only SSDLite predictions on negatives, independent of matching labels."""
import os
import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
VIS=OUT.parent/"visual"
HERE=OUT.parents[1]/"streetworld_recam_20261212/loop"
sys.path.insert(0,str(VIS))
from continuity import Sensors,predictions,sha,read,write,cv2,np
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
cv2.setNumThreads(1)
CASES=("recam","brake","yield")


def cache(sensor,folder,case,start):
    rows={}
    for j in range(start,151):
        src=OUT/f"{folder}/{case}/{j:03d}_absent.png"
        im=cv2.imread(str(src))
        assert im.shape==(240,1248,3)
        ds=predictions(sensor.net,np.hsplit(im,3))
        rows[str(j)]=dict(sha=sha(src),detections=ds)
    write(OUT/f"pred/{folder}_{case}.json",dict(frames=rows,model=sensor.model_hash))
    print(folder,case,len(rows),flush=True)


if __name__=="__main__":
    s=Sensors()
    for folder in sys.argv[1:]:
        for case in CASES:
            cache(s,folder,case,111 if folder=="offline110" else 101)
