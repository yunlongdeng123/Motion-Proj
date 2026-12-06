"""Small, framework-free helpers for the isolated alignment experiment."""
import hashlib, json, os, time
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get('ALIGN_ROOT', '/root/autodl-tmp/_wsjob/hugsim_alignment_20261206'))
MV = Path('/root/autodl-tmp/_wsjob/s1_multiview_a9_20261204')
OLD = Path('/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203')
CODE = Path(__file__).resolve().parent
RECORD = Path('/root/autodl-tmp/datasets/waymo_v1_4_3/individual_files/validation/segment-15021599536622641101_556_150_576_150_with_camera_labels.tfrecord')
def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def power_policy():
    p=ROOT/'queue/power_policy.json'
    return json.loads(p.read_text())['power_policy'] if p.exists() else 'KEEP_ON'
def angle(a):return np.arctan2(np.sin(a),np.cos(a))
def rigid(x=0.,y=0.,z=0.,yaw=0.):
    c,s=np.cos(yaw),np.sin(yaw);T=np.eye(4);T[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]];T[:3,3]=[x,y,z];return T

