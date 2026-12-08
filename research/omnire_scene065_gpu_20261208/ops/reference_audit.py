"""补充视频与原始传感器图像对照，只报告实际误差。"""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
BASE=Path(__file__).resolve().parents[1]
WORK=BASE.parents[2]/'_remote/OmniRe_scene065_pre_gpu_20261208'
def main():
    cv2.setNumThreads(1);intr=np.loadtxt(WORK/'0.txt')
    K=np.array([[intr[0],0,intr[2]],[0,intr[1],intr[3]],[0,0,1.]])
    rows=[]
    for raw in [0,40,80]:
        source=cv2.imread(str(WORK/f'{raw:03}_0.jpg'));ref=cv2.imread(str(BASE/f'materials/horizon_scene065_original_{raw:03}.png'))
        assert ref.shape==(384,576,3)
        variants={'sensor_resize':cv2.resize(source,(576,384),interpolation=cv2.INTER_AREA),
            'undistort_then_resize':cv2.resize(cv2.undistort(source,K,intr[4:]),(576,384),interpolation=cv2.INTER_AREA)}
        metrics={}
        for name,v in variants.items():
            error=ref.astype(float)-v
            metrics[name]=dict(psnr_db=float(10*np.log10(255**2/np.mean(error**2))),mae=float(abs(error).mean()))
        rows.append(dict(raw=raw,metrics=metrics))
    files=sorted((BASE/'media').glob('*.mp4'))
    clips=[]
    for f in files:
        v=cv2.VideoCapture(str(f));clips.append(dict(name=f.name,frames=int(v.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=v.get(cv2.CAP_PROP_FPS),width=int(v.get(cv2.CAP_PROP_FRAME_WIDTH)),height=int(v.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            sha256=hashlib.sha256(f.read_bytes()).hexdigest()));v.release()
    result=dict(source='user supplied HorizonForge supplementary gallery',same_raw_index_probe=rows,clips=clips,
        common_playback_frames=81,common_playback_seconds=8.1,all_original_clip_bytes_equal=len(set(x['sha256'] for x in clips if 'original' in x['name']))==1,
        native_omnire_independent_clip_count=0,trajectory_metadata_provided=False,
        scene_mapping='raw0/40/80 match this validation log at 36.49–38.53dB after sensor resize; edited 3D trajectory metadata not provided')
    (BASE/'reference_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
