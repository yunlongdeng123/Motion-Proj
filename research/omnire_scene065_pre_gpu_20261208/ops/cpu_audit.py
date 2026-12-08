"""官方格式独立检查；不创建高斯、不运行神经网络。"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import hashlib,json,sys
import numpy as np
import cv2
from PIL import Image
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208')
DATA=ROOT/'data/processed/validation/065'
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def main():
    cv2.setNumThreads(1)
    ready=json.loads((ROOT/'data_ready.json').read_text())
    assert ready['context_id']=='15021599536622641101_556_150_576_150'
    counts={};lidar_rows=[];pose_errors=[];manifest=[]
    patterns={'images':'images/*.jpg','lidar':'lidar/*.bin','ego_pose':'ego_pose/*.txt','sky':'sky_masks/*.png',
              'mask_all':'dynamic_masks/all/*.png','mask_human':'dynamic_masks/human/*.png','mask_vehicle':'dynamic_masks/vehicle/*.png'}
    for name,pattern in patterns.items():
        files=sorted(DATA.glob(pattern));counts[name]=len(files)
        expected=995 if name.startswith('mask') or name=='images' else 597 if name=='sky' else 199
        assert len(files)==expected,(name,len(files),expected)
        for p in files:
            if p.suffix in ['.jpg','.png']:
                with Image.open(p) as im:
                    cam=int(p.stem.split('_')[-1]);expected_size=(1920,1280) if cam<3 else (1920,886)
                    assert im.size==expected_size,(str(p),im.size,expected_size)
                    if p.suffix=='.png':
                        pixels=np.asarray(im);assert ((pixels==0)|(pixels==255)).all()
                with Image.open(p) as im:im.verify()
            elif p.suffix=='.bin':
                a=np.fromfile(p,np.float32).reshape(-1,14);assert np.isfinite(a).all()
                assert (a[:,6:9]==0).all() and (a[:,9]==-1).all()
                lidar_rows.append(dict(raw=int(p.stem),points=len(a),xmin=float(a[:,3].min()),xmax=float(a[:,3].max())))
            else:
                t=np.loadtxt(p);assert t.shape==(4,4);assert np.isfinite(t).all()
                pose_errors.append(float(abs(t[:3,:3].T@t[:3,:3]-np.eye(3)).max()))
            manifest.append(dict(path=str(p.relative_to(DATA)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    assert max(pose_errors)<1e-6
    info=json.loads((DATA/'instances/instances_info.json').read_text());actors=[]
    for k,v in info.items():
        f=v['frame_annotations'];poses=np.array(f['obj_to_world']);ts=f['frame_idx']
        actors.append(dict(dataset_id=int(k),track_id=v['id'],class_name=v['class_name'],frames=len(ts),
            first=min(ts),last=max(ts),path_length_m=float(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1).sum())))
    a9=[v for v in actors if v['track_id']=='NTjq-OhZ_97OMJ4xwJAxXg'];assert len(a9)==1
    frames=json.loads((ROOT/'records/frames.json').read_text());times=np.array([f['timestamp_us'] for f in frames]);assert (np.diff(times)>0).all()
    old=json.loads(Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206/prepared/views.json').read_text())
    offsets=[]
    for v in old:
        raw=int(v['raw']);offsets.append(abs(int(v['frame_timestamp_us'])-int(times[raw]))/1e6)
    assert max(offsets)==0
    result=dict(status='CPU_DATA_FORMAT_AND_IDENTITY_PASSED',context_id=ready['context_id'],counts=counts,
        lidar_points=sum(v['points'] for v in lidar_rows),lidar_per_frame=lidar_rows,
        rotation_max_error=max(pose_errors),frame_interval_us=dict(min=int(np.diff(times).min()),max=int(np.diff(times).max())),
        source_time_match_max_s=max(offsets),actors=actors,a9=a9[0],
        sky_source='reused audited SegFormer trainId10 at 480x320, inverse-warped to raw distorted grid',
        smpl=dict(template=False,fitted_poses=False,available_variant='OmniRe-noSMPL'),
        method_deltas=['missing scene-flow fields marked unknown; unused by native training',
            'reuse existing sky masks rather than fresh official preprocessing inference','explicit noSMPL control'],
        train_image_role='all 597 in-sample factual views',gpu_renders=0,training_updates=0,diffusion_calls=0)
    write(ROOT/'records/data_manifest.json',manifest);write(ROOT/'cpu_data_audit.json',result)
    print('CPU_DATA_AUDIT',counts,'points',result['lidar_points'],'A9',a9)

def loader_probe():
    # Pure official PyTorch3D transforms are importable from source; no compiled
    # _C operation is called by this CPU dataset check.
    cv2.setNumThreads(1)
    sys.path[:0]=[str(ROOT/'vendor/drivestudio'),str(ROOT/'vendor/pytorch3d_from_local_git')]
    from omegaconf import OmegaConf
    from datasets.waymo.waymo_sourceloader import WaymoPixelSource,WaymoLiDARSource
    import torch
    torch.set_num_threads(1)
    cfg=OmegaConf.load(ROOT/'configs/cpu_loader_probe.yaml')
    source=WaymoPixelSource('waymo',cfg.data.pixel_source,str(DATA),0,3,device=torch.device('cpu'))
    lidar=WaymoLiDARSource(cfg.data.lidar_source,str(DATA),0,3,device=torch.device('cpu'));rows=[]
    for i in range(source.num_imgs):
        im,cam=source.get_image(i)
        assert torch.isfinite(im['viewdirs']).all() and torch.isfinite(im['pixels']).all()
        assert (abs(im['viewdirs'].norm(dim=-1)-1)<1e-5).all()
        rows.append(dict(index=i,image_id=int(im['img_idx'].flatten()[0]),shape=list(im['pixels'].shape),
            rays=int(im['viewdirs'].numel()/3)))
    points=0
    for raw in range(3):
        l=lidar.get_lidar_rays(raw)
        assert all(torch.isfinite(v).all() for v in l.values() if torch.is_tensor(v))
        points+=len(l['lidar_origins'])
    write(ROOT/'cpu_loader_audit.json',dict(status='OFFICIAL_CPU_PIXEL_AND_LIDAR_LOADERS_PASSED',frames=3,views=rows,
        lidar_points_after_native_filter=points,resolution=[240,160],
        scope='actual WaymoPixelSource/WaymoLiDARSource RGB/calibration/masks/objects/LiDAR; full DrivingDataset import requires PyTorch3D _C'))
    print('CPU_LOADER_OK',len(rows))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='loader':loader_probe()
    else:main()
