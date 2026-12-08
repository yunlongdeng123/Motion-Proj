"""原 Waymo 日志 -> 官方 OmniRe 数据格式；CPU，不启动训练。"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', TF_CPP_MIN_LOG_LEVEL='2', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
from pathlib import Path
import hashlib
import json
import sys
import time
from types import SimpleNamespace
import numpy as np
import cv2
from PIL import Image

ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208')
VENDOR=ROOT/'vendor/drivestudio'
RAW=Path('/root/autodl-tmp/datasets/waymo_v1_4_3/individual_files/validation/segment-15021599536622641101_556_150_576_150_with_camera_labels.tfrecord')
CONTEXT='15021599536622641101_556_150_576_150'
sys.path.insert(0,str(VENDOR))


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')


def main():
    import tensorflow as tf
    from waymo_open_dataset import dataset_pb2
    import datasets.waymo.waymo_preprocess as pre
    from waymo_open_dataset.utils.frame_utils import parse_range_image_and_camera_projection
    cv2.setNumThreads(1)
    out=ROOT/'data/processed/validation/065'
    assert not (out/'instances/instances_info.json').exists(), 'keep existing prepared data; use an audit or new run'
    start=time.time()
    first=dataset_pb2.Frame.FromString(next(iter(tf.data.TFRecordDataset(str(RAW)))).numpy())
    assert first.context.name==CONTEXT and first.timestamp_micros==1507240547844102
    # Native 1.4.3 lacks scene-flow labels. Geometry, first-return point decode,
    # poses, masks and object extraction remain official. Unknown flow channels
    # use xyz=0,class=-1; OmniRe source reads these only for flow evaluation.
    original=pre.parse_range_image_flow_and_camera_projection
    range_cache={}
    def cached_ranges(frame):
        key=frame.timestamp_micros
        if range_cache.get('key')!=key:
            range_cache.clear();range_cache.update(key=key,value=parse_range_image_and_camera_projection(frame))
        return range_cache['value']
    pre.parse_range_image_and_camera_projection=cached_ranges
    missing_count=[0]
    def unknown_flow(frame):
        if all(not x.ri_return1.range_image_flow_compressed for x in frame.lasers):
            parsed=cached_ranges(frame)
            ranges,cp,top=parsed[0],parsed[1],parsed[-1]
            result={}
            for lidar,returns in ranges.items():
                result[lidar]=[]
                for ri in returns:
                    shape=list(ri.shape.dims[:2])+[4]
                    a=np.zeros(shape,np.float32);a[...,3]=-1
                    result[lidar].append(SimpleNamespace(data=a.reshape(-1),shape=SimpleNamespace(dims=shape)))
            missing_count[0]+=1
            return result,cp,top
        return original(frame)
    pre.parse_range_image_flow_and_camera_projection=unknown_flow
    os.chdir(VENDOR)
    processor=pre.WaymoProcessor(str(RAW.parent),str(ROOT/'data/processed'),'validation',
        process_id_list=[65],workers=1,process_keys=['images','lidar','calib','pose','dynamic_masks','objects'])
    processor.tfrecord_pathnames[65]=str(RAW)
    # Resume only complete image/point/pose/mask files from prior CPU attempts.
    # All official numerical operations and file formats remain unchanged.
    for method in ['save_image','save_lidar','save_pose','save_dynamic_mask']:
        native=getattr(processor,method)
        def make_cached(native,method):
            def call(frame,file_idx,frame_idx,*a,**k):
                if method=='save_image':paths=[out/f'images/{frame_idx:03}_{c}.jpg' for c in range(5)]
                elif method=='save_lidar':paths=[out/f'lidar/{frame_idx:03}.bin']
                elif method=='save_pose':paths=[out/f'ego_pose/{frame_idx:03}.txt']
                else:paths=[out/f'dynamic_masks/{k.get("class_valid","all")}/{frame_idx:03}_{c}.png' for c in range(5)]
                good=all(p.exists() and p.stat().st_size>0 for p in paths)
                if good:
                    try:
                        for p in paths:
                            if p.suffix in ['.jpg','.png']:
                                with Image.open(p) as im:im.verify()
                            elif p.suffix=='.bin':assert p.stat().st_size%(14*4)==0
                            else:assert np.loadtxt(p).shape==(4,4)
                        return
                    except (OSError,ValueError,AssertionError):pass
                return native(frame,file_idx,frame_idx,*a,**k)
            return call
        setattr(processor,method,make_cached(native,method))
    processor.convert_one(65)
    # Reuse the already audited three-camera SegFormer semantic labels; map
    # their undistorted 480x320 sky mask back to original sensor pixel grids.
    names=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']
    sem_root=Path('/root/autodl-tmp/_wsjob/hugsim_alignment_20261206/data/hugsim/semantics')
    (out/'sky_masks').mkdir(exist_ok=True)
    sky_rows=[]
    for cam,name in enumerate(names):
        intr=np.loadtxt(out/f'intrinsics/{cam}.txt')
        K=np.array([[intr[0],0,intr[2]],[0,intr[1],intr[3]],[0,0,1.]])
        W,H=Image.open(out/f'images/000_{cam}.jpg').size
        Ksmall=K.copy();Ksmall[0]*=480/W;Ksmall[1]*=320/H
        yy,xx=np.indices((H,W),np.float32)
        distorted=np.stack((xx,yy),-1).reshape(-1,1,2)
        uv=cv2.undistortPoints(distorted,K,intr[4:],P=Ksmall).reshape(H,W,2)
        for raw in range(199):
            sem=np.load(sem_root/name/f'{raw:06}.npy');assert sem.shape==(320,480)
            sky=(sem==10).astype(np.uint8)*255
            sensor=cv2.remap(sky,uv[...,0],uv[...,1],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
            Image.fromarray(sensor).save(out/f'sky_masks/{raw:03}_{cam}.png')
            sky_rows.append(dict(raw=raw,camera=name,pixels=int((sensor>0).sum()),source=str(sem_root/name/f'{raw:06}.npy')))
    # Metadata is independent of the integer scene index.
    rows=[]
    for raw,data in enumerate(tf.data.TFRecordDataset(str(RAW))):
        f=dataset_pb2.Frame.FromString(data.numpy());assert f.context.name==CONTEXT
        rows.append(dict(raw=raw,timestamp_us=f.timestamp_micros,context_id=f.context.name))
    assert len(rows)==199
    write(ROOT/'records/frames.json',rows);write(ROOT/'records/sky_sources.json',sky_rows)
    h=hashlib.sha256()
    with RAW.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    write(ROOT/'data_ready.json',dict(status='DATA_PREPARED_CPU_AUDIT_PENDING',context_id=CONTEXT,raw_path=str(RAW),
        raw_sha256=h.hexdigest(),scene_index=65,frames=199,cameras=[0,1,2],images=995,first_return_lidar_files=199,
        sky_files=597,missing_flow_frames=199,newly_decoded_lidar_frames=missing_count[0],flow_role='unknown -1 class; unused by native training',
        human_fits_available=False,gaussian_updates=0,seconds=time.time()-start))
    print('DATA_PREPARED',time.time()-start,flush=True)


if __name__=='__main__':main()
