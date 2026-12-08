"""确认CPU恢复复用的前7帧LiDAR没有被中断截断。"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',TF_CPP_MIN_LOG_LEVEL='2',OMP_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1')
from pathlib import Path
import json,zlib
import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208')
raw=Path(json.loads((ROOT/'data_ready.json').read_text())['raw_path'])
rows=[]
for index,record in enumerate(tf.data.TFRecordDataset(str(raw))):
    if index>=7:break
    frame=dataset_pb2.Frame.FromString(record.numpy());count=0
    for laser in frame.lasers:
        mat=dataset_pb2.MatrixFloat.FromString(zlib.decompress(laser.ri_return1.range_image_compressed))
        image=np.asarray(mat.data,np.float32).reshape(mat.shape.dims)
        count+=int((image[...,0]>0).sum())
    output=ROOT/f'data/processed/validation/065/lidar/{index:03}.bin'
    actual=output.stat().st_size//56;assert count==actual,(index,count,actual)
    rows.append(dict(raw=index,source_first_return_points=count,output_points=actual))
assert len(rows)==7
result=dict(status='SOURCE_RANGE_COUNTS_MATCH_CACHED_FRAMES',frames=rows,scope='first7 completed files reused after CPU interruption; direct protobuf first-return range mask count')
(ROOT/'records/cached_frame_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
