"""Recover first-return TOP emitter origins using Waymo's per-pixel poses."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from waymo_open_dataset import dataset_pb2

TRAIN={raw for raw in range(199) if raw%5!=4}
CONTEXT='15021599536622641101_556_150_576_150'


def records(path):
    with path.open('rb') as stream:
        for raw in range(199):
            header=stream.read(12)
            if len(header)!=12:
                raise IOError(f'Missing TFRecord header for raw {raw}')
            size=struct.unpack('<Q',header[:8])[0]
            if not 0<size<(80<<20):
                raise IOError(f'Invalid record size at raw {raw}')
            if raw in TRAIN:
                data=stream.read(size)
                if len(data)!=size:
                    raise IOError(f'Truncated TFRecord raw {raw}')
                value=dataset_pb2.Frame.FromString(data)
                assert value.context.name==CONTEXT
                yield raw,value
            else:
                stream.seek(size,1)
            assert len(stream.read(4))==4


def matrix(compressed):
    value=dataset_pb2.MatrixFloat.FromString(zlib.decompress(compressed))
    return np.asarray(value.data,dtype=np.float64).reshape(value.shape.dims)


def rotate_vehicle_offset(angles,offset):
    cos_roll,cos_pitch,cos_yaw=np.cos(angles).T
    sin_roll,sin_pitch,sin_yaw=np.sin(angles).T
    x,y,z=offset
    yr,zr=cos_roll*y-sin_roll*z,sin_roll*y+cos_roll*z
    xp,zp=cos_pitch*x+sin_pitch*zr,-sin_pitch*x+cos_pitch*zr
    return np.column_stack((cos_yaw*xp-sin_yaw*yr,sin_yaw*xp+cos_yaw*yr,zp))


def extract(frame,native,raw):
    name=f'0065{raw:03}'
    native_pose=np.loadtxt(native/'pose'/f'{name}.txt')
    frame_pose=np.asarray(frame.pose.transform,dtype=np.float64).reshape(4,4)
    assert np.max(np.abs(native_pose-frame_pose))<1e-6,raw
    assert int((native/'timestamp'/f'{name}.txt').read_text().strip())==frame.timestamp_micros,raw
    laser=next(x for x in frame.lasers if x.name==dataset_pb2.LaserName.TOP)
    extrinsic=np.asarray(next(x for x in frame.context.laser_calibrations if x.name==laser.name).extrinsic.transform).reshape(4,4)
    point=np.fromfile(native/'velodyne'/f'{name}.bin',dtype=np.float32).reshape(-1,6)
    pose=matrix(laser.ri_return1.range_image_pose_compressed)
    first=matrix(laser.ri_return1.range_image_compressed)
    second=matrix(laser.ri_return2.range_image_compressed)
    assert first.shape==second.shape and pose.shape[:2]==first.shape[:2]
    last=point[:,5]
    keep=(last>=0)&(last<first.shape[0]*first.shape[1])
    native_rows=np.flatnonzero(keep)
    flat=last[keep].astype(np.int32)
    assert np.array_equal(last[keep],flat) and (np.diff(flat)>0).all()
    width=first.shape[1]
    row,col=flat//width,flat%width
    sampled_pose=pose[row,col]
    # Waymo uses Rz(yaw) @ Ry(pitch) @ Rx(roll) for the vehicle pixel pose.
    origin=rotate_vehicle_offset(sampled_pose[:,:3],extrinsic[:3,3])+sampled_pose[:,3:]
    hit=point[native_rows,:3]@frame_pose[:3,:3].T+frame_pose[:3,3]
    ranges=first[row,col,0]
    assert (ranges>0).all()
    error=np.abs(np.linalg.norm(hit-origin,axis=1)-ranges)
    assert error.max()<.005,(raw,float(error.max()))
    alternate=second[row,col,0]
    valid=((alternate<=0)|(ranges<=alternate+.05)) & (ranges>=2.) & (ranges<=65.) & (first[row,col,3]!=1)
    boxes=[]
    for label in frame.laser_labels:
        if label.type in (1,2,4):
            b=label.box
            boxes.append([b.center_x,b.center_y,b.center_z,b.length,b.width,b.height,b.heading])
    return (origin[valid].astype(np.float32),hit[valid].astype(np.float32),
            np.asarray(boxes,dtype=np.float32).reshape(-1,7),native_pose,flat[valid],float(error.max()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True)
    frames={}
    for raw,value in records(args.record):
        origin,hit,boxes,pose,indices,error=extract(value,args.inputs,raw)
        p=args.output/f'{raw:03}.npz'
        np.savez_compressed(p,origin=origin,hit=hit,boxes_ego=boxes,world_from_ego=pose,range_pixel=indices)
        frames[raw]={'count':len(indices),'range_check_max_m':error,
                     'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        if raw%20==0:
            print(raw,len(indices),error,flush=True)
    assert set(frames)==TRAIN
    (args.output/'inventory.json').write_text(json.dumps({'context':CONTEXT,'sensor':'motion-compensated TOP first return',
        'heldout_frame_payloads_skipped':39,'frames':frames},indent=2))
    print('TOP_RAYS_READY',len(frames),max(r['range_check_max_m'] for r in frames.values()),flush=True)


if __name__=='__main__':
    main()
