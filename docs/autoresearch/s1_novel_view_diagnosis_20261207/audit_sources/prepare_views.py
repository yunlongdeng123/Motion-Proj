"""Extract all three real cameras with explicit lens/exposure geometry, CPU only."""
import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'
import hashlib,json,struct,sys,time
from pathlib import Path
import cv2,numpy as np
sys.path.append('/root/autodl-tmp/envs/dggt_data_cpu/lib/python3.10/site-packages')
from waymo_open_dataset import dataset_pb2

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/root/autodl-tmp/datasets/waymo_v1_4_3/individual_files/validation/segment-15021599536622641101_556_150_576_150_with_camera_labels.tfrecord')
NAMES={1:'CAM_FRONT',2:'CAM_FRONT_LEFT',3:'CAM_FRONT_RIGHT'}
CV_TO_FLU=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
W,H=480,320
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False))
def main():
 cv2.setNumThreads(4);out=ROOT/'data';out.mkdir(exist_ok=False)
 (out/'images').mkdir();(out/'raw_images').mkdir();records=[];frames=[];maps={};calib={};sha=hashlib.sha256();start=time.time()
 actor_map=json.loads(Path('/root/autodl-tmp/_wsjob/closed_loop_counterfactual_20261203/assets/scene.json').read_text())
 first_timestamp=actor_map['frames'][0]['timestamp_us']*1e-6
 with SOURCE.open('rb') as f:
  for raw in range(199):
   header=f.read(12);size,_=struct.unpack('<QI',header);payload=f.read(size);footer=f.read(4)
   assert len(payload)==size and len(footer)==4
   for b in (header,payload,footer):sha.update(b)
   frame=dataset_pb2.Frame.FromString(payload)
   assert frame.timestamp_micros==actor_map['frames'][raw]['timestamp_us']
   E=np.array(frame.pose.transform).reshape(4,4)
   labels=[]
   for label in frame.laser_labels:
    box=label.box;labels.append({'track_id':label.id,'type':label.type,'center_vehicle':[box.center_x,box.center_y,box.center_z],'dimensions':[box.length,box.width,box.height],'heading_vehicle':box.heading})
   frames.append({'raw':raw,'timestamp_us':frame.timestamp_micros,'T_world_from_ego':E.tolist(),'objects':labels})
   if raw==0:
    for c in frame.context.camera_calibrations:
     if c.name not in NAMES:continue
     intr=np.array(c.intrinsic);K=np.array([[intr[0],0,intr[2]],[0,intr[1],intr[3]],[0,0,1.]])
     Kout=K.copy();Kout[0]*=W/c.width;Kout[1]*=H/c.height
     mx,my=cv2.initUndistortRectifyMap(K,intr[4:],None,Kout,(W,H),cv2.CV_32FC1)
     valid=(mx>=0)&(my>=0)&(mx<c.width-1)&(my<c.height-1)
     T=np.array(c.extrinsic.transform).reshape(4,4);T[:3,:3]=T[:3,:3]@CV_TO_FLU
     name=NAMES[c.name];maps[name]=(mx,my);cv2.imwrite(str(out/(name+'_valid.png')),valid.astype('uint8')*255)
     calib[name]={'K':Kout.tolist(),'T_ego_from_camera':T.tolist(),'W':W,'H':H,'source_size':[c.width,c.height],'source_distortion':intr[4:].tolist(),'rolling_shutter_direction':c.rolling_shutter_direction,'valid_fraction':float(valid.mean())}
    write(out/'calibration.json',calib)
   for im in frame.images:
    if im.name not in NAMES:continue
    name=NAMES[im.name];image=cv2.imdecode(np.frombuffer(im.image,np.uint8),cv2.IMREAD_COLOR)
    rect=cv2.remap(image,*maps[name],cv2.INTER_LINEAR)
    fp=out/'images'/f'{raw:03}_{name}.png';assert cv2.imwrite(str(fp),rect)
    assert cv2.imwrite(str(out/'raw_images'/fp.name),cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA))
    Ec=np.array(im.pose.transform).reshape(4,4);T=Ec@np.array(calib[name]['T_ego_from_camera'])
    model_time=-1.98+(im.pose_timestamp-first_timestamp)*.2
    records.append({'raw':raw,'camera':name,'train':raw%5!=4,'image':str(fp.relative_to(ROOT)),'sha256':hashlib.sha256(fp.read_bytes()).hexdigest(),
      'K':calib[name]['K'],'W':W,'H':H,'T_world_from_camera':T.tolist(),'T_world_from_ego_exposure':Ec.tolist(),
      'timestamp_s':im.pose_timestamp,'frame_timestamp_us':frame.timestamp_micros,'model_timestamp':model_time,
      'exposure_offset_ms':(im.pose_timestamp-frame.timestamp_micros*1e-6)*1000,'shutter_s':im.shutter,
      'trigger_s':im.camera_trigger_time,'readout_done_s':im.camera_readout_done_time})
   if raw%20==0:print('VIEWS',raw,len(records),flush=True)
  remainder=f.read();sha.update(remainder)
 assert len(records)==597 and all(sum(r['camera']==n for r in records)==199 for n in NAMES.values())
 write(out/'views.json',records);write(out/'frames.json',frames)
 write(out/'receipt.json',{'status':'EXTRACTED','source':str(SOURCE),'source_sha256':sha.hexdigest(),'frames':199,'views':len(records),'train_images':sum(r['train'] for r in records),'validation_images':sum(not r['train'] for r in records),'model_time_scale':.2,'model_time_origin':-1.98,'rectification':'OpenCV Brown remap at fixed scaled K; invalid pixels masked','camera_pose':'CameraImage SDC pose at pose_timestamp times calibrated camera extrinsic','elapsed_s':time.time()-start,'GPU_used':False})
 print('VIEWS_COMPLETE',time.time()-start,flush=True)
if __name__=='__main__':main()
