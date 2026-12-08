from pathlib import Path
import json,numpy as np
from PIL import Image
from build_lateral_report import WORK,REPORT,DATA,PREVIOUS,MAIN,read,write,viewer
manifest=read(DATA/'render_complete.json')
headline='25K 的散点黑斑明显减少，原机位车辆更清晰。横移到 ±1m 时近车侧缘仍有拖影，±2m 时车体分层更明显；天空仍可见带状暗区。'
review=dict(checkpoint_step=25000,checkpoint_sha256=manifest['checkpoint_sha256'],reviewer='Codex',human_verdict=None,
 raw=[119,194],camera='CAM_FRONT',lateral_m=[-2,-1,-.5,-.25,0,.25,.5,1,2],headline=headline,
 evidence=['lateral_119_positive.png','lateral_119_negative.png','lateral_194_positive.png','lateral_194_negative.png'])
write(REPORT/'visual_review.json',review)
viewer(manifest)
q=read(WORK/'deliverables/research/OmniRe_scene065_pre_gpu_20261208/query_packets.json')['packets']
packets=[p for p in q if p['case']=='yaw+0' or p['case'].startswith('lat')]
lookup={(p['raw'],s['camera']):s for p in packets if p['case']=='yaw+0' for s in p['cameras']}
pose_error=0.;rot_error=0.;k_error=0.;decoded=0
for p in packets:
 for s in p['cameras']:
  t=np.array(s['T_omnire_from_camera']);b=np.array(lookup[p['raw'],s['camera']]['T_omnire_from_camera']);pose_error=max(pose_error,abs(np.linalg.norm(t[:3,3]-b[:3,3])-abs(p['lateral_m'])))
  rot_error=max(rot_error,float(abs(t[:3,:3]-b[:3,:3]).max()));k_error=max(k_error,float(abs(np.array(s['K'])-np.array(lookup[p['raw'],s['camera']]['K'])).max()))
assert pose_error<1e-8 and rot_error<1e-12 and k_error==0
field_replays=0;depth_reduction_max=0.
for row in manifest['views']:
 im=Image.open(DATA/row['path']/'rgb.png');assert im.size==(480,320);decoded+=1
 if row['camera']=='CAM_FRONT':
  with np.load(DATA/row['path']/'native.npz') as z:
   rgb=np.rint(np.clip(z['rgb'],0,1)*255).astype('uint8');assert np.array_equal(rgb,np.array(im));field_replays+=1
   assert np.isfinite(z['depth']).all() and np.isfinite(z['opacity']).all()
   if row['raw'] in [119,194]:
    with np.load(WORK/'_remote/S1_novel_view_diagnosis_20261207/raw/added5k'/f'{row["raw"]:03}_{row["case"]}_CAM_FRONT_fields.npz') as old:
     measured=old['measured_static_depth_m'];road=old['measured_road_depth_m'];mask=(measured>0)&(road>0)&(abs(road-measured)<.1);err=abs(z['depth'].squeeze().astype(float)-measured.astype(float));p90=float(np.quantile(err[mask],.9));prior=next(x for x in read(DATA/'sparse_depth_metrics.json')['rows'] if x['raw']==row['raw'] and x['case']==row['case']);depth_reduction_max=max(depth_reduction_max,abs(p90-prior['road_depth']['p90_m']))
assert depth_reduction_max==0
write(REPORT/'cpu_verification.json',dict(status='CPU_VERIFIED',rgb_images=decoded,exact_field_to_png_replays=field_replays,
 lateral_distance_error_max_m=float(pose_error),rotation_error_max=rot_error,intrinsics_error_max=k_error,road_p90_reduction_max_m=depth_reduction_max))
print('CPU_VERIFIED',decoded,field_replays,pose_error)
