"""Independently verify actual parser fields and native transitions from GPU traces."""
import json
from pathlib import Path
import numpy as np
from alignment import ROOT,saved_native_prediction,wrap
from input_contract import fields


def main():
    source=ROOT/'gpu_extracted';job=source/'gpu_job';checked=0;gyro=0;pose=0;maximum_step=maximum_pose=maximum_gyro=0.
    for complete in (job/'experiments').glob('*/complete.json'):
        receipt=json.loads(complete.read_text(encoding='utf-8'));episode=complete.parent/'out_uniad'/(receipt['scene_name']+'_'+receipt['variant'])
        for path in sorted((episode/'trace').glob('step_*.json')):
            d=json.loads(path.read_text(encoding='utf-8'));p=json.loads((episode/'policy'/(f"{d['step']:04}.json")).read_text(encoding='utf-8'))
            info=d['input_info'];actual=p['input_fields'];assert actual['mode']==receipt['input_mode'];rect_y=0. if receipt['scene_name']=='scene-065' else .3
            patch=fields(info,receipt['input_mode'],rect_y)
            if 'gyro_z' in patch:
                error=abs(actual['can_bus'][12]-patch['gyro_z']);assert error<1e-7;maximum_gyro=max(maximum_gyro,error);gyro+=1
            if 'l2g_t' in patch:
                error=max(float(abs(np.asarray(actual['l2g_t'])-patch['l2g_t']).max()),float(abs(np.asarray(actual['l2g_r_mat'])-patch['l2g_r_mat']).max()))
                assert error<1e-5;maximum_pose=max(maximum_pose,error);pose+=1
            expected=saved_native_prediction(info,d['action']);post=d['post_info'];observed=np.array([post['ego_pos'][2],post['ego_pos'][0],post['ego_rot'][1],post['ego_velo'],post['ego_steer']]);error=abs(expected-observed);error[2]=abs(wrap(expected[2]-observed[2]));assert error.max()<1e-8
            maximum_step=max(maximum_step,float(error.max()));checked+=1
    result=dict(status='PASS',actual_gpu_transitions=checked,gyro_patch_frames=gyro,lidar_pose_patch_frames=pose,max_native_step_error=maximum_step,max_gyro_field_error=maximum_gyro,max_lidar_pose_field_error=maximum_pose)
    (ROOT/'gpu_input_acceptance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))


if __name__=='__main__':main()
