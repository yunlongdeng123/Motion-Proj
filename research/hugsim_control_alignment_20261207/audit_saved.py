"""Audit native plant, actual calibrated reference frames, and achievable near-term motion."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from alignment import saved_native_prediction,native_step,explicit_step,wrap,lidar_matrix,calibrated_reference

ROOT=Path(__file__).resolve().parent;NATIVE=ROOT.parent/'hugsim_native_bridge_20261207'
RAW=NATIVE/'extracted/b48c882331f69c52'


def stats(values):
    a=np.asarray(values,dtype=float)
    return dict(count=len(a),mean=float(a.mean()),median=float(np.median(a)),p90=float(np.quantile(a,.9)),maximum=float(a.max())) if len(a) else None


def main():
    provenance=json.loads((NATIVE/'viewer_data/provenance.json').read_text(encoding='utf-8'));samples=[];episodes=[]
    P=np.array([[1,0,0],[0,0,1],[0,-1,0.]])
    for p in provenance:
        source=RAW/Path(p['source']).relative_to('/root/autodl-tmp/_wsjob/hugsim_native_bridge_20261207')
        case=json.loads((NATIVE/'viewer_data/cases'/(p['id']+'.json')).read_text(encoding='utf-8'))
        rect=np.eye(4)
        if case['map_id']=='native0383':rect[1,3]=.3
        rows=[json.loads(f.read_text(encoding='utf-8')) for f in sorted((source/'trace').glob('step_*.json'))]
        data=[]
        for row,display in zip(rows,case['decisions']):
            info,post=row['input_info'],row['post_info'];plan=np.asarray(row['original_control']['raw_plan_lidar_right_forward_m']);a=row['action']
            pred=saved_native_prediction(info,a);actual=np.array([post['ego_pos'][2],post['ego_pos'][0],post['ego_rot'][1],post['ego_velo'],post['ego_steer']])
            error=abs(pred-actual);error[2]=abs(wrap(pred[2]-actual[2]));assert error.max()<1e-8,(p['id'],row['step'],error)
            initial=np.array([0.,0.,0.,info['ego_velo'],info['ego_steer']]);action=[a['acc'],a['steer_rate']]
            held=native_step(native_step(initial,action),action);coarse=explicit_step(initial,action)
            v=info['ego_velo'];minimum=v*.5-3*.1875;maximum=v*.5+3*.1875
            near_straight=bool(abs(info['ego_steer'])<.05 and abs(plan[0,0])<.5 and v>2.)
            distance_outside=max(minimum-plan[0,1],plan[0,1]-maximum,0.) if near_straight else None
            # UniAD velo_update uses row vectors: xyz @ l2g_r_mat + l2g_t.
            # Camera geometry here uses column vectors, so transpose is mandatory.
            T=lidar_matrix(info,rect);rotation_actual=(P@T[:3,:3]).T;rotation_client=Rotation.from_euler('z',info['ego_rot'][1]).as_matrix()
            rotation_error=float(Rotation.from_matrix(rotation_client.T@rotation_actual).magnitude())
            translation_error=float(np.linalg.norm(P@T[:3,3]-P@np.asarray(info['ego_pos'])))
            body_yaw_rate=info['ego_velo']*np.tan(info['ego_steer'])/2.7
            client_gyro=-info['steer_rate'];actual_imu_gyro=-body_yaw_rate
            frame_lidar=[]
            for cam,params in info['cam_params'].items():
                if case['map_id']=='native065' and cam not in ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']:continue
                camera_to_native=np.asarray(info['cam_params']['CAM_FRONT']['v2c'])@np.linalg.inv(params['v2c'])@rect
                frame_lidar.append(camera_to_native@np.asarray(params['l2c']))
            rotation_spread=max(float(Rotation.from_matrix(frame_lidar[0][:3,:3].T@x[:3,:3]).magnitude()) for x in frame_lidar)
            position_spread=max(float(np.linalg.norm(frame_lidar[0][:3,3]-x[:3,3])) for x in frame_lidar)
            physical=calibrated_reference(plan,info,rect)
            sample=dict(id=p['id']+'_'+str(row['step']),case=p['id'],step=row['step'],scene='scene-065' if case['map_id']=='native065' else 'scene-0383',
                renderer='s1' if '/ S1 /' in case['title'] else 'hugsim',control=case['control_variant'],formal=p['formal'],
                info=info,plan=plan.tolist(),rect=rect.tolist())
            samples.append(sample)
            data.append(dict(step=row['step'],native_saved_step_max_error=float(error.max()),coarse_predictor_vs_native_hold_0p5_m=float(np.linalg.norm(coarse[:2]-held[:2])),
                speed_mps=v,first_plan_forward_m=float(plan[0,1]),first_plan_right_m=float(plan[0,0]),native_straight_reachable_0p5_m=[minimum,maximum],
                near_straight=near_straight,straight_first_goal_outside_m=distance_outside,
                gyro_rate_error_radps=abs(client_gyro-actual_imu_gyro),client_steer_rate_used_as_gyro=client_gyro,kinematic_imu_yaw_rate_radps=actual_imu_gyro,
                calibrated_l2g_translation_error_m=translation_error,calibrated_l2g_rotation_error_deg=np.degrees(rotation_error),
                active_calibrated_camera_count=len(frame_lidar),same_lidar_pose_camera_translation_spread_m=position_spread,same_lidar_pose_camera_rotation_spread_deg=np.degrees(rotation_spread),
                physical_plan_origin_shift_0p5_m=float(np.linalg.norm(physical[0]-plan[0,[1,0]])),
                average_last_horizon_speed_mps=float(plan[-1,1]/3),last_segment_implied_speed_mps=float((plan[-1,1]-plan[-2,1])/.5)))
        episodes.append(dict(id=p['id'],scene=samples[-1]['scene'],renderer=samples[-1]['renderer'],control=case['control_variant'],formal=p['formal'],rows=data))
    all_rows=[r for e in episodes for r in e['rows']];eligible=[r for r in all_rows if r['near_straight']]
    summary=dict(status='CPU_AUDITED',episodes=len(episodes),transitions=len(all_rows),
        actual_gpu_saved_native_step_replay_max_error=max(r['native_saved_step_max_error'] for r in all_rows),
        coarse_predictor_vs_native_0p5_m=stats([r['coarse_predictor_vs_native_hold_0p5_m'] for r in all_rows]),
        gyro_rate_error_radps=stats([r['gyro_rate_error_radps'] for r in all_rows]),
        l2g_translation_error_m=stats([r['calibrated_l2g_translation_error_m'] for r in all_rows]),
        l2g_rotation_error_deg=stats([r['calibrated_l2g_rotation_error_deg'] for r in all_rows]),
        straight_goal_samples=len(eligible),straight_goal_outside_count=int(sum(r['straight_first_goal_outside_m']>1e-6 for r in eligible)),
        straight_goal_outside_distance_m=stats([r['straight_first_goal_outside_m'] for r in eligible]),
        renderer_geometry_unchanged=True,new_neural_forwards=0,new_rendering_calls=0,remote_commands=0,
        rotation_convention='UniAD row vectors xyz @ l2g_r_mat + l2g_t; camera transform transposed',
        caveat='Straight reachability assumes zero curvature, bounds +/-3m/s2 and native semi-implicit integration; not a global all-steering reachable-set proof')
    for name,data in [('samples.json',samples),('saved_audit.json',dict(summary=summary,episodes=episodes))]:
        (ROOT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
