"""Physical input contracts and passive-head instrumentation, without torch/CUDA."""
import json
import numpy as np
from alignment import ROOT,lidar_matrix,wrap
from input_contract import fields,patch_result,metadata,P_NATIVE_TO_LIDAR_WORLD
from head_probe import attach


class Tensor:
    def __init__(self,x):self.x=np.asarray(x)
    def new_tensor(self,x):return Tensor(x)
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return self.x


def main():
    samples=json.loads((ROOT/'samples.json').read_text(encoding='utf-8'));checks=[];maximum=0.;oldslot=[]
    for s in samples:
        info=s['info'];rect=np.asarray(s['rect']);T=lidar_matrix(info,rect)
        p=np.array([[0.,0.,0.],[1.,5.,0.],[-2.,15.,1.],[2.,30.,0.]])
        out=fields(info,'gyro_lidar_pose',rect[1,3]);world_row=p@out['l2g_r_mat']+out['l2g_t']
        world_camera=(p@T[:3,:3].T+T[:3,3])@P_NATIVE_TO_LIDAR_WORLD.T
        maximum=max(maximum,float(abs(world_row-world_camera).max()))
        assert np.allclose(world_row,world_camera,atol=1e-12)
        original=np.arange(18,dtype=float);result=dict(img_metas=[[dict(can_bus=original.copy())]],l2g_t=Tensor(np.zeros(3)),l2g_r_mat=Tensor(np.eye(3)))
        patch_result(result,info,'gyro_lidar_pose',rect[1,3])
        assert np.array_equal(np.delete(metadata(result)['can_bus'],12),np.delete(original,12))
        assert fields(info,'native')=={}
    checks.append(dict(name='row_vector_lidar_to_global_matches_camera_calibration_199_states_796_points',passed=True,maximum_error_m=maximum))
    checks.append(dict(name='gyro_patch_changes_only_CAN_index_12_other_fields_preserved',passed=True))
    gyro=dict(ego_velo=7.,ego_steer=0.,steer_rate=.3)
    assert fields(gyro,'gyro')['gyro_z']==0.
    gyro.update(ego_steer=.15,steer_rate=0.)
    assert abs(fields(gyro,'gyro')['gyro_z'])>.3
    checks.append(dict(name='zero_wheel_angle_with_wheel_motion_is_not_body_yaw_and_steady_turn_is_yaw',passed=True))
    class Branch:
        def register_forward_hook(self,hook):self.hook=hook
    class Head:
        with_adapter=True;use_col_optim=True;planning_steps=6
        def __init__(self):self.reg_branch=Branch()
        def collision_optimization(self,traj,*a,**kw):return traj
    class Model:
        def __init__(self):self.planning_head=Head()
    model=Model();probe=attach(model);raw=Tensor(np.arange(12,dtype=float)[None,None,:]);model.planning_head.reg_branch.hook(None,None,raw)
    x=Tensor(np.cumsum(raw.x.reshape(1,6,2),axis=1));result=model.planning_head.collision_optimization(x)
    assert result is x and probe()['time_cumsum_to_collision_input_max_m']==0
    checks.append(dict(name='passive_head_hook_preserves_return_and_separates_regression_cumsum_optimizer',passed=True))
    report=dict(status='PASS',device='CPU',checks=checks,gpu_validation_pending=True)
    (ROOT/'input_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report))


if __name__=='__main__':main()
