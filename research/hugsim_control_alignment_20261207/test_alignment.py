"""Mechanism checks for a changed vehicle controller, not neural-policy validation."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from alignment import (ROOT,VARIANTS,make_solver,native_step,wrap,build_reference,
                       solve_frozen,lidar_matrix,control_origin_reference)


def main():
    checks=[];rng=np.random.default_rng(20261207)
    solver=make_solver('heading_time_plant');maximum=0.
    for _ in range(100):
        x=np.r_[rng.normal(size=2),rng.uniform(-2,2),rng.uniform(.5,15),rng.uniform(-.35,.35)]
        u=rng.uniform([-2,-.25],[2,.25]);state,actual,A,B=solver._dynamics_and_jacobian(x,u)
        eps=1e-6
        Jx=np.column_stack([(native_step(x+np.eye(5)[i]*eps,u)-native_step(x-np.eye(5)[i]*eps,u))/(2*eps) for i in range(5)])
        Ju=np.column_stack([(native_step(x,u+np.eye(2)[i]*eps)-native_step(x,u-np.eye(2)[i]*eps))/(2*eps) for i in range(2)])
        maximum=max(maximum,float(abs(A-Jx).max()),float(abs(B-Ju).max()))
        assert np.allclose(state,native_step(x,u),atol=1e-12)
    assert maximum<1e-7
    checks.append(dict(name='native_plant_analytic_jacobian_100_interior_states',passed=True,maximum_error=maximum))
    ref=build_reference([[0,3*i] for i in range(1,7)],heading='tangent')
    assert abs(ref[:,2]).max()==0
    assert np.allclose(ref[:,0],np.arange(13)*1.5)
    checks.append(dict(name='straight_reference_axes_heading_and_0p25_interpolation',passed=True))
    ref_old=build_reference([[0,3*i] for i in range(1,7)],dt=.5,heading='official')
    assert np.allclose(ref_old[1:,2],np.pi/2)
    checks.append(dict(name='preserved_official_90_degree_heading_control',passed=True))
    synthetic=[]
    for name,speed,accel,steer in [('steady',6.,0.,0.),('brake',6.,-1.,0.),('turn',6.,0.,.08)]:
        state=np.array([0.,0.,0.,speed,steer]);truth=[state.copy()]
        for _ in range(12):truth.append(native_step(truth[-1],[accel,0.]))
        truth=np.asarray(truth);s=dict(plan=truth[2::2,:2][:,[1,0]].tolist(),info=dict(ego_velo=speed,ego_steer=steer))
        result=solve_frozen(s,'heading_time_plant');synthetic.append(dict(name=name,result=result))
        assert result['plant_prediction_error_0p5_m']<1e-12
        assert result['fixed_plan_tracking_error_0p5_m']<.4
    checks.append(dict(name='three_feasible_synthetic_plans',passed=True,details=synthetic))
    samples=json.loads((ROOT/'samples.json').read_text(encoding='utf-8'))
    restored=json.loads(json.dumps(samples[0]));a=solve_frozen(samples[0],'heading_time_plant');b=solve_frozen(restored,'heading_time_plant')
    assert a==b
    checks.append(dict(name='saved_cpu_input_restore_and_next_control_exact',passed=True,control=a['first_action']))
    for sample in samples:
        E=lidar_matrix(sample['info'],sample['rect']);points=rng.normal(size=(16,3))
        world=points@E[:3,:3].T+E[:3,3];roundtrip=(world-E[:3,3])@E[:3,:3]
        assert abs(roundtrip-points).max()<1e-10
    checks.append(dict(name='physical_lidar_world_roundtrip_199_saved_states',passed=True))
    simple=dict(ego_pos=[0,0,0],ego_rot=[0,0,0],cam_params=dict(CAM_FRONT=dict(l2c=[[1,0,0,.1],[0,0,-1,-1],[0,1,0,-1.5],[0,0,0,1]])))
    p=np.array([[0.,3.*i] for i in range(1,7)])
    assert np.allclose(control_origin_reference(p,simple),p[:,[1,0]],atol=1e-12)
    assert np.allclose(control_origin_reference([[0.,0.]],simple),[[0.,0.]],atol=1e-12)
    checks.append(dict(name='future_lidar_lever_arm_cancels_for_straight_motion_and_stationary_plan',passed=True))
    result=dict(status='PASS',checks=checks,new_neural_forwards=0,device='CPU',gpu_smoke=False)
    (ROOT/'cpu_checks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
