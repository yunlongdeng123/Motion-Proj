"""Pure-CPU reference adapters. Original simulator and model artifacts stay immutable."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'frozen_hugsim'))
from sim.ilqr.lqr_solver import ILQRSolver
from sim.ilqr.lqr import solver_params,warm_start_params


def wrap(x):return (np.asarray(x)+np.pi)%(2*np.pi)-np.pi


def native_step(state,action,dt=.25,L=2.7):
    """Native semi-implicit step in a local forward/right plane, without a renderer."""
    x,y,theta,v,steer=np.asarray(state,dtype=np.float64)
    a,rate=np.asarray(action,dtype=np.float64)
    v+=a*dt;steer+=rate*dt
    return np.array([x+v*np.cos(theta)*dt,y+v*np.sin(theta)*dt,
                     theta+v*np.tan(steer)/L*dt,v,steer])


def explicit_step(state,action,dt=.5,L=2.7):
    x,y,theta,v,steer=np.asarray(state,dtype=np.float64);a,rate=action
    return np.array([x+v*np.cos(theta)*dt,y+v*np.sin(theta)*dt,
                     theta+v*np.tan(steer)/L*dt,v+a*dt,steer+rate*dt])


def saved_native_prediction(info,action,dt=.25):
    # Native X/right, Z/forward; yaw is positive to the right.
    initial=np.array([info['ego_pos'][2],info['ego_pos'][0],info['ego_rot'][1],info['ego_velo'],info['ego_steer']])
    return native_step(initial,[action['acc'],action['steer_rate']],dt)


def native_ego_matrix(info):
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('XYZ',info['ego_rot']).as_matrix();T[:3,3]=info['ego_pos'];return T


def lidar_matrix(info,rect=None):
    rect=np.eye(4) if rect is None else np.asarray(rect)
    return native_ego_matrix(info)@rect@np.asarray(info['cam_params']['CAM_FRONT']['l2c'])


def calibrated_reference(plan,info,rect=None):
    points=np.column_stack([np.asarray(plan),np.zeros(len(plan)),np.ones(len(plan))])
    native=(lidar_matrix(info,rect)@points.T).T[:,:3]-np.asarray(info['ego_pos'])
    theta=info['ego_rot'][1];c,s=np.cos(theta),np.sin(theta)
    return np.column_stack([native[:,2]*c+native[:,0]*s,native[:,0]*c-native[:,2]*s])


def control_origin_reference(plan,info,rect=None):
    """Future LiDAR origins -> control origins, with path-tangent yaw approximation.

    UniAD labels propagate a pseudo ego box centered at [0,0,0] of future LiDAR.
    A simple current-LiDAR-to-current-control transform would track the wrong point.
    With no output yaw, rotate the mounting lever arm by each path segment tangent.
    """
    physical=calibrated_reference(plan,info,rect)
    lever=calibrated_reference([[0.,0.]],info,rect)[0]
    delta=np.diff(np.vstack([lever,physical]),axis=0)
    yaw=np.arctan2(delta[:,1],delta[:,0]);c,s=np.cos(yaw),np.sin(yaw)
    future_lever=np.column_stack([lever[0]*c-lever[1]*s,lever[0]*s+lever[1]*c])
    return physical-future_lever


def build_reference(plan,dt=.25,heading='tangent',calibration=None,info=None,rect=None):
    plan=np.asarray(plan,dtype=np.float64)
    xy=(calibrated_reference(plan,info,rect) if calibration=='physical_lidar' else
        control_origin_reference(plan,info,rect) if calibration=='control_origin' else plan[:,[1,0]])
    times=np.arange(len(plan)+1)*.5
    query=np.arange(int(round(times[-1]/dt))+1)*dt
    coarse=np.vstack([[0.,0.],xy])
    sampled=np.column_stack([np.interp(query,times,coarse[:,i]) for i in range(2)])
    delta=np.diff(sampled,axis=0)
    yaw=np.arctan2(delta[:,1],delta[:,0])
    if heading=='official':
        # Exact native convention for the .5s reference, preserved as a control.
        assert dt==.5
        delta=np.diff(np.vstack([[0.,0.],plan]),axis=0);yaw=np.arctan2(delta[:,1],delta[:,0])
    yaw=np.where(yaw>np.pi/2,yaw-np.pi,yaw);yaw=np.where(yaw<-np.pi/2,yaw+np.pi,yaw)
    reference=np.zeros((len(sampled),5));reference[:,:2]=sampled;reference[1:,2]=yaw
    return reference


class NativePlantILQR(ILQRSolver):
    """Same iLQR optimization and cost; dynamics match the native environment step."""
    def _dynamics_and_jacobian(self,current_state,current_input):
        x,y,theta,v,steer=current_state
        u=self._clip_inputs(current_input);a,rate=u
        dt=self._solver_params.discretization_time;L=self._solver_params.wheelbase
        next_steer=self._clip_steering_angle(steer+rate*dt);u[1]=(next_steer-steer)/dt
        next_state=native_step(current_state,u,dt,L);next_state[2]=wrap(next_state[2])
        vn=next_state[3];dn=next_state[4];c,s=np.cos(theta),np.sin(theta);sec2=1/np.cos(dn)**2
        A=np.eye(5);B=np.zeros((5,2))
        A[0,2]=-vn*s*dt;A[0,3]=c*dt;A[1,2]=vn*c*dt;A[1,3]=s*dt
        A[2,3]=np.tan(dn)*dt/L;A[2,4]=vn*sec2*dt/L
        B[0,0]=dt*dt*c;B[1,0]=dt*dt*s;B[2,0]=dt*dt*np.tan(dn)/L
        B[2,1]=vn*sec2*dt*dt/L;B[3,0]=dt;B[4,1]=dt
        return next_state,u,A,B


VARIANTS={
    'official_reference':dict(dt=.5,heading='official',plant='explicit'),
    'heading_only':dict(dt=.5,heading='tangent',plant='explicit'),
    'heading_time':dict(dt=.25,heading='tangent',plant='explicit'),
    'heading_time_plant':dict(dt=.25,heading='tangent',plant='native'),
    'physical_lidar_diagnostic':dict(dt=.25,heading='tangent',plant='native',calibration='physical_lidar'),
    'control_origin_compensated':dict(dt=.25,heading='tangent',plant='native',calibration='control_origin'),
}


def make_solver(variant,wall_time=None):
    spec=VARIANTS[variant];params=replace(solver_params,discretization_time=spec['dt'],max_solve_time=wall_time)
    return (NativePlantILQR if spec['plant']=='native' else ILQRSolver)(params,warm_start_params)


def solve_frozen(sample,variant):
    spec=VARIANTS[variant];solver=make_solver(variant)
    ref=build_reference(sample['plan'],dt=spec['dt'],heading=spec['heading'],calibration=spec.get('calibration'),info=sample['info'],rect=sample.get('rect'))
    state=np.array([0.,0.,0.,sample['info']['ego_velo'],sample['info']['ego_steer']])
    solutions=solver.solve(state,ref);solution=solutions[-1]
    execution=[state.copy()]
    for i in range(2):
        u=solution.input_trajectory[0 if spec['dt']==.5 else i]
        execution.append(native_step(execution[-1],u))
    execution=np.asarray(execution)
    predicted=solution.state_trajectory[2 if spec['dt']==.25 else 1]
    target=ref[2 if spec['dt']==.25 else 1,:2]
    return dict(variant=variant,first_action=solution.input_trajectory[0].tolist(),
        execution_0p25=execution[1].tolist(),execution_0p5=execution[2].tolist(),
        predicted_0p5=predicted.tolist(),reference_0p5=target.tolist(),
        plant_prediction_error_0p5_m=float(np.linalg.norm(predicted[:2]-execution[2,:2])),
        fixed_plan_tracking_error_0p5_m=float(np.linalg.norm(target-execution[2,:2])),
        first_yaw_mismatch_rad=float(wrap(predicted[2]-execution[2,2])),
        solver_iterations=len(solutions)-1,initial_cost=float(solutions[0].tracking_cost),final_cost=float(solution.tracking_cost),
        best_cost=float(min(s.tracking_cost for s in solutions)),wall_time_budget=None,
        source='same frozen neural plan and initial state; CPU fixed-plan rollout, not a new neural closed loop')
