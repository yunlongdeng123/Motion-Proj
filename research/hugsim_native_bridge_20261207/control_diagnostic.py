"""Explicit diagnostic variant: correct only reference heading after XY conversion."""
import numpy as np


def install():
    from sim.utils import sim_utils
    def tangent_heading(plan,info):
        plan=np.asarray(plan);reference=np.zeros((len(plan)+1,5));reference[1:,:2]=plan[:,[1,0]]
        delta=np.diff(reference[:,:2],axis=0);yaw=np.arctan2(delta[:,1],delta[:,0])
        yaw=np.where(yaw>np.pi/2,yaw-np.pi,yaw);yaw=np.where(yaw<-np.pi/2,yaw+np.pi,yaw)
        reference[1:,2]=yaw
        return sim_utils.plan2control(reference,np.array([0.,0.,0.,info['ego_velo'],info['ego_steer']]))
    sim_utils.traj2control=tangent_heading
