"""Candidate UniAD input corrections; native parser remains an independent baseline."""
import numpy as np
from alignment import lidar_matrix

P_NATIVE_TO_LIDAR_WORLD=np.array([[1.,0,0],[0,0,1],[0,-1,0]])
MODES=('native','gyro','lidar_pose','gyro_lidar_pose')


def metadata(result):
    value=result['img_metas']
    # Official parse_raw returns [[dict]] for augmentation and batch dimensions.
    while isinstance(value,(list,tuple)):
        assert len(value)==1
        value=value[0]
    assert isinstance(value,dict)
    return value


def fields(info,mode='native',rect_y=0.,wheelbase=2.7):
    assert mode in MODES
    out={}
    if mode in ('gyro','gyro_lidar_pose'):
        # Body yaw velocity in IMU forward/left/up convention, not wheel steering rate.
        out['gyro_z']=-info['ego_velo']*np.tan(info['ego_steer'])/wheelbase
    if mode in ('lidar_pose','gyro_lidar_pose'):
        rect=np.eye(4);rect[1,3]=rect_y;T=lidar_matrix(info,rect)
        # UniAD velo_update uses row-vector xyz @ R + t.
        out['l2g_r_mat']=(P_NATIVE_TO_LIDAR_WORLD@T[:3,:3]).T
        out['l2g_t']=P_NATIVE_TO_LIDAR_WORLD@T[:3,3]
    return out


def patch_result(result,info,mode='native',rect_y=0.):
    patch=fields(info,mode,rect_y)
    if 'gyro_z' in patch:metadata(result)['can_bus'][12]=patch['gyro_z']
    for key in ('l2g_r_mat','l2g_t'):
        if key in patch:result[key]=result[key].new_tensor(patch[key])
    return result
