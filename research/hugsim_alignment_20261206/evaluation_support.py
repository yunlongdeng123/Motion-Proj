"""Fixed measured-road support after A9 deletion; retained boxes occlude road."""
import cv2,numpy as np

def retained_object_occlusion(world,view):
    t=(view['model_timestamp']+1.98)/.2;C=np.linalg.inv(np.array(view['T_world_from_camera']));K=np.array(view['K']);mask=np.zeros((view['H'],view['W']),dtype='uint8')
    for obj in world.objects(float(t)):
        if obj['type'] not in [1,2,4] or obj['track_id']=='NTjq-OhZ_97OMJ4xwJAxXg':continue
        T=np.asarray(obj['pose']);d=np.array(obj['dimensions']);q=np.array([[x,y,z] for x in [-.5,.5] for y in [-.5,.5] for z in [-.5,.5]])*d;q=q@T[:3,:3].T+T[:3,3];q=q@C[:3,:3].T+C[:3,3]
        if q[:,2].min()<=.2:continue
        uv=q@K.T;uv=uv[:,:2]/uv[:,2:];cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(uv).astype('int32')),1)
    return mask.astype(bool)
