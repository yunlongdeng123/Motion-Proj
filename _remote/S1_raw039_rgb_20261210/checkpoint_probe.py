"""Compare frozen cubemap texels and near-static visibility for two raw039 checkpoints.

Run on the experiment host. Only small JSON statistics leave the host.
"""
import gzip
import json
import pickle
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

JOBS = Path('/root/autodl-tmp/_wsjob')
OUT = JOBS / 'S1_raw039_rgb_20261210'
BASE = JOBS / 'S1_front3_10k_20261209'
OLD = JOBS / 'shadow_takeover_20261201'
ROI = (140, 90, 278, 183)
CHECKPOINTS = {'single_front': OLD/'runs/S1/complete_010000.pt',
               'three_camera': BASE/'runs/r1/formal_5k_to_10k/complete_010000.pt'}


def checkpoint_arrays(path):
    """Follow the native legacy torch storage table without allocating large unused tensors."""
    dtype_names = {'FloatStorage':'<f4','BoolStorage':'?','LongStorage':'<i8','ByteStorage':'u1',
                   'IntStorage':'<i4','DoubleStorage':'<f8','HalfStorage':'<f2'}
    storage = {}
    class Metadata(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch' and name in dtype_names:
                return name
            if module == 'torch._utils' and name == '_rebuild_tensor_v2':
                return lambda s, offset, size, stride, *_: (s[2], offset, size, stride)
            return super().find_class(module, name)
        def persistent_load(self, spec):
            _, kind, key, _, numel, view = spec
            assert view is None
            storage[key] = (np.dtype(dtype_names[kind]), numel)
            return spec
    with gzip.open(path, 'rb') as area:
        for _ in range(3):
            pickle.load(area)
        state = Metadata(area).load()
        st, env = state['static'], state['environment']
        lineage = next(v['lineage_ids'] for v in st[14].values()
                       if isinstance(v,dict) and 'lineage_ids' in v)
        requested = dict(xyz=st[1], scale=st[4], quat=st[5], opacity=st[6], lineage=lineage,
                         environment=env[0], env_adam_v=env[1]['state'][0]['exp_avg_sq'])
        selection = {value[0]:name for name,value in requested.items()}
        arrays = {}
        for key in pickle.load(area):
            dtype, count = storage[key]
            assert count == struct.unpack('<q', area.read(8))[0]
            byte_count = count * dtype.itemsize
            if key in selection:
                name = selection[key]
                _, offset, shape, stride = requested[name]
                assert offset == 0 and np.prod(shape) == count
                values = np.frombuffer(area.read(byte_count), dtype=dtype).reshape(shape)
                assert tuple(s//dtype.itemsize for s in values.strides)==stride
                arrays[name] = values
            else:
                while byte_count:
                    chunk = area.read(min(4*1024**2,byte_count))
                    if not chunk:
                        raise EOFError(path)
                    byte_count -= len(chunk)
            if len(arrays)==len(requested):
                break
        assert set(arrays)==set(requested)
    return arrays


def cube_probe(rays, mask, texture, moment):
    # Native nvdiffrast indexCubeMap plus the four taps of bilinear interpolation.
    x,y,z = rays[...,0], rays[...,2], -rays[...,1]
    az = np.abs(z)>np.maximum(np.abs(x),np.abs(y))
    ay = ~az & (np.abs(y)>np.abs(x))
    c = np.where(az,z,np.where(ay,y,x))
    face = np.where(az,4,np.where(ay,2,0)) + (c<0)
    u = np.where(az|ay,x,z)*np.where((face==0)|(face==5),-.5,.5)/np.abs(c)+.5
    v = np.where(ay,z,y)*np.where(face==2,.5,-.5)/np.abs(c)+.5
    size=texture.shape[1]
    ix=np.floor(size*u-.5).astype(int)
    iy=np.floor(size*v-.5).astype(int)
    interior=(ix>=0)&(iy>=0)&(ix+1<size)&(iy+1<size)
    unchanged=np.ones_like(mask)
    for dy, dx in ((0,0),(0,1),(1,0),(1,1)):
        indices=(face, (iy+dy).clip(0,size-1), (ix+dx).clip(0,size-1))
        unchanged &= (texture[indices]==.5).all(axis=-1) & (moment[indices]==0).all(axis=-1)
    def summarize(selected):
        reported=mask & interior & selected
        return dict(semantic_sky_rays=int(reported.sum()), all_four_gray_and_zero_adam=int((unchanged & reported).sum()),
                    fraction=float(unchanged[reported].mean()) if reported.any() else None)
    xx=np.arange(mask.shape[1])[None,:]
    return dict(all=summarize(True), left_400_columns=summarize(xx<400), right_40_columns=summarize(xx>=440),
                sky_skipped_cube_seam=int((mask & ~interior).sum()))


def near_statics(arr, pose, k, unit, valid, do_near=True):
    # Means, covariance, tile limits, and front-to-back alpha follow the frozen CUDA equations.
    cam=(arr['xyz']-pose[:3,3])@pose[:3,:3]/unit
    ids=np.flatnonzero((cam[:,2]>.2) & (cam[:,2]<5))
    cam=cam[ids]
    scale=np.exp(arr['scale'][ids].astype('f8'))/unit
    quats=arr['quat'][ids][:,[1,2,3,0]]
    rot=Rotation.from_quat(quats).as_matrix()
    matrix=(pose[:3,:3].T@rot)*scale[:,None,:]
    z=cam[:,2]
    w,h=480,320
    tan=np.tan(-.5)
    j=np.zeros((len(ids),2,3))
    j[:,0,0]=w/(2*tan*z)
    j[:,1,1]=h/(2*tan*z)
    j[:,0,2]=-j[:,0,0]*np.minimum(1.3*tan,np.maximum(-1.3*tan,cam[:,0]/z))
    j[:,1,2]=-j[:,1,1]*np.minimum(1.3*tan,np.maximum(-1.3*tan,cam[:,1]/z))
    jac=j@matrix
    cov=jac@jac.transpose(0,2,1)+.3*np.eye(2)
    det=np.linalg.det(cov)
    mid=(cov[:,0,0]+cov[:,1,1])/2
    radius=np.ceil(3*np.sqrt(mid+np.sqrt(np.maximum(.1,mid**2-det))))
    uv=cam@k.T
    xx,yy=(uv[:,:2]/z[:,None]-.5).T
    x0,y0,x1,y1=ROI
    def bounds(center,lo,hi):
        return np.maximum(lo,16*np.trunc((center-radius)/16).astype(int)),np.minimum(hi,16*np.trunc((center+radius+15)/16).astype(int))
    xl,xr=bounds(xx,x0,x1)
    yl,yr=bounds(yy,y0,y1)
    eligible=np.flatnonzero((xl<xr)&(yl<yr))
    ordered=eligible[np.argsort(z[eligible],kind='stable')]
    conic=np.linalg.inv(cov)
    opacity=1/(1+np.exp(-arr['opacity'][ids,0].astype('f8')))
    lineages=arr['lineage'].reshape(-1)[ids]
    t=np.ones((y1-y0,x1-x0))
    done=np.zeros_like(t,dtype=bool)
    pixel_valid=valid[y0:y1,x0:x1]
    mass={}
    contributions=[]
    for i in ordered:
        sl=np.s_[yl[i]-y0:yr[i]-y0,xl[i]-x0:xr[i]-x0]
        dx=np.arange(xl[i],xr[i])[None,:]-xx[i]
        dy=np.arange(yl[i],yr[i])[:,None]-yy[i]
        a,b,c=conic[i,0,0],conic[i,0,1],conic[i,1,1]
        alpha=np.minimum(.99,opacity[i]*np.exp(-.5*(a*dx**2+2*b*dx*dy+c*dy**2)))
        candidate=(alpha>=1/255) & ~done[sl]
        done[sl] |= candidate & (t[sl]*(1-alpha)<.0001)
        weight=np.where(candidate & ~done[sl],t[sl]*alpha,0.)
        total=weight[pixel_valid[sl]].sum()/pixel_valid.sum()
        if total:
            key=int(lineages[i])
            mass[key]=mass.get(key,0.)+total
            contributions.append((total,key,int(ids[i])))
        t[sl] -= weight
    tops=sorted(mass.items(),key=lambda entry:-entry[1])[:5]
    per_row=sorted(contributions,reverse=True)[:32]
    return dict(near_depth_min_m=.2,near_depth_max_m=5., roi_mean_visible_near_static_alpha=float((1-t[pixel_valid]).mean()),
                near_static_alpha_p50=float(np.median(1-t[pixel_valid])), top_lineages=tops,
                lineage_189707_mean_alpha=float(mass.get(189707,0)), largest_32_row_lineages=[k for _,k,_ in per_row],
                near_static_rows_in_depth=len(ids), near_rows_tile_intersects_roi=len(ordered))


def main():
    views=json.loads((JOBS/'S1_full_scene_retrain_20261206/prepared/views.json').read_bytes())
    v=next(r for r in views if r['raw']==39 and r['camera']=='CAM_FRONT_LEFT')
    k=np.array(v['K']); xf=np.loadtxt(BASE/'inputs/transform_matrix.txt')
    unit=np.linalg.norm(xf[:3,0]);pose=xf@np.asarray(v['T_source_world_from_camera']);pose[:3,:3]/=unit
    y,x=np.mgrid[:v['H'],:v['W']]
    rays=np.dstack([x+.5,y+.5,np.ones_like(x)])@np.linalg.inv(k).T@pose[:3,:3].T
    valid=np.array(Image.open(v['valid']))>0
    sky=valid & (np.load(v['semantic'])==10)
    cams=json.loads((OLD/'runs/S1/cameras.json').read_bytes())
    coverage=np.zeros_like(sky)
    fit=[c for c in cams if int(c['img_name'][-3:])%5!=4]
    assert len(fit)==160
    for cam in fit:
        camera_dir=rays@np.asarray(cam['rotation'])
        zz=camera_dir[:,:,2]
        fx,fy,cx,cy=[cam[n] for n in ('fx','fy','cx','cy')]
        px=camera_dir[:,:,0]/zz*fx+cx;py=camera_dir[:,:,1]/zz*fy+cy
        coverage |= (zz>0)&(px>=0)&(py>=0)&(px<cam['width'])&(py<cam['height'])
    result={'old_front_fit_cameras':len(fit),'valid_semantic_sky_pixels':int(sky.sum()),
            'sky_rays_outside_all_old_front_fit_frusta':int((sky & ~coverage).sum()),
            'ROI_xyxy':list(ROI),'models':{}}
    for model,path in CHECKPOINTS.items():
        arr=checkpoint_arrays(path)
        result['models'][model]=dict(sky=cube_probe(rays,sky,arr['environment'],arr['env_adam_v']),
                                    near=near_statics(arr,pose,k,unit,valid))
        print(model,result['models'][model],flush=True)
        del arr
    ev=json.loads((JOBS/'S1_front3_20k_20261209/diag/r1/step_010000/039_CAM_FRONT_LEFT/evidence.json').read_bytes())
    print("native",ev['regions']['central'],flush=True)
    (OUT/'checkpoint_probe.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
