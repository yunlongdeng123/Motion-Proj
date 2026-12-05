"""Sparse projected measured road support, with fitting and independent pools separated."""
import json
import numpy as np
from align_common import ROOT,write
def main():
    root=ROOT/'data/geometry';out=root/'depth';out.mkdir(exist_ok=False);train=np.load(root/'road.npz')['xyz_world'];independent=np.load(root/'independent_road.npz')['xyz_world'];rows=[]
    for v in json.loads((root/'views.json').read_text()):
        x=train if v['train'] else independent;T=np.linalg.inv(np.array(v['T_world_from_camera']));p=x@T[:3,:3].T+T[:3,3];q=p@np.array(v['K']).T;uv=q[:,:2]/q[:,2:].clip(.01);good=(p[:,2]>.2)&(p[:,2]<60)&(uv[:,0]>=0)&(uv[:,0]<v['W'])&(uv[:,1]>=0)&(uv[:,1]<v['H']);i=np.flatnonzero(good);xy=uv[i].astype(int);depth=np.full(v['W']*v['H'],np.inf,'float32');np.minimum.at(depth,xy[:,1]*v['W']+xy[:,0],p[i,2].astype('float32'));depth=depth.reshape(v['H'],v['W']);depth[~np.isfinite(depth)]=0;np.savez_compressed(out/f'{v["raw"]:03}_{v["camera"]}.npz',depth=depth);rows.append(dict(raw=v['raw'],camera=v['camera'],train=v['train'],support_pixels=int((depth>0).sum())))
    write(root/'depth_receipt.json',dict(status='COMPLETE',scope='projected real multi-frame road support; no generated depth; missing pixels remain unknown',fitting_source='140 fitting times only',independent_source='39 regression plus20 incremental holdout times; evaluation only',rows=rows));print('GEOMETRY_DEPTH_COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
