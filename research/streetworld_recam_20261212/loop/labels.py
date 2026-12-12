"""Read the exact serialized world at each decision. No camera or detection access."""
from prepare import *
import argparse, sys, math, os
sys.path.insert(0,str(A/'code'))
from physics import PhysicalWorld,obb_overlap
from align_common import rigid
def P(v):return rigid(v['x'],v['y'],v['z'],v['yaw'])
def size(v):return np.array([v['length'],v['width'],v['height']])
def box(v):return dict(pose=P(v),dimensions=size(v),type=v['type'],track_id=v['id'])
angles=np.linspace(-np.pi,np.pi,720,endpoint=False)
rays=np.stack([np.cos(angles),np.sin(angles)],-1)
grid=(np.indices((160,80),dtype=float).transpose(1,2,0)-np.array([40,40])+.5)*.5
def generate(scene,world,dest):
    f=scene['raw'];e=scene['ego']; E=P(e);obs=scene['agents']
    loc=E[:3,3].copy();loc[2]=e['z']-.15 # Horizontal 2D ranging plane, 0.75 m above nominal pavement.
    # Project measured static voxels at sensor height, nearest return per azimuth bin.
    if not hasattr(world,'slice_z'):
        a=world.obstacles+world.origin
        world.slice_z=a[np.argsort(a[:,2])]
    a=world.slice_z
    lo,hi=np.searchsorted(a[:,2],[loc[2]-.1,loc[2]+.1])
    pts=a[lo:hi]-loc
    pts=pts[np.sum(pts**2,axis=1)<65**2,:2]@E[:2,:2]
    distance=np.linalg.norm(pts,axis=1);az=np.arctan2(pts[:,1],pts[:,0])
    idx=np.round((az+np.pi)*720/(2*np.pi)).astype(int)%720
    ranges=np.full(720,np.inf);np.minimum.at(ranges,idx,distance)
    owner=np.where(np.isfinite(ranges),0,-1).astype(np.int16)
    # Rasterize occupied cells by box inclusion. No return means unknown.
    occ=np.full(grid.shape[:2],-1,'int16')
    inbounds=(distance>0)&(distance<65)
    pix=np.floor(pts[inbounds]/.5+[40,40]).astype(int)
    pix=pix[((pix>=0)&(pix<[160,80])).all(1)]
    occ[pix[:,0],pix[:,1]]=0
    contacts=[]
    for j,o in enumerate(obs,1):
        T=P(o);half=size(o)/2
        orig=(loc-T[:3,3])@T[:3,:3]
        B=E[:2,:2].T@T[:2,:2]
        sel=np.all(abs(grid@B+orig[:2])<=half[:2],-1)
        occ[sel]=j
        if abs(orig[2])>half[2]:continue
        directions=rays@B
        directions[abs(directions)<1e-10]=1e-10
        d1=(half[:2]-orig[:2])/directions;d2=(-half[:2]-orig[:2])/directions
        near=np.minimum(d1,d2).max(1);far=np.maximum(d1,d2).min(1)
        hit=(far>=near)&(near>0)&(near<=65)&(near<ranges)
        ranges[hit]=near[hit];owner[hit]=j
    for j,o in enumerate(obs):
        for b in obs[j+1:]:
            if o['id'] not in scene['controlled'] and b['id'] not in scene['controlled']:continue
            if abs(o['x']-b['x'])>10:continue
            if obb_overlap(box(o),box(b)):contacts.append([o['id'],b['id']])
    ids=[v['id'] for v in obs]
    ranges[~np.isfinite(ranges)]=0
    arrays=dict(range_m=ranges.astype('float32'),owner=owner,occupancy=occ,ids=np.array(ids),boxes=np.array([[o['x'],o['y'],o['z'],o['yaw'],*size(o),o['v']] for o in obs]),ego=E,
        reward=np.float64(scene['reward']),road_valid=np.bool_(scene['feasible']))
    fp=dest/f'raw{f:03}.npz'
    np.savez_compressed(fp,**arrays)
    with np.load(fp) as saved:assert all(np.array_equal(x,saved[k]) for k,x in arrays.items())
    a9=ids.index('A9')+1
    return dict(raw=f,labels=sha(fp),objects=len(obs),dynamic_rays=int((owner>0).sum()),unknown_rays=int((owner<0).sum()),
        lead_rays=int((owner==a9).sum()),lead_cells=int((occ==a9).sum()),npc_obb=contacts,occupied_cells=int((occ>=0).sum()))
def main(dest):
    world=PhysicalWorld();summaries={};index={}
    for p in sorted((dest/'cases').glob('*.json')):
        folder=dest/'labels'/p.stem;folder.mkdir(parents=True,exist_ok=True)
        rows=read(p)['states']
        # Information flows to this branch exclusively through world state.
        stats=[generate({k:s[k] for k in ['raw','ego','agents','controlled','reward','feasible']},world,folder) for s in rows]
        index[p.stem]=stats
        summaries[p.stem]=dict(steps=len(stats),hits=sum(len(s['npc_obb']) for s in stats),boxes=sum(s['objects'] for s in stats),
            lead_cells_min=min(s['lead_cells'] for s in stats),lead_rays_min=min(s['lead_rays'] for s in stats),
            dynamic_returns=sum(s['dynamic_rays'] for s in stats),unknown_rays=sum(s['unknown_rays'] for s in stats),sha=sha(p))
        print(p.stem,summaries[p.stem],flush=True)
    assert all(max(t['lead_cells'] for t in ss)>0 for ss in index.values())
    if 'blind' in index:assert index['blind'][0]['labels']==index['recam'][0]['labels']
    write(dest/'labels/index.json',index)
    write(dest/'labels.json',dict(model='horizontal 2D LiDAR approximation, 720 bins; box slab intersections and static voxel azimuth minimum',sha=sha(dest/'labels/index.json'),cases=summaries))
if __name__=='__main__':main(Path(sys.argv[1]))
