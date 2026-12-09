"""Build train-only, multi-scan free voxels on measured TOP first-return rays."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from prepare_workspace import hash_file


TRAIN=tuple(raw for raw in range(199) if raw%5!=4)
STRIDE=1<<20
OFFSET=STRIDE//2


def packed(ijk):
    cells=np.asarray(ijk,dtype=np.int64)+OFFSET
    if cells.min(initial=0)<0 or cells.max(initial=0)>=STRIDE:
        raise ValueError('Coordinate outside supported voxel grid.')
    return (cells[...,0]*STRIDE+cells[...,1])*STRIDE+cells[...,2]


def in_sorted(keys,query):
    if not len(keys):
        return np.zeros(query.shape,bool)
    i=np.searchsorted(keys,query).clip(0,len(keys)-1)
    return keys[i]==query


def upper_bounds(origins,dirs,lengths,boxes,pose):
    """Do not trace a free segment through a labelled padded moving body."""
    origin=(origins-pose[:3,3])@pose[:3,:3]
    direction=dirs@pose[:3,:3]
    upper=lengths.copy()
    for box in boxes:
        if (box[3:6]<=0).any():
            continue
        c,s=np.cos(box[6]),np.sin(box[6])
        rotation=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        o=(origin-box[:3])@rotation
        d=direction@rotation
        half=.5*box[3:6]+[.4,.4,.35]
        parallel=np.abs(d)<1e-8
        denominator=np.where(parallel,1,d)
        t0,t1=(-half-o)/denominator,(half-o)/denominator
        lo=np.where(parallel,-np.inf,np.minimum(t0,t1)).max(1)
        hi=np.where(parallel,np.inf,np.maximum(t0,t1)).min(1)
        hit=(hi>=np.maximum(lo,0))&~(parallel&(np.abs(o)>half)).any(1)
        upper=np.where(hit,np.minimum(upper,np.maximum(lo-0.25,0)),upper)
    return upper


def visible_camera_mask(camera,model):
    camera_points=model@camera['w2c'][:3,:3].T+camera['w2c'][:3,3]
    projection=camera_points@camera['k'].T
    positive=projection[:,2]>0
    uv=projection[:,:2]/np.where(positive,projection[:,2],1)[:,None]
    height,width=camera['labels'].shape
    inside=positive&(uv[:,0]>=1)&(uv[:,0]<width-1)&(uv[:,1]>=1)&(uv[:,1]<height-1)
    ids=np.flatnonzero(inside)
    pixels=np.floor(uv[ids]).astype(np.int32)
    reject=maximum_filter((camera['labels']!=0)|(camera['accepted_labels']!=0)|camera['sky'],
                          size=7,mode='constant',cval=1)
    inside[ids]=~reject[pixels[:,1],pixels[:,0]]
    return inside


def collect_frame(ray,camera,transform,scale,args,raw):
    origins=ray['origin']
    hits=ray['hit']
    world_to_model=lambda xyz: (xyz@transform[:3,:3].T+transform[:3,3]).astype(np.float32)
    xyz_hit=world_to_model(hits)
    occupancy=np.unique(packed(np.floor(xyz_hit/(args.voxel_m*scale)).astype(np.int32)))
    length=np.linalg.norm(hits-origins,axis=1)
    assert (length>0).all()
    directions=(hits-origins)/length[:,None]
    front=camera['w2c'][2,:3]
    toward=directions@front
    rng=np.random.default_rng(7009+raw)
    chosen=rng.permutation(np.flatnonzero(toward>.55))[:args.max_rays]
    origins,dirs,ranges=origins[chosen],directions[chosen],length[chosen]
    end=np.minimum(ranges-np.maximum(.5,.02*ranges),args.max_distance_m)
    end=upper_bounds(origins,dirs,end,ray['boxes_ego'],ray['world_from_ego'])
    base=np.arange(1.35,args.max_distance_m,args.interval_m,dtype=np.float32)
    shifts=rng.uniform(0,args.interval_m,size=len(end)).astype(np.float32)
    rr,aa=np.nonzero(base[None,:]+shifts[:,None]<end[:,None])
    distance=base[aa]+shifts[rr]
    points=world_to_model(origins[rr]+distance[:,None]*dirs[rr])
    visible=visible_camera_mask(camera,points)
    points,distance=points[visible],distance[visible]
    ijk=np.floor(points/(args.voxel_m*scale)).astype(np.int32)
    keys=packed(ijk)
    center=(ijk+.5)*(args.voxel_m*scale)
    residual=np.square(points-center).sum(1)
    order=np.lexsort((residual,keys))
    _,first=np.unique(keys[order],return_index=True)
    one=order[first]
    return {'xyz':points[one],'distance_m':distance[one],'keys':keys[one]},occupancy,{
        'usable_top_hits':len(hits),'forward_subsample_rays':len(chosen),
        'physical_ray_samples':len(rr),'unmasked_front_samples':int(visible.sum()),
        'distinct_free_voxels':len(one),
    }


def keep_points(rows,all_free,support,occupied,scale,args,raw):
    keys=rows['keys']
    i=np.searchsorted(all_free,keys)
    count=support[i]
    keep=count>=args.min_support
    rejected=np.zeros(len(keys),bool)
    for dx,dy,dz in product((-1,0,1),repeat=3):
        shift=(dx*STRIDE+dy)*STRIDE+dz
        rejected |= in_sorted(occupied,keys+shift)
    keep &= ~rejected
    rng=np.random.default_rng(14417+raw)
    allowed=np.flatnonzero(keep)
    selected=[]
    # Keep close obstacles represented, despite the larger volume far away.
    depth=rows['distance_m']
    fractions=[.35,.35,.30]
    bins=[(0,6),(6,15),(15,np.inf)]
    for fraction,(lo,hi) in zip(fractions,bins):
        group=allowed[(depth[allowed]>=lo)&(depth[allowed]<hi)]
        selected.extend(rng.permutation(group)[:int(fraction*args.max_samples)])
    if len(selected)<args.max_samples:
        missing=np.setdiff1d(allowed,np.asarray(selected,dtype=np.int64))
        selected.extend(rng.permutation(missing)[:args.max_samples-len(selected)])
    chosen=np.asarray(sorted(selected),dtype=np.int64)
    confidence=.45+.55*np.clip((count[chosen]-1)/5.,0,1)
    return {'xyz':rows['xyz'][chosen],'weight':confidence.astype(np.float32),
            'support':count[chosen].astype(np.uint16),'range_m':depth[chosen]},{
        'multi_scan_before_surface_veto':int((count>=args.min_support).sum()),
        'supported_and_clear_of_hits':len(allowed),'retained':len(chosen),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rays',type=Path,required=True)
    parser.add_argument('--camera-cache',type=Path,required=True)
    parser.add_argument('--transform',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--voxel-m',type=float,default=.22)
    parser.add_argument('--interval-m',type=float,default=.30)
    parser.add_argument('--max-distance-m',type=float,default=30.)
    parser.add_argument('--max-rays',type=int,default=6000)
    parser.add_argument('--max-samples',type=int,default=2048)
    parser.add_argument('--min-support',type=int,default=2)
    args=parser.parse_args()
    assert args.min_support>=2 and args.max_rays>=1 and args.max_samples>=1
    transform=np.loadtxt(args.transform)
    scale=float(np.linalg.norm(transform[0,:3]))
    assert np.allclose(transform[:3,:3]@transform[:3,:3].T,scale**2*np.eye(3),atol=1e-8,rtol=0)
    args.work.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True)
    input_inventory=args.rays/'inventory.json'
    source=json.loads(input_inventory.read_text())['frames']
    assert set(map(int,source))==set(TRAIN)
    free,occupied=[],[]
    frames={}
    for raw in TRAIN:
        ray_path=args.rays/f'{raw:03}.npz'
        assert hash_file(ray_path)==source[str(raw)]['sha256']
        camera_path=args.camera_cache/f'camera_{raw:03}.npz'
        with np.load(ray_path,allow_pickle=False) as rays,np.load(camera_path,allow_pickle=False) as camera:
            rows,hits,info=collect_frame(rays,camera,transform,scale,args,raw)
        free.append(rows['keys'])
        occupied.append(hits)
        frames[raw]=dict(info,camera_sha256=hash_file(camera_path))
        np.savez_compressed(args.work/f'{raw:03}.npz',**rows)
        if raw%20==0:
            print('RAY_VOXELS',raw,info,flush=True)
    keys,support=np.unique(np.concatenate(free),return_counts=True)
    del free
    surfaces=np.unique(np.concatenate(occupied))
    del occupied
    for raw in TRAIN:
        with np.load(args.work/f'{raw:03}.npz',allow_pickle=False) as rows:
            result,stats=keep_points(rows,keys,support,surfaces,scale,args,raw)
        path=args.output/f'{raw:03}.npz'
        np.savez_compressed(path,**result)
        frames[raw].update(stats,sha256=hash_file(path))
        if raw%20==0:
            print('CONFIRMED_VOXELS',raw,stats,flush=True)
    meta={'method':'calibrated_TOP_first_returns_multi_scan_voxel_support',
          'train_raws':list(TRAIN),'holdout_used':0,'true_emitter_origin':True,
          'input_inventory_sha256':hash_file(input_inventory),'scale_model_per_meter':scale,
          'transform_sha256':hash_file(args.transform),
          'parameters':{key:value for key,value in vars(args).items() if not isinstance(value,Path)},
          'occupied_veto':'Veto the voxel and its 26 neighbors around each measured TOP hit across training times.',
          'frames':frames,'unique_free_voxels':len(keys),'unique_hit_voxels':len(surfaces),
          'total_retained':sum(row['retained'] for row in frames.values()),
          'nonempty_frames':sum(row['retained']>0 for row in frames.values())}
    (args.output/'inventory.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    assert meta['total_retained']>0
    print('TOP_FREE_SPACE_READY',meta['total_retained'],meta['nonempty_frames'],flush=True)


if __name__=='__main__':
    main()
