"""Independent R3 CPU acceptance. No imports from loop/world, labels or physics.

Recompute each BEV cell and 720 horizontal ranges. Test all oriented boxes
including replay-only pairs. Re-evaluate upstream policies on the saved inputs.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'repo'))
from bridge import TrajectoryFollower
LOOP = HERE.parent/'loop'
DATA = LOOP/'r3'
MAP = HERE.parents[1]/'hugsim_alignment_20261206/data/physics'
POLICY = HERE/'repo/streetworld/policy/trajectory_idm_policy.py'
U, V = np.meshgrid(np.arange(-19.75,60.,.5),np.arange(-19.75,20.,.5),indexing='ij')
BYTES = lambda p: sha256(p.read_bytes()).hexdigest()
READ = lambda p: json.loads(p.read_text())
NAMES = ('ego','rear','A9','A3')


def xy(v):
    return np.asarray([v['x'],v['y']])


def xy_polygon(v):
    c,s=math.cos(v['yaw']),math.sin(v['yaw'])
    f=.5*v['length']*np.array([c,s])
    l=.5*v['width']*np.array([-s,c])
    return xy(v)+np.array([f+l, -f+l, -f-l, f-l])


def reference_path(v, begin=-90):
    return [[v['x']+i,v['y']+.004*i] for i in range(begin,121)]


def follower(route, v):
    return TrajectoryFollower(route,v,target_kmh=52. if v['id']=='rear' else 28.,
                              front_distance=2.4,react_time=1.25)


def actor_inputs(state, case, by_id):
    ego=state['ego']
    if case=='blind':
        return []
    if case=='oracle':
        return [v for v in state['agents'] if v['type']==1]
    out=[]
    for key,(_,ratio,_) in state['vision']['matches'].items():
        o=by_id[key]
        point=xy(o)+(xy(o)-xy(ego))*(.3*(ratio-1.))
        out.append(dict(o,x=point[0],y=point[1]))
    return out


def verify_actions(case, data):
    states=data['states']
    start=states[0]['ego']
    route=np.asarray(data['steering_route_xy'])
    assert np.array_equal(route,np.asarray(reference_path(start)))
    delta=route[-1]-route[0]
    axis=delta/np.linalg.norm(delta)
    start_clearances=[]; end_clearances=[]; lateral=[]
    by_id={v['id']:v for v in states[0]['agents']+[start]}
    policies={k:follower(route if k in ('ego','rear') else reference_path(by_id[k]),by_id[k]) for k in NAMES}
    longer=follower(reference_path(start,-140),by_id['rear'])
    old=follower(reference_path(start,-10),by_id['rear'])
    prev={k:0. for k in NAMES}
    err=0.; normalized=0.; extended=np.zeros(2); clipped=np.zeros(2)
    for i,state in enumerate(states):
        by_id={o['id']:o for o in state['agents']+[state['ego']]}
        rear=by_id['rear']
        # Include the rear axle used by pure pursuit, as well as the center.
        point=xy(rear)
        aft=point-policies['rear'].ctrl.REAR_WHEELBASE*np.array([math.cos(rear['yaw']),math.sin(rear['yaw'])])
        start_clearances.append(float((aft-route[0])@axis))
        end_clearances.append(float((route[-1]-point)@axis))
        lateral.append(float(abs((point-route[0])@np.array([-axis[1],axis[0]]))))
        if i==len(states)-1:
            assert 'actions' not in state
            break
        for k in NAMES:
            p=policies[k]
            nearby=actor_inputs(state,case,by_id) if k=='ego' else [
                v for key,v in by_id.items() if key!=k and v['type']==1]
            steer,pedal=p.act(by_id[k],nearby)
            recorded=state['actions'][k]
            command=np.array([steer,pedal])
            normalized=max(normalized,float(np.max(np.abs(command-recorded['idm_norm']))))
            if k=='rear':
                extended=np.maximum(extended,np.abs(command-longer.act(rear,nearby)))
                clipped=np.maximum(clipped,np.abs(command-old.act(rear,nearby)))
            angle=min(prev[k]+.045,max(prev[k]-.045,steer*p.steer_limit))
            prev[k]=angle
            accel=pedal*(4.5 if pedal<0 else p.accel_limit)
            if k=='ego' and case=='brake' and 15<=i<30:
                accel=-3.
            if k=='ego' and case=='yield' and 15<=i<55:
                ego=state['ego']; obj=by_id['A3']
                h1=np.array([math.cos(ego['yaw']),math.sin(ego['yaw'])])
                gap=float((xy(obj)-xy(ego))@h1)-.5*(ego['length']+obj['length'])
                if 0<gap<15:
                    accel=min(accel,-min(3.,ego['v']**2/(2*max(gap-3.,.25))))
            err=max(err,abs(recorded['steer']-angle),abs(recorded['a']-min(2.5,max(-4.5,accel))))
    assert normalized<1.e-12 and err<1.e-12
    assert min(start_clearances)>0 and min(end_clearances)>0
    assert max(extended)<1.e-6
    return dict(controllers_recomputed=4*(len(states)-1),max_idm_error=normalized,max_action_error=err,
                rear_axle_min_distance_from_route_start_m=min(start_clearances),
                rear_center_min_distance_to_route_end_m=min(end_clearances),max_lateral_m=max(lateral),
                extra_50m_max_normalized_steer_pedal_delta=extended.tolist(),
                old_short_route_max_normalized_steer_pedal_delta=clipped.tolist())


def static_source():
    with np.load(MAP/'ground_cache.npz') as z, np.load(MAP/'measured_world.npz') as m:
        xyz=m['static_local']
        digest=sha256(xyz.tobytes()).hexdigest()
        assert digest==str(z['signature'])
        cloud=xyz[~z['mask']]+m['origin_world']
    return cloud[np.argsort(cloud[:,2])],digest


def verify_boxes(row,polygons,summary,overlap):
    ids=[v['id'] for v in row['agents']]
    agents=row['agents']+[row['ego']]
    for i,a in enumerate(agents):
        for j in range(i+1,len(agents)):
            b=agents[j]
            if abs(a['z']-b['z'])>.5*(a['height']+b['height']):
                continue
            if math.hypot(a['x']-b['x'],a['y']-b['y'])>.5*(
                    math.hypot(a['length'],a['width'])+math.hypot(b['length'],b['width'])):
                continue
            if not polygons[i].intersects(polygons[j]):
                continue
            pair=tuple(sorted([a['id'],b['id']]))
            if 'ego' in pair:
                kind='ego_endpoint'
            elif set(pair)&set(row['controlled']):
                kind='controlled_npc'
            else:
                kind='replay_only'
            overlap[kind]['/'.join(pair)].append(row['raw'])
            summary[kind]+=1


def verify_labels(row, path, index_row, cloud, counts, overlaps):
    assert BYTES(path)==index_row['labels']
    obs=row['agents']
    ego=row['ego']
    ids=[o['id'] for o in obs]
    assert sorted(ids)==row['roster'] and len(set(ids))==len(ids)
    with np.load(path,allow_pickle=False) as z:
        assert z['ids'].tolist()==ids
        boxes=np.asarray([[o[k] for k in ('x','y','z','yaw','length','width','height','v')] for o in obs])
        assert np.array_equal(z['boxes'],boxes)
        assert bool(z['road_valid'])==row['feasible'] and float(z['reward'])==row['reward']
        occupied,owners,ranges=z['occupancy'],z['owner'],z['range_m']
        c,s=math.cos(ego['yaw']),math.sin(ego['yaw'])
        assert np.allclose(z['ego'],[[c,-s,0,ego['x']],[s,c,0,ego['y']],[0,0,1,ego['z']],[0,0,0,1]],atol=1.e-12,rtol=0.)
    assert occupied.shape==(160,80) and owners.shape==ranges.shape==(720,)
    expected_grid=np.full((160,80),-1,dtype=np.int16)
    center=xy(ego)
    z0=ego['z']-.15
    lo,hi=cloud[:,2].searchsorted((z0-.1,z0+.1))
    pts=cloud[lo:hi]-np.r_[center,z0]
    pts=pts[np.linalg.norm(pts,axis=1)<65.]
    x,y=pts[:,0],pts[:,1]
    radius=np.hypot(x,y)
    # Global bearing minus ego yaw, independently of the label generator's matrix.
    bins=(np.rint((np.arctan2(y,x)-ego['yaw'])*360/np.pi).astype(int)+360)%720
    depth=np.full(720,np.inf)
    np.minimum.at(depth,bins,radius)
    expected_owner=np.where(np.isfinite(depth),0,-1)
    ii=np.floor(40+2*(x*c+y*s)).astype(int)
    jj=np.floor(40+2*(-x*s+y*c)).astype(int)
    good=(ii>=0)&(ii<160)&(jj>=0)&(jj<80)&(radius>0)
    expected_grid[ii[good],jj[good]]=0
    # Occupancy is a footprint projection. Ranges use a height slice.
    world_x=ego['x']+c*U-s*V
    world_y=ego['y']+s*U+c*V
    angles=ego['yaw']+np.deg2rad(np.arange(-180.,180.,.5))
    dx,dy=np.cos(angles),np.sin(angles)
    polygons=[]
    for j,o in enumerate(obs,1):
        corners=xy_polygon(o)
        poly=Polygon(corners)
        polygons.append(poly)
        inside=shapely.intersects_xy(poly,world_x,world_y)
        expected_grid[inside]=j
        if abs(o['z']-z0)>.5*o['height']:
            continue
        # Each ray is intersected against four finite edges in world coordinates.
        q=corners-center
        edges=np.roll(corners,-1,axis=0)-corners
        ux,uy=edges[:,0:1],edges[:,1:2]
        ax,ay=q[:,0:1],q[:,1:2]
        den=dx*uy-dy*ux
        with np.errstate(divide='ignore',invalid='ignore'):
            t=(ax*uy-ay*ux)/den
            frac=(ax*dy-ay*dx)/den
        eligible=(frac>=0)&(frac<=1)&(t>0)&(t<=65.)&(np.abs(den)>1.e-12)
        new=np.where(eligible,t,np.inf).min(axis=0)
        visible=new<depth
        depth[visible]=new[visible]
        expected_owner[visible]=j
    verify_boxes(row,polygons+[Polygon(xy_polygon(ego))],counts,overlaps)
    assert np.array_equal(expected_grid,occupied),(path,'grid',np.count_nonzero(expected_grid!=occupied))
    assert np.array_equal(expected_owner,owners),(path,'owner',np.count_nonzero(expected_owner!=owners))
    depth[~np.isfinite(depth)]=0.
    residual=np.abs(depth-ranges)
    assert residual.max()<5.e-6,(path,'range',residual.max())
    counts.update(states=1,npc_boxes=len(obs),cells=occupied.size,rays=owners.size,
                  dynamic_rays=int((owners>0).sum()),static_rays=int((owners==0).sum()),
                  unknown_rays=int((owners<0).sum()),ego_flags=int(row['collision']))
    assert int((owners>0).sum())==index_row['dynamic_rays'] and int((owners<0).sum())==index_row['unknown_rays']
    assert int((owners==ids.index('A9')+1).sum())==index_row['lead_rays']
    assert int((occupied==ids.index('A9')+1).sum())==index_row['lead_cells']
    return float(residual.max()),float(residual[owners>0].max(initial=0.))


def main():
    manifest=READ(DATA/'labels.json')
    assert manifest['sha']==BYTES(DATA/'labels/index.json')
    index=READ(DATA/'labels/index.json')
    cases={}
    cloud,signature=static_source()
    total=Counter()
    err=np.zeros(2)
    assert set(index)=={'recam','brake','yield','native','blind','oracle'}
    for case in sorted(index):
        src=DATA/'cases'/(case+'.json')
        data=READ(src)
        assert data['case_id']==case and data['dt_s']==.1
        assert data['policy_sha']==BYTES(POLICY) and data['code']['bridge.py']==BYTES(HERE/'bridge.py')
        assert data['code']['world.py']==BYTES(LOOP/'world.py')
        assert BYTES(src)==manifest['cases'][case]['sha']
        assert len(data['states'])==len(index[case])
        controls=verify_actions(case,data)
        stats=Counter(controlled_npc=0,replay_only=0,ego_endpoint=0)
        overlap=defaultdict(lambda:defaultdict(list))
        maximum=np.zeros(2)
        for row,brief in zip(data['states'],index[case]):
            assert row['raw']==brief['raw']
            path=DATA/'labels'/case/f"raw{row['raw']:03}.npz"
            maximum=np.maximum(maximum,verify_labels(row,path,brief,cloud,stats,overlap))
        assert stats['controlled_npc']==manifest['cases'][case]['hits']
        assert stats['npc_boxes']==manifest['cases'][case]['boxes']
        assert stats['dynamic_rays']==manifest['cases'][case]['dynamic_returns']
        assert stats['unknown_rays']==manifest['cases'][case]['unknown_rays']
        cases[case]=dict(sha256=BYTES(src),**stats,**controls,max_range_error_m=maximum[0],
                         max_dynamic_range_error_m=maximum[1],overlaps_raw=overlap)
        total.update(stats)
        err=np.maximum(err,maximum)
        print(case,stats,maximum,flush=True)
    assert total['rays']==sum(total[k] for k in ('static_rays','dynamic_rays','unknown_rays'))
    report=dict(status='PASS',run='r3',script_sha256=BYTES(Path(__file__)),labels_sha256=BYTES(DATA/'labels.json'),
                policy_sha256=BYTES(POLICY),world_sha256=BYTES(LOOP/'world.py'),bridge_sha256=BYTES(HERE/'bridge.py'),
                static_source_positions_sha256=signature,ground_cache_sha256=BYTES(MAP/'ground_cache.npz'),
                coverage='All saved states including anchor and terminal. Controls exclude terminal states.',
                method='Independent world-frame polygons, vertical intervals and ray/segment intersections. Shared recorded static obstacles.',
                controls='Unmodified StreetWorld TrajectoryIDMPolicy on the same recorded inputs, including intervention overrides and actuator limits.',
                route='R3 route starts 90 m behind actor. Sensitivity uses 140 m and historical 10 m. All use the same saved vehicle states.',
                overlaps='Sampled oriented footprints with vertical overlap. Ego swept-contact flags are counted separately.',
                road_valid='The serialized value is the composite feasible flag.',
                totals=dict(**total,decisions=total['states']-len(cases),
                            controllers_recomputed=sum(x['controllers_recomputed'] for x in cases.values()),
                            max_range_error_m=err[0],max_dynamic_range_error_m=err[1],
                            min_rear_axle_start_m=min(x['rear_axle_min_distance_from_route_start_m'] for x in cases.values()),
                            min_rear_center_end_m=min(x['rear_center_min_distance_to_route_end_m'] for x in cases.values()),
                            max_rear_lateral_m=max(x['max_lateral_m'] for x in cases.values()),
                            max_idm_error=max(x['max_idm_error'] for x in cases.values()),
                            max_action_error=max(x['max_action_error'] for x in cases.values()),
                            max_extra_50m_control_delta=max(max(x['extra_50m_max_normalized_steer_pedal_delta']) for x in cases.values())),
                cases=cases)
    with (HERE/'verify_r3.json').open('x') as f:
        f.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['totals'],flush=True)


if __name__=='__main__':
    main()
