"""Pose-only queries. The renderer sees the anchor, measurements and camera geometry only."""
import os,json,gzip,hashlib,math,numpy as np,cv2,time
from pathlib import Path
W=Path(__file__).resolve().parent
J=W.parents[1];B=J/'streetworld_recam_20261212';L=B/'loop';V=W.parent/'visual'
A=J/'hugsim_alignment_20261206/data'
M=J/'S1_front3_recam199_20261211/recam/prepared/keep/manifest.json'
S=J/'S1_front3_vehicle_box_only_20261210'
CAMS=('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT')
Q=range(70,151)
assert os.getenv('CUDA_VISIBLE_DEVICES')=='' and set(os.sched_getaffinity(0))=={12,13}
cv2.setNumThreads(1)
def read(p):return json.loads(Path(p).read_bytes())
def write(p,d):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.writing')
    t.write_text(json.dumps(d,allow_nan=False,default=lambda x:x.tolist(),ensure_ascii=False))
    t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def m4(obj):
    c,s=math.cos(obj['yaw']),math.sin(obj['yaw'])
    return np.array([[c,-s,0,obj['x']],[s,c,0,obj['y']],[0,0,1,obj['z']],[0,0,0,1.]])
def objects(frame,mapping):
    out={}
    for b in frame['boxes']:
        if b['type']!=1:continue
        key=b['track_index'];tag=mapping.get(b['track_id'])
        x,y,z=np.array(b['xyz'])+frame['map_offset']
        length,width,height=b['dimensions']
        out[key]=dict(id=f'A{key}',tag=tag,x=x,y=y,z=z,yaw=b['yaw'],length=length,width=width,height=height,type=1)
    return out
def setup():
    framepath=A/'physics/map_tracks.json.gz';frames=json.loads(gzip.open(framepath).read())['frames']
    mapping=read(A/'actor_mapping.json')['track_to_owner']
    views={(r['raw'],r['camera']):r for r in read(M)['rows']}
    physical={(r['raw'],r['camera']):r for r in read(read(S/'config_C.json')['front3_views'])}
    history=read(W.parent/'wosac/inputs/local065.json')
    initial={r['id']:r['states'][-1] for r in history['tracks']}
    roster=objects(frames[70],mapping)
    tags={o['tag']:i+1 for i,o in roster.items() if o['tag'] is not None}
    assert len(tags)==13
    ids={b['track_index']:b['track_id'] for f in frames for b in f['boxes']}
    assert all(ids[b['track_index']]==b['track_id'] for f in frames for b in f['boxes'])
    for tag,i in tags.items():
        assert np.max(abs(m4(roster[i-1])[:3,3]-initial[i][:3]))<1e-5
    meta={};errors=[];travels=[];angle=[];exp=[];offsets=[];poses=[];intrinsics=[];crops=[]
    for i in Q:
        frame=frames[i];O=np.asarray(frame['map_offset']);offsets.append(np.linalg.norm(O-frames[70]['map_offset']))
        cam=[]
        with np.load(L/f'cache/{i:03d}.npz') as z:
            for k,name in enumerate(CAMS):
                v=views[i,name];ph=physical[i,name]
                assert v['raw']==i and v['source_timestamp_s']==v['condition_timestamp_s']==v['timestamp_s']
                T=np.array(v['T_source_world_from_camera']);assert np.array_equal(T,ph['T_source_world_from_camera'])
                T[:3,3]+=O
                K=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])@v['K_processed_pixel_center']
                intrinsics.append(np.max(abs(K-z[f'K{k}'])))
                poses.append(np.max(abs(T-z[f'T{k}'])))
                K0=np.array(ph['K'])
                assert np.max(abs(K0-v['K_native']))<1e-7
                aff=np.array([[416/480,0,.5*416/480-.5],[0,555/640,.5*555/640-19-.5],[0,0,1.]])
                crops.append(np.max(abs(aff@K0-K)))
                assert np.max(abs(T[:3,:3].T@T[:3,:3]-np.eye(3)))<1e-6
                if i==70:D=np.eye(4);T0=T
                else:
                    T0=meta[70]['cams'][k]['T']
                    D=T@np.linalg.inv(T0)
                    assert np.max(abs(K-meta[70]['cams'][k]['K']))<1e-7
                errors.append(np.max(abs(D@T0-T)))
                dist=np.linalg.norm(T[:3,3]-T0[:3,3]);travels.append(dist)
                ang=math.degrees(math.acos(np.clip((np.trace(D[:3,:3])-1)/2,-1,1)));angle.append(ang)
                lag=v['timestamp_s']-frame['timestamp_us']*1e-6;exp.append(lag)
                cam.append(dict(T=T,K=K,D=D,dist=dist,angle=ang,lag=lag))
        obs=objects(frame,mapping)
        matched={i-1 for i in tags.values()}&set(obs)
        for j in matched:assert obs[j]['tag']==roster[j]['tag']
        remove=sorted(set(tags)-{obs[j]['tag'] for j in matched})
        moves={roster[j]['tag']:m4(obs[j])@np.linalg.inv(m4(roster[j])) for j in matched} if i>70 else {}
        E=np.array(frame['ego']);center=(E@np.array([1.458,0,.9,1]))[:3]+O
        if i==70:assert np.max(np.abs(center-np.array(initial[0][:3])))<1e-6
        e0=np.array(frames[i-1]['ego'])
        v=np.dot(E[:3,3]-e0[:3,3],e0[:3,0])/((frame['timestamp_us']-frames[i-1]['timestamp_us'])*1e-6)
        h=math.atan2(E[1,0],E[0,0])
        meta[i]=dict(raw=i,cams=cam,remove=remove,motions=moves,unsupported=sorted(set(obs)-matched),actors=obs,
            new=sorted(set(obs)-set(roster)),lost=sorted(set(roster)-set(obs)),speed=float(max(0.,v)),yaw=h,ego=center)
    assert max(poses+intrinsics+crops+errors)<1e-6
    summary=dict(camera_order=CAMS,anchor=70,queries=243,log_cars_070=len(roster),tag_to_log_index={t:i-1 for t,i in tags.items()},
        unsupported_at_anchor=meta[70]['unsupported'],absent_tags=sorted({x for v in meta.values() for x in v['remove']}),
        arrivals=sorted({x for v in meta.values() for x in v['new']}),arriving_tags=sorted({q['tag'] for v in meta.values() for a,q in v['actors'].items() if a in v['new'] and q['tag'] is not None}),
        departures=sorted({x for v in meta.values() for x in v['lost']}),max_camera_motion_m=max(travels),max_rotation_deg=max(angle),exposure_lag_s=[min(exp),max(exp)],
        max_map_offset_change_m=max(offsets),max_K_delta=max(intrinsics),max_T_delta=max(poses),max_affine_error=max(crops),max_chain_error=max(errors),
        source_sha=sha(M),track_sha=sha(framepath),mapping_sha=sha(A/'actor_mapping.json'))
    return meta,summary
if __name__=='__main__':
    meta,s=setup()
    write(W/'geometry.json',s)
    print(s,flush=True)
    for i in Q[::10]:
        q=meta[i];print(i,round(q['speed'],2),[round(c['dist'],3) for c in q['cams']],q['remove'],q['new'])
