"""Within-state comparison only. Neither synthesized stream is ground truth."""
from inputs import *
import sys
L=J/'streetworld_recam_20261212/loop'
ordered=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT']
def pose(obj):
    c,s=math.cos(obj['yaw']),math.sin(obj['yaw'])
    return np.array([[c,-s,0,obj['x']],[s,c,0,obj['y']],[0,0,1,obj['z']],[0,0,0,1]])
def collect(ds,native=None):
    r2=read(L/'r2/cases/recam.json')
    records=[]
    for i,s in enumerate(r2['states']):
        raw=s['raw']; assert raw==70+i
        delta=pose(s['ego'])@np.linalg.inv(pose(s['ref_ego']))
        T=ds.T[raw].copy()
        # native_worker applies delta in map space, convert composite transform back to camera space.
        true_center=T[:3,3]+T[:3,:3]@np.array([1.458,0.,.9])
        off=np.array([s['ref_ego'][k] for k in ['x','y','z']])-true_center
        T[:3,3]+=off;T=delta@T;T[:3,3]-=off
        # Independent projection test using the calibration consumed by the closed-loop renderer.
        with np.load(L/f'cache/{raw:03d}.npz') as z:
            for j,c in enumerate(ordered):
                actual=delta@z[f'T{j}']
                estimate=T@np.linalg.inv(ds.T[raw])@np.array(ds.keys[raw,c]['T_target_world_from_camera'])
                estimate[:3,3]+=off
                assert np.max(np.abs(actual-estimate))<1e-6
                K=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])@ds.keys[raw,c]['K_processed_pixel_center']
                assert np.max(np.abs(z[f'K{j}']-K))<1e-6
        prev=r2['states'][max(i-1,0)]
        rate=math.remainder(s['ego']['yaw']-prev['ego']['yaw'],2*math.pi)*10
        pair={}
        for method,folder in [('recam',L/'r2/frames/recam'),('native',native)]:
            if folder is None:continue
            input_name=f'{raw:03d}.png' if method=='native' else f'raw{raw:03d}.png'
            im=cv2.imread(str(folder/input_name))
            assert im.shape==(240,1248,3)
            if method=='recam':assert hashlib.sha256(im[:,:,::-1].tobytes()).hexdigest()==s['rgb_sha']
            imgs={c:ds.black for c in BACK}
            for j,(c,x) in enumerate(zip(ordered,np.hsplit(im,3))):
                if method=='native':assert hashlib.sha256(x.tobytes()).hexdigest()==s['vision']['views'][j]['native_rgb_sha'],(raw,j)
                imgs[c]=np.ascontiguousarray(x)
            pair[method]=imgs
        records.append((raw,T,s['ego']['v'],rate,pair,float(np.linalg.norm([(s["ego"][k]-s["ref_ego"][k]) for k in ("x","y")]))))
    assert len(records)==81
    print('verified',81*len(records[0][-2])*3,'camera views',max(v[-1] for v in records),flush=True)
    return records
if __name__=='__main__':
    if sys.argv[1]=='audit':
        collect(Dataset(),Path(sys.argv[2]) if len(sys.argv)>2 else None)
        exit()
    from policy import Planner
    dest=W/sys.argv[1];dest.mkdir()
    obs=collect(Dataset(),Path(sys.argv[2]))
    pl=Planner();res={}
    for method in ['native','recam']+(['blank'] if '--blank' in sys.argv else []):
        rows=[]
        for ph in range(5):
            for i,T,v,r,pair,_ in obs[ph::5]:
                images=pair[method] if method!='blank' else {k:np.zeros_like(x) for k,x in pair['native'].items()}
                rows.append(pl.run(i,f'pair-{method}-{ph}',method,images,T,v,r))
            print('paired',method,ph,pl.count,flush=True)
        rows.sort(key=lambda x:x['raw'])
        res[method]=np.asarray([r['plan'] for r in rows])
        write(dest/(method+'.json'),rows)
    e=np.linalg.norm(res['native']-res['recam'],axis=2)
    report=dict(states=81,views=486,identical_native_base_sha=243,mean_pair_L2_1s_m=e[:,:2].mean(),mean_pair_L2_3s_m=e.mean(),by_horizon_m=e.mean(0),first_second_each=e[:,:2].mean(1),raw_start=70,raw_end=150,same_position_offset_m=[v[-1] for v in obs],n=pl.count,photographic_ground_truth=False)
    if 'blank' in res:
        for key in ['native','recam']:
            delta=np.linalg.norm(res[key]-res['blank'],axis=2)
            report[key+'_vs_blank']=dict(one_s_m=delta[:,:2].mean(),three_s_m=delta.mean(),by_horizon_m=delta.mean(0),first_second_each=delta[:,:2].mean(1))
    write(dest/'matched_summary.json',report)
    print('absolute divergence only',e[:,:2].mean(),flush=True)
