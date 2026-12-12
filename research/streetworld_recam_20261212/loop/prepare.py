"""Build a remote-only RGB-D cache, with each camera tied to its own exposure."""
from pathlib import Path
import cv2, json, hashlib, numpy as np, time, concurrent.futures as cf
HERE=Path(__file__).resolve().parent
J=HERE.parents[1]
M=J/'s1_multiview_a9_20261204/data'
A=J/'hugsim_alignment_20261206'
R=J/'S1_front3_recam199_20261211'
CAMS=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT']
W,H=416,240
SHA='1430ef8bcf1d4791980d3bb15fb8a1225addb8e0a83f9dce46dfb36cecdebc33'
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,data):
    p=Path(p); p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.part')
    t.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()))
    t.replace(p)
def nearest(z):
    d,j=cv2.distanceTransformWithLabels(np.uint8(z==0),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    out=np.r_[0.,z[z>0]][j].astype('float32')
    out[d>22]=100.
    return cv2.medianBlur(out,5),d
def prepare():
    cv2.setNumThreads(1)
    dest=HERE/'cache';dest.mkdir(exist_ok=True)
    import gzip
    frames=json.loads(gzip.open(A/'data/physics/map_tracks.json.gz','rt').read())['frames']
    mapping=read(A/'data/actor_mapping.json')['track_to_owner']
    source=R/'recam/prepared/keep/manifest.json'
    meta=read(source); assert meta['identity']['checkpoint_sha256']==SHA
    views={(r['raw'],r['camera']):r for r in meta['rows']}
    assert len(views)==597
    dep=sha(source)
    rows={}
    for c in CAMS:
        complete=read(R/f'recam/merged/keep/{c}/complete.json')
        assert complete['source_manifest_sha256']==dep and complete['checkpoint_sha256']==SHA and complete['route']=='keep'
        assert len(complete['rows'])==199
        for r in complete['rows']: rows[r['raw'],c]=r
    def one(raw):
        f=frames[raw];offset=np.array(f['map_offset'])
        points={mapping[o['track_id']]:o for o in f['boxes'] if o['track_id'] in mapping}
        tensors={}; stats=[]
        for k,c in enumerate(CAMS):
            r=rows[raw,c]; v=views[raw,c]
            assert sha(r['frame_path'])==r['frame_sha256'] and v['source_target_pose_max_error']==0
            im=cv2.imread(r['frame_path']); assert im.shape==(480,832,3)
            assert hashlib.sha256(im[:,:,::-1].tobytes()).hexdigest()==r['frame_rgb_sha256']
            cond=cv2.imread(v['condition']['path']); assert sha(v['condition']['path'])==v['condition']['sha256']
            K=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])@np.array(v['K_processed_pixel_center'])
            T=np.array(v['T_source_world_from_camera']); T[:3,3]+=offset
            assert np.max(abs(T[:3,:3].T@T[:3,:3]-np.eye(3)))<1e-6
            assert abs(v['timestamp_s']-f['timestamp_us']*1e-6)<.1
            # Map 480 x 320 geometry onto the crop used by the released ReCam pipeline.
            u,y=np.meshgrid(np.arange(W,dtype='float32'),np.arange(H,dtype='float32'))
            xx=(u+.5)*480/W-.5; yy=((y+.5)*2+38)*320/555-.5
            def crop(a):return cv2.remap(a,xx,yy,cv2.INTER_NEAREST)
            name=f'{raw:03}_{c}'
            lidar=np.load(M/f'lidar_fast/{name}.npz')['depth']
            z,dist=nearest(lidar)
            labels=cv2.imread(str(M/f'masks/{name}.png'),0)
            files={'lidar':sha(M/f'lidar_fast/{name}.npz'),'masks':sha(M/f'masks/{name}.png')}
            if k==1:
                p=R/f'qwen/layers/{raw:03d}'
                info=read(p/'receipt.json')
                assert info['checkpoint_sha256']==SHA
                fp=p/'layers_float32.npz'
                assert sha(fp)==info['files'][fp.name]
                files['layers']=info['files'][fp.name]
                with np.load(fp) as a:
                    depth=a['joint_depth'][0]/info['scale']; al=a['joint_alpha'][0]
                    weights=a['joint_visible_owners']; owners=np.array(info['owners'],dtype='uint8')
                labels=owners[weights.argmax(0)]
                z=np.where((al>.3)&(depth>1)&(depth<100),depth,z)
                labels[al<.3]=0
            else:
                # Side LiDAR maps exclude actors. Approximate their surfaces by ray-box entry.
                pix=np.stack(np.meshgrid(np.arange(480),np.arange(320))+[np.ones((320,480))],axis=-1)
                dirs=pix @ np.linalg.inv(np.array(v['K_native'])).T @ T[:3,:3].T
                for tag in np.unique(labels):
                    if tag not in points: continue
                    obj=points[tag]; cs,sn=np.cos(obj['yaw']),np.sin(obj['yaw'])
                    rot=np.array([[cs,-sn,0],[sn,cs,0],[0,0,1]])
                    sel=labels==tag
                    orig=(T[:3,3]-offset-np.array(obj['xyz']))@rot; ray=dirs[sel]@rot
                    half=np.array(obj['dimensions'])/2
                    a=(-orig-half)/(ray+1e-12); b=(-orig+half)/(ray+1e-12)
                    near=np.minimum(a,b).max(1);far=np.maximum(a,b).min(1)
                    ok=(far>near)&(near>.3)
                    z[sel]=np.where(ok,near,z[sel]);labels[sel]=np.where(ok,tag,0)
            z=crop(np.asarray(z,'float32'));labels=crop(labels)
            assert np.isfinite(z).all() and z.min()>0
            for nm,x in [('rgb',cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)),('native',cv2.resize(cond,(W,H),interpolation=cv2.INTER_AREA)),('z',z),('tag',labels),('K',K),('T',T)]:
                tensors[f'{nm}{k}']=x
            stats.append(dict(raw=raw,camera=c,source_sha=r['frame_sha256'],files=files,exposure_s=v['timestamp_s'],lidar_support=float((lidar>0).mean()),far_fill=float((z>=99).mean()),actor_pixels=int(np.isin(labels,list(points)).sum())))
        p=dest/f'{raw:03d}.npz'
        np.savez(p,**tensors)
        return dict(raw=raw,views=stats,sha=sha(p))
    with cf.ThreadPoolExecutor(4) as pool:
        seq=list(range(70,151))+list(range(70))+list(range(151,199))
        info=[]
        for row in pool.map(one,seq):
            info.append(row)
            if len(info)%20==0:print(len(info),'verified',flush=True)
    write('cache/index.json',dict(rows=sorted(info,key=lambda x:x['raw']),source_sha256=dep,step_sha256=SHA))
if __name__=='__main__':prepare()
