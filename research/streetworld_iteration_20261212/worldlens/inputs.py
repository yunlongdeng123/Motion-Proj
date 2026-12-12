from pathlib import Path
import os,cv2,json,hashlib,numpy as np,math,time
cv2.setNumThreads(1)
W=Path(__file__).resolve().parent
J=W.parents[1]
R=J/'S1_front3_recam199_20261211/recam'
U=J/'closed_loop_hugsim_20261203'
REPO=U/'runtime_sources/UniAD_SIM'
CKPT=U/'weights/uniad_base_e2e_inference.pt'
CAMS=['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT']
BACK=['CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False,default=lambda x:x.tolist()))
    tmp.replace(p)
L2E=np.array([[0.,1.,0.,0.],[-1.,0.,0.,0.],[0.,0.,1.,1.8],[0.,0.,0.,1.]])
def project_k(k):
    A=np.array([[1600/832,0,.5*1600/832-.5],[0,900/480,.5*900/480-.5],[0,0,1.]])
    K=A@np.array(k)
    return dict(W=800,H=450,cx=K[0,2]/2,cy=K[1,2]/2,fovx=2*math.atan(800/K[0,0]),fovy=2*math.atan(450/K[1,1]))
class Dataset:
    def __init__(self):
        self.meta=read(R/'prepared/keep/manifest.json')
        self.keys={(r['raw'],r['camera']):r for r in self.meta['rows']}
        self.outputs={(r['raw'],c):r for c in CAMS for r in read(R/f'merged/keep/{c}/complete.json')['rows']}
        assert len(self.keys)==len(self.outputs)==597 and set(self.keys)==set(self.outputs)
        self.frames=read(J/'s1_multiview_a9_20261204/data/frames.json')
        self.T=np.asarray([i['T_world_from_ego'] for i in self.frames])
        self.t=np.array([i['timestamp_us'] for i in self.frames]);self.t=(self.t-self.t[0])*1e-6
        self.local=np.linalg.inv(self.T[0])@self.T
        self.yaw=np.unwrap(np.arctan2(self.local[:,1,0],self.local[:,0,0]))
        assert len(self.T)==199 and np.max(np.abs(np.diff(self.t)-.1))<.01
        self.ego_v=np.sum(np.diff(self.T[:,:3,3],axis=0)*self.T[:-1,:3,0],axis=1)/np.diff(self.t)
        self.omega=np.diff(self.yaw)/np.diff(self.t)
        self.backward=read(next((J/'hugsim_control_alignment_20261207/gpu_job/experiments').glob('formal_aligned_gyro_lidar_s1_retain*/out_uniad/*/trace/step_0000.json')))['input_info']['cam_params']
        self.black=np.zeros((480,832,3),np.uint8)
    def fields(self,i,T=None):
        if T is None:T=self.T[i]
        local=np.linalg.inv(self.T[0])@T
        x,y,z=local[:3,3]
        yaw=math.atan2(local[1,0],local[0,0])
        # relative unwrapped heading in continuous range, native parser negatives remapped by 2*pi
        j=max(i-1,0)
        cams={c:self.backward[c] for c in BACK}
        for c in CAMS:
            m=self.keys[i,c]
            cam=np.array(m['T_target_world_from_camera'])
            relative=np.linalg.inv(cam)@self.T[i]@L2E
            cams[c]=dict(intrinsic=project_k(m['K_processed_pixel_center']),l2c=relative.tolist())
        return dict(timestamp=float(self.t[i]),ego_rot=[0.,-yaw,0.],ego_pos=[-y,-z,x],ego_velo=float(self.ego_v[j]),ego_steer=0.,accelerate=0.,steer_rate=-float(self.omega[j]),command=2,cam_params=cams)
    def image(self,i,c,method,verify=False):
        row=self.keys[i,c];out=self.outputs[i,c]
        if method in ['actual','s1','recam']:
            if method=='recam':p,digest=out['frame_path'],out['frame_sha256']
            else:
                meta=row['source' if method=='actual' else 'condition']
                p,digest=meta['path'],meta['sha256']
            if verify:assert sha(p)==digest
            im=cv2.imread(p)
            assert im.shape==(480,832,3)
            return im
        a=self.image(i,c,'s1');b=self.image(i,c,'recam')
        if method=='mix':return cv2.addWeighted(a,.5,b,.5,0.)
        if method=='guard':
            # Delta gating computed from the two synthesized variants only.
            # Keep rendered edges and suppress large appearance changes.
            residual=cv2.absdiff(a,b).mean(2).astype(np.float32)
            local=cv2.blur(residual,(13,13))
            g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
            edge=cv2.morphologyEx(g,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))
            protect=np.maximum(np.clip((local-14)/22,0,1),np.clip((edge.astype('f')-24)/45,0,1))
            w=1-.9*cv2.GaussianBlur(protect,(11,11),2)
            return np.rint(a.astype('f')+w[:,:,None]*(b.astype('f')-a)).astype('uint8')
        raise ValueError(method)
    def images(self,i,method):
        return {**{c:self.image(i,c,method) for c in CAMS},**{c:self.black for c in BACK}}
if __name__=='__main__':
    ds=Dataset()
    assert sha(CKPT)=='3525040811bf284b25f2cc361dc29efca6176a4bc2f35b3af841725852228732'
    times=[];e=[];trans=[]
    for i in range(199):
        info=ds.fields(i)
        for c in CAMS:
            m=ds.keys[i,c]
            assert m['source_target_pose_max_error']==0 and m['lateral_offset_m']==0
            assert m['source_timestamp_s']==m['condition_timestamp_s']
            p=info['cam_params'][c]
            trans.append(np.max(np.abs(np.array(m['T_source_world_from_camera'])@p['l2c']-ds.T[i]@L2E)))
            K=m['K_processed_pixel_center'];pi=p['intrinsic']
            e.append(abs(800/math.tan(pi['fovx']/2)-K[0][0]*1600/832))
            times.append(m['timestamp_s']-ds.frames[i]['timestamp_us']/1e6)
            for s in ['actual','s1','recam']:ds.image(i,c,s,True)
    print('input audit OK',flush=True)
    priors={'input':R/'prepared/keep/manifest.json','model':CKPT,'config':REPO/'projects/configs/stage2_e2e/base_e2e.py','runner':REPO/'tools/closeloop/e2e.py','parser':REPO/'tools/closeloop/dataparser.py','data':W/'inputs.py'}
    receipt=dict(views=597,images=1791,streams=3,pose_max=max(trans),fx_max=max(e),exposure_offsets_s=[min(times),max(times)],duration_s=ds.t[-1],yaw_bounds=[min(ds.yaw),max(ds.yaw)],hashes={k:sha(p) for k,p in priors.items()})
    print(receipt);assert max(trans)<1e-6 and max(e)<1e-6
    write(W/'audit.json',receipt)
