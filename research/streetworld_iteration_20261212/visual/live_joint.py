"""Online single-anchor three-camera traffic experiment.
One decision consumes the observed camera triplet and own speed/yaw only. Every vehicle's next state
is computed from the same previous joint state. The renderer is always pinned to raw070.
"""
from joint import *
from guardian import QueueDriver
from online import NativeSensors
import subprocess,fcntl,tempfile
from types import SimpleNamespace
OFFSET=[-.07320941034027466,-.052908530124498504,.5287864887962024]
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def codebase():
    env=[ROOT/x for x in ['live_joint.py','joint.py','continuity.py','perception.py','driver.py','guardian.py','bridge_flow.py']]+[WOS/x for x in ['adaptive.py','idm.py','dynamics.py']]+[HERE/x for x in ['native_worker.py','online.py','sensors.py','cache/070.npz']]
    return {str(p.relative_to(p.parents[1])):sha(p) for p in env}
class Camera(NativeSensors):
    def __init__(self,stage):
        super().__init__(None,stage)
        torch.set_num_threads(1)
        self.checks={}
        self.peak=0
        self.calls=0
    def reset_scene(self,m):
        self.slot={t:int(np.flatnonzero(m.ids==v)[0]) for t,v in TAGS.items()}
        self.original=m.start.copy()
        self.inverse=np.linalg.inv(np.stack([matrix(row) for row in self.original]))
    def shoot(self,x,kind,remove=()):
        initial=np.array_equal(x[:,:4],self.original[:,:4])
        delta=np.eye(4) if initial else matrix(x[0])@self.inverse[0]
        motions={} if initial else {t:matrix(x[j])@self.inverse[j] for t,j in self.slot.items() if t not in remove}
        req=dict(raw=70,offset=OFFSET,delta=delta,allowed=[i for i in TAGS if i not in remove],motions=motions,kind=kind,output=str(self.output))
        self.p.stdin.write(json.dumps(req,default=lambda v:v.tolist())+'\n');self.p.stdin.flush()
        info=self.recv();views=info['views']
        assert info['source_checks']==3 and info['calls']>self.calls
        self.calls=info['calls'];self.peak=max(self.peak,info['reserved'])
        assert all(v['controlled_pixels'][str(t)]==0 for t in remove if t in (4,10) for v in views)
        im=np.load(self.output,allow_pickle=False)
        assert im.shape==(H,3*W,3) and im.dtype==np.uint8
        if initial and not remove:
            key=rgbsha(im);assert self.checks.setdefault(kind,key)==key
            assert sum(v['controlled_pixels']['10'] for v in views)>100
        return im,views
    def smoke(self,m):
        self.reset_scene(m)
        x=m.init()[0]
        s,v=self.shoot(x,'rgb')
        k,_=self.shoot(x,'rgb',[10])
        n,a=self.shoot(x,'native')
        q,_=self.shoot(x,'rgb')
        assert np.array_equal(s,q) and not np.array_equal(s,k) and not np.array_equal(s,n)
        assert all(digest(im.copy())==row['native_rgb_sha'] for im,row in zip(np.hsplit(n,3),v))
        return dict(rgb=rgbsha(s),removed=rgbsha(k),native=rgbsha(n),restore=rgbsha(q),frame=70,changed=int((s!=k).any(axis=2).sum()))
class Batch:
    def __init__(self,cam,seed,kind,guard,folder):
        self.folder=folder;self.kind=kind;self.guard=guard;self.cam=cam
        p=WOS/'inputs/local065.json';hist=p.read_bytes()
        token=int(sha(p)[:8],16);self.m=m=Adaptive(json.loads(hist),seed,token)
        assert m.ego==0 and m.ids.shape==(27,)
        cam.reset_scene(m)
        self.style=np.clip(.32*m.r[:,m.ego,0],-.65,.65)
        cfg=dict(seed=seed,model='online_'+kind+('_guard' if guard else ''),intervention=False,input_sha=sha(p),
            token=token,code_sha=codebase(),noise_sha=digest(m.r),detector=cam.model_hash,
            anchor=70,anchor_only=True,duration_s=8,dt=.1,shape=[N,27,T,4],tag_join={str(k):v for k,v in TAGS.items()},offset=OFFSET,
            checkpoint=SHA,initial_input_sha=cam.checks[kind],threads=torch.get_num_threads())
        self.cfg=cfg
        if (folder/'config.json').exists():assert read(folder/'config.json')==cfg
        else:
            folder.mkdir(exist_ok=False);write(folder/'config.json',cfg)
    def step(self,state,j,t,tracker,driver,save=False):
        img,views=self.cam.shoot(state[j],self.kind)
        imgs=np.hsplit(img,3)
        dets=tracker.update(imgs,predictions(self.cam.net,imgs))
        old=driver.a
        act=driver.act(state[j,0,4],state[j,0,3],dets)
        if act['reason']!='degraded_stop':
            target=act['v_target']
            if act['estimated_m'] is not None:
                target=float(np.clip(.56*(act['estimated_m']-act['target']-self.style[j]),0.,5.))
            driver.a=act['a']=float(np.clip(1.4*(target-state[j,0,4]),max(-4.5,old-.3),min(2.5,old+.3)))
        y=self.m.advance(state,t)
        y[j,0]=visual_step(state[j,0],act)
        assert np.isfinite(y).all()
        if save:
            assert cv2.imwrite(str(self.folder/f'view_{t:03}.png'),img)
        return y,dict(rgb=rgbsha(img),native_fraction=[z['native_fraction'] for z in views],a=act['a'],estimate=act['estimated_m'],
            side=act['near_right'],mode=act['reason'],x=y[j,0,0],speed=y[j,0,4])
    def simulate(self,j):
        path=self.folder/f'episode_{j:02}'
        proof=path.with_suffix('.json')
        if proof.exists():
            row=read(proof);assert sha(path.with_suffix('.npy'))==row['npy_sha'] and row['config_sha']==sha(self.folder/'config.json')
            return row
        start=time.monotonic()
        traj=np.zeros([27,T,4])
        driver=QueueDriver() if self.guard else Driver()
        state=self.m.init();track=Bridge();events=[]
        for t in range(T):
            if t==40 and j==0:
                ck=self.folder/'restart.pkl'
                ck.write_bytes(pickle.dumps((state,track,driver)))
            state,e=self.step(state,j,t,track,driver,j==0)
            traj[:,t]=state[j,:,:4];events.append(e)
        replay=0
        if j==0:
            st,tr,drv=pickle.loads(ck.read_bytes())
            for t in range(40,T):
                st,e=self.step(st,0,t,tr,drv)
                assert events[t]==e and np.array_equal(st[0,:,:4],traj[:,t]),t
                replay+=1
            assert np.array_equal(st,state)
        np.save(path.with_suffix('.npy'),traj)
        info=dict(episode=j,buffer_delta_m=self.style[j],x=float(state[j,0,0]),v=float(state[j,0,4]),
            degraded=sum(e['mode']=='degraded_stop' for e in events),side=sum(e['side'] for e in events))
        row=dict(npy_sha=sha(path.with_suffix('.npy')),events=events,replay=replay,summary=info,
            seconds=time.monotonic()-start,config_sha=sha(self.folder/'config.json'))
        write(proof,row)
        print(self.folder.name,j,round(info['x'],3),info['degraded'],round(row['seconds'],2),self.cam.calls,time.ctime(),flush=True)
        return row
    def run(self):
        records=[self.simulate(j) for j in range(N)]
        elapsed=sum(s['seconds'] for s in records)
        traj=np.stack([np.load(self.folder/f'episode_{i:02}.npy') for i in range(N)])
        unique=len(set(digest(x.astype('float32')) for x in traj))
        assert unique==N and sum(s['replay'] for s in records)==40 and traj.shape==(32,27,80,4)
        samples=[r['summary'] for r in records]
        write(self.folder/'events.json',[r['events'] for r in records])
        np.savez(self.folder/'sample.npz',states=traj,ids=self.m.ids)
        receipt=dict(**self.cfg,resume=False,from_step=0,reads=['local065.json','070.npz','S1_35K_raw070'],trajectory_sha=digest(traj),
            unique_float32=unique,step41_sha=digest(traj[:,:,40]),elapsed_s=elapsed,detector_frames=2600,replayed_triplets=40,
            events_sha=sha(self.folder/'events.json'),samples=samples,renderer_peak_reserved=self.cam.peak)
        write(self.folder/'sample.json',receipt)
        write(self.folder/'done.json',dict(sample=sha(self.folder/'sample.json'),states=sha(self.folder/'sample.npz')))
        return receipt
def acquire(lock):
    print('waiting for shared renderer',os.getpid(),time.ctime(),flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==os.environ["EXPECTED_BOOT_ID"]
    card=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
    assert card.split(',')[0]==os.environ["EXPECTED_GPU_UUID"] and int(card.split(',')[-1])>24000
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    return card
def main():
    os.chdir(HERE)
    with (R/'queue/gpu.lock').open('r') as lock,tempfile.TemporaryDirectory(dir=HERE) as stage:
        gpu=acquire(lock);print('GPU',gpu,time.ctime(),flush=True)
        cam=Camera(Path(stage))
        try:
            h=WOS/'inputs/local065.json';m=Adaptive(read(h),113,int(sha(h)[:8],16))
            probe=cam.smoke(m)
            proof=ROOT/'online_gate.json'
            config=dict(gpu=gpu.split(',')[0],probe=probe,code=codebase(),history=sha(h))
            methods={'eng_rgb113':(113,'rgb',False),'live_rgb17':(17,'rgb',False),
                'live_rgb_guard17':(17,'rgb',True),'live_native17':(17,'native',False),'live_native_guard17':(17,'native',True)}
            for name in sys.argv[1:]:
                smoke=name=='eng_rgb113'
                if not smoke:
                    gate=read(proof);assert gate['config']==config and gate['seconds']>=600 and gate['validator']
                batch=Batch(cam,*methods[name],ROOT/name)
                receipt=batch.run()
                if smoke:
                    assert receipt['elapsed_s']>=600
                    subprocess.run(['bash','vision.sh','cases_live',name],cwd=WOS,check=True)
                    score=read(WOS/f'cases_live/vision/{name}/score.json')
                    assert score['validator_pass'] and score['n_joint']==32 and score['vision_audit']['equal_float32']
                    write(proof,dict(config=config,seconds=receipt['elapsed_s'],score_sha=sha(WOS/f'cases_live/vision/{name}/score.json'),
                        validator=True,replay=40,peak_reserved=cam.peak,training_updates=0))
            print('complete',cam.calls,cam.peak,cam.checks,time.ctime(),flush=True)
        finally:cam.close()
if __name__=='__main__':main()
