"""32 x 80 feedback with a frozen image/depth anchor. Keep frames, checkpoints and tensors on the server.
This is a development adaptation, since the 35K and ReCam anchor embed offline reconstruction priors.
"""
from bridge_flow import *
from driver import Driver
import math,pickle,time,hashlib
WOS=ROOT.parent/'wosac'
sys.path.insert(0,str(WOS))
from adaptive import Adaptive
from dynamics import N,T
# Owner joins from the raw070 roster. These are not necessarily equal to numeric actor IDs.
TAGS={2:34,3:3,4:4,8:8,10:10,11:33,12:36,13:35,14:29,18:18,20:42,21:24,24:38}
def matrix(row):
    x,y,z,yaw=row[:4]
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,z],[0,0,0,1.]])
def visual_step(x,act):
    x=x.copy()
    v=x[4];steer=act['steer'];a=act['a']
    vn=max(0.,v+.1*a)
    ds=.5*(v+vn)*(.1 if v+.1*a>=0 else -v/a)
    h=x[3];k=math.tan(steer)/2.8;end=h+ds*k;r=1.458
    x[0]+=(ds*math.cos(h) if abs(k)<1.e-8 else (math.sin(end)-math.sin(h))/k)+r*(math.cos(end)-math.cos(h))
    x[1]+=(ds*math.sin(h) if abs(k)<1.e-8 else (math.cos(h)-math.cos(end))/k)+r*(math.sin(end)-math.sin(h))
    x[3:]=[end,vn,(vn-v)*10,(end-h)*10,x[7]+ds]
    return x
class Render:
    def __init__(self,m,kind):
        self.ego=m.ego;self.tags={t:int(np.flatnonzero(m.ids==o)[0]) for t,o in TAGS.items()}
        self.original=np.stack([np.linalg.inv(matrix(s)) for s in m.start])
        self.views=[]
        with np.load(HERE/'cache/070.npz',allow_pickle=False) as a:
            for k in range(3):
                im,z,tag,K,C=[a[n+str(k)] for n in (kind,'z','tag','K','T')]
                self.views.append((im,z,tag,K,C))
    def frame(self,x):
        motions={t:matrix(x[j])@self.original[j] for t,j in self.tags.items()}
        D=matrix(x[self.ego])@self.original[self.ego]
        imgs=[];holes=[]
        for im,z,tag,K,C in self.views:
            I=np.linalg.inv(D@C)
            mat=np.repeat((I@C)[None],256,axis=0)
            for t,q in motions.items():mat[t]=I@q@C
            rgb,fill=synth(im,z,tag,mat,K)
            imgs.append(rgb);holes.append(fill)
        return imgs,holes

def run(kind,seed,name):
    assert kind in ('native','rgb')
    folder=ROOT/name;folder.mkdir(exist_ok=False)
    sensor=Sensors();torch.set_num_threads(int(os.environ.get('JOINT_THREADS','1')))
    inp=WOS/'inputs/local065.json'
    hist=inp.read_bytes();token=int(sha(inp)[:8],16)
    m=Adaptive(json.loads(hist),seed,token)
    assert m.ego==0 and m.ids.shape==(27,)
    r=Render(m,kind)
    env=[ROOT/x for x in ['joint.py','continuity.py','perception.py','driver.py','bridge_flow.py']]+[WOS/x for x in ['adaptive.py','idm.py','dynamics.py']]+[HERE/x for x in ['project.so','sensors.py','cache/070.npz']]
    code={str(p.relative_to(p.parents[1])):sha(p) for p in env}
    config=dict(seed=seed,model=kind+'_visual',intervention=False,input_sha=sha(inp),token=token,
        code_sha=code,noise_sha=hashlib.sha256(m.r.tobytes()).hexdigest(),detector=sensor.model_hash,
        anchor=70,anchor_only=True,duration_s=8,dt=.1,shape=[N,27,T,4],tag_join=TAGS)
    write(folder/'config.json',config)
    # No further scene or evaluation files may enter the rollout.
    def protect(event,args):
        if event!='open' or isinstance(args[0],int):return
        p=Path(args[0]).resolve()
        if p.is_relative_to(folder) or str(p).startswith(('/usr/','/dev/','/proc/')):return
        if p.suffix in ('.py','.pyc','.so','.pyi'):return
        raise PermissionError(str(p))
    sys.addaudithook(protect)
    style=np.clip(.32*m.r[:,m.ego,0],-.65,.65)
    x0=m.init()
    states=np.zeros([N,27,T,4]);telemetry=[];samples=[];replay=[];checks=[];fwd=0
    start=time.monotonic()
    def step(state,t,j,tracker,driver):
        nonlocal fwd
        imgs,fill=r.frame(state[j])
        digest=rgbsha(np.hstack(imgs));fwd+=1
        if t==0:assert all(np.array_equal(a,b[0]) for a,b in zip(imgs,r.views)) and max(fill)==0
        ds=tracker.update(imgs,predictions(sensor.net,imgs))
        act=driver.act(state[j,0,4],state[j,0,3],ds)
        if act['reason']!='degraded_stop':
            # Persistent comfort buffer, sampled once per driver and shared between the two rendering arms.
            target=act['v_target']
            if act['estimated_m'] is not None:
                target=float(np.clip(.56*(act['estimated_m']-act['target']-style[j]),0.,5.))
            old=driver.prev_a
            driver.a=act['a']=float(np.clip(1.4*(target-state[j,0,4]),max(-4.5,old-.3),min(2.5,old+.3)))
        driver.prev_a=act['a']
        y=m.advance(state,t)
        y[j,0]=visual_step(state[j,0],act)
        return y,dict(rgb=digest,front_fill=fill[1],right_fill=fill[2],a=act['a'],estimate=act['estimated_m'],side=act['near_right'],mode=act['reason'],x=y[j,0,0],speed=y[j,0,4])
    for j in range(N):
        # The traffic model is vectorized. At this pass only the selected row's ego is overridden.
        state=x0.copy();tracker=Bridge();driver=Driver();driver.prev_a=0.;events=[]
        for t in range(T):
            if j==0 and t==40:
                ck=folder/'restart.pkl'
                ck.write_bytes(pickle.dumps((state,tracker,driver)))
            state,event=step(state,t,j,tracker,driver)
            assert np.isfinite(state).all()
            states[j,:,t]=state[j,:,:4];events.append(event)
        if j==0:
            st,tr,drv=pickle.loads(ck.read_bytes())
            for t in range(40,T):
                st,event=step(st,t,j,tr,drv)
                assert event==events[t] and np.array_equal(st[j,:,:4],states[j,:,t])
                replay.append(event['rgb'])
            assert np.array_equal(st,state)
        telemetry.append(events)
        samples.append(dict(episode=j,buffer_delta_m=style[j],x=float(state[j,0,0]),v=float(state[j,0,4]),
            degraded=sum(e['mode']=='degraded_stop' for e in events),side=sum(e['side'] for e in events)))
        write(folder/'progress.json',dict(samples=samples,wall_s=time.monotonic()-start))
        print(kind,seed,j,round(samples[-1]['x'],2),samples[-1]['degraded'],round(time.monotonic()-start,2),flush=True)
    assert len(replay)==40
    digests=[hashlib.sha256(q.astype('float32').tobytes()).hexdigest() for q in states]
    assert len(set(digests))==32
    np.savez(folder/'sample.npz',states=states,ids=m.ids)
    write(folder/'events.json',telemetry)
    receipt=dict(**config,resume=False,from_step=0,reads=['local065.json','070.npz'],trajectory_sha=hashlib.sha256(states.tobytes()).hexdigest(),
        unique_float32=len(set(digests)),step41_sha=hashlib.sha256(states[:,:,40].tobytes()).hexdigest(),
        elapsed_s=time.monotonic()-start,detector_frames=fwd,replayed_triplets=len(replay),events_sha=sha(folder/'events.json'),samples=samples)
    write(folder/'sample.json',receipt)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
