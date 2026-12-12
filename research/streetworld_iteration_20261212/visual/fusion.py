"""Compose geometry-aware appearances, causal visual tracking, queue restart and NPC yielding.
The observation stage sees the current geometry. The detector and actuator never receive it.
"""
from cpu_live import *
sys.path[:0]=[str(ROOT.parent/'pose_pair'),str(ROOT.parent/'negative_render')]
from surface import sample
from rgb_visibility import Visibility
from release import Release
from crossing import start_queue

class SurfaceSensor(Sensor):
    def draw(self,f,D,motions,remove):
        target,z,o=super().draw(f,D,motions,remove)
        f.capture=(target,z,o,D,motions)
        return target,z,o
    def shoot(self,x,kind,remove=()):
        if kind!='surface':return super().shoot(x,kind,remove)
        im,views=super().shoot(x,'rgb',remove)
        result=[]
        for f,(_,z0,o0),pic in zip(self.rig,self.source,np.hsplit(im,3)):
            target,z,o,D,motions=f.capture
            B=np.eye(4);B[:3,:3]=f.A
            L=B@np.linalg.inv(f.T);R=D@np.linalg.inv(L)
            mats=np.repeat((L@R)[None,:3,:],32,axis=0)
            for tag,q in motions.items():mats[tag]=(L@np.linalg.inv(q)@R)[:3]
            u,v,d=self.uvd
            lib.sample(W*H,*map(vp,(mats,z,o,u,v,d)))
            def get(q):return cv2.remap(q,u,v,cv2.INTER_NEAREST)
            mask=(u>=0)&(u<W-1)&(v>=0)&(v<H-1)&(d>.2)&(get(o0)==o)&(np.abs(d-get(z0))<.28+.06*d)
            out=sample(f.k,target,pic,z,o,u,v,d,mask,z0)
            assert np.array_equal(out[~mask],target[~mask])
            result.append(out)
        return np.hstack(result),views
def sources():
    return {p.name:sha(p) for p in [ROOT/'fusion.py',ROOT/'queue_test.py',ROOT/'crossing.py',ROOT/'release.py',
             ROOT.parent/'pose_pair/surface.py',*(ROOT.parent/'negative_render'/q for q in ('rgb_guard.py','rgb_extra.py','rgb_visibility.py'))]}
class Observer:
    def __init__(self,cam,style):self.style=style;self.cam=cam
    def reset_scene(self,m):self.cam.reset_scene(m);self.slot=self.cam.slot
    def shoot(self,x,kind):
        assert kind=='rgb'
        return self.cam.shoot(x,self.style)
    @property
    def net(self):return self.cam.net
def main():
    import queue_test as trial
    trial.scenarios=start_queue
    cfg=sources()
    sensor=SurfaceSensor()
    for f in sensor.rig:f.threads=int(os.environ.get('TEST_THREADS','4'))
    for job in sys.argv[1:]:
        seed,scene,style,track=job.split('_')
        assert style in ('rgb','native','surface') and track in ('bridge','visibility')
        trial.Bridge=Visibility if track=='visibility' else Bridge
        destination=ROOT/'fusion'/f'{style}_{track}'
        folder=destination/f'{seed}_{scene}_adapt'
        assert not (folder/'out.json').exists()
        assert sources()==cfg
        print(job,time.ctime(),flush=True)
        trial.test(Observer(sensor,style),int(seed),scene,'adapt',destination)
        write(folder/'version.json',dict(files=cfg,source=identities(),job=job,summary=sha(folder/'out.json')))
if __name__=='__main__':main()
