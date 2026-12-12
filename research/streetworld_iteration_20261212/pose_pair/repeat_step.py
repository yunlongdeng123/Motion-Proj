"""Independent direct replay through visual.live_joint.Batch.step, without feedback."""
from images import *
import cpu_live as live
import sys
from types import SimpleNamespace
class Camera:
    def __init__(self,net):self.net=net
    def shoot(self,_state,kind):
        im=images(self.raw,kind)
        return np.hstack(im),[dict(native_fraction=None)]*3
class FixedState:
    def advance(self,state,t):return state.copy()
def main():
    geometry,_=setup()
    detector=live.Sensors();live.torch.set_num_threads(2)
    t=time.monotonic()
    class Grounded(live.QueueDriver):
        def act(self,*args,**kwargs):
            r=super().act(*args,**kwargs);self.prev=r
            return r
    check={}
    for mode in sys.argv[1:]:
        cam=Camera(detector.net)
        adapter=SimpleNamespace(cam=cam,kind=mode,m=FixedState(),style=np.zeros(1))
        tracker=live.Bridge();driver=Grounded()
        rows=read(W/'observations'/(mode+'.json'))['data']
        output=read(W/'tmp'/(('actions2' if mode in ('surface','interior') else 'actions')+'_detail.json'))['guarded'][mode]['actions']
        events=[]
        for j,i in enumerate(Q):
            cam.raw=i
            state=np.zeros((1,1,8));state[0,0,3:5]=[geometry[i]['yaw'],geometry[i]['speed']]
            step,event=live.Batch.step(adapter,state,0,j,tracker,driver,False)
            ref=output[j]
            assert event['rgb']==rows[j]['sha']
            for key,field in [('a','a'),('estimate','estimated_m'),('speed','v_next'),('side','near_right'),('mode','reason')]:
                assert event[key]==ref[field],(mode,j,key,event[key],ref[field])
            assert driver.prev['steer']==ref['steer']
            events.append(event)
        check[mode]=dict(forwards=len(events),state_reset=True,exact=True)
        print(mode,time.monotonic()-t,flush=True)
    assert not live.torch.cuda.is_initialized()
    write(W/'repeat_step.json',dict(cases=check,source_sha=sha(V/'live_joint.py'),model=detector.model_hash))
if __name__=='__main__':main()
