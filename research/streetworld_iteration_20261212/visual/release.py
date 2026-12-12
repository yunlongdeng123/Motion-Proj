"""Visual queue release using recent apparent motion, capped range increments and hysteresis."""
from guardian import QueueDriver
from driver import clip,median
class Release(QueueDriver):
    def __init__(self):
        super().__init__()
        self.samples=[];self.active=False
    def act(self,speed,yaw,detections,healthy=True):
        old=self.a
        act=super().act(speed,yaw,detections,healthy)
        raw=act.get('visual_estimate')
        if not healthy or raw is None or self.misses or self.bound is None:
            self.samples.clear();self.active=False
            return act
        self.samples=(self.samples+[raw])[-8:]
        z=self.samples
        if len(z)<8:return act
        d=median(z[-3:])-median(z[:3])
        if not self.active:
            # First confirm the release while crawling. Discontinuous detections do not qualify.
            self.active=(speed<.65 and .38<d<1.8 and max(abs(x-y) for x,y in zip(z,z[1:]))<1.
                         and raw>self.bound+.55)
        if self.active and (d<-.5 or raw-self.bound<.2):self.active=False
        if self.active:
            self.bound+=clip((median(z[-3:])-self.bound-.1)*.30,0.,.24)
            target=clip((self.bound-act['target'])*.56,0.,5.)
            self.a=clip(1.4*(target-speed),max(-4.5,old-.3),min(2.5,old+.3))
            return dict(act,estimated_m=self.bound,a=self.a,v_target=target,reason='release')
        return act
