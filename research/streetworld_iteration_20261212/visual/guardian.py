"""Monocular low-speed queue filter. Dead reckon the last range under a stopped-leader hypothesis.
A smaller gap is accepted immediately. A larger apparent gap requires recent consistent visual support.
"""
from driver import Driver
class QueueDriver(Driver):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.last_v=None;self.bound=None
    def act(self,speed,yaw,detections,healthy=True):
        a0=self.a
        act=super().act(speed,yaw,detections,healthy)
        if self.last_v is not None and self.bound is not None:
            self.bound=max(0.,self.bound-.05*(speed+self.last_v))
        self.last_v=speed
        if not healthy:return act
        if act['estimated_m'] is not None and self.misses==0:
            z=act['estimated_m']
            if self.bound is None or z<self.bound:self.bound=z
            elif z-self.bound<.8:self.bound+=.06*(z-self.bound)
        if self.bound is None or act['reason']=='degraded_stop':return act
        v=min(5.,max(0.,.56*(self.bound-act['target'])))
        self.a=min(a0+.3,max(a0-.3,min(2.5,max(-4.5,1.4*(v-speed)))))
        return dict(act,visual_estimate=act['estimated_m'],estimated_m=self.bound,v_target=v,a=self.a)
