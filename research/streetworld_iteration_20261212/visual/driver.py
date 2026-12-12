"""Frozen low-speed queue controller. Inputs are camera detections, own speed and a route heading.
The longitudinal clearance is a monocular estimate relative to the front bumper.
No scenario track, logged actor velocity, ground truth distance or projected identity enters this function.
"""
from math import remainder,pi
from statistics import median
def clip(x,a,b):return min(max(x,a),b)
def side_box(d):
    x,y,r,b=d['xyxy']
    return d['cam']==2 and r-x>=.4*416 and b>=235 and y>120
class Driver:
    def __init__(self,safe=True):
        self.safe=safe
        self.a=0.
        self.z=[]
        self.misses=0
        self.last_steer=0.
    def act(self,speed,yaw,detections,healthy=True):
        side=any(side_box(d) for d in detections)
        leads=[]
        for d in detections:
            x,y,r,b=d['xyxy']
            if d['cam']==1 and x<207<r and b>164 and abs(.5*(x+r)-207)<.35*(r-x) and r-x>24:
                leads.append((r-x,d['score']))
        width=max(leads)[0] if leads else None
        est=451.034*1.90/width-2.48 if width else None
        self.misses=0 if est is not None else self.misses+1
        if est is not None:self.z.append(est)
        self.z=self.z[-3:]
        gap=median(self.z) if self.z and self.misses<=2 else None
        # Queue driving. A nearby right-hand car calls for a larger merge buffer.
        target=3.60+(.70 if side else 0.)
        desired=clip((gap-target)*.56,0,5.) if gap is not None else 5.
        reason='buffer_right' if side else 'follow'
        raw=clip(1.4*(desired-speed),-4.5,2.5)
        if self.safe and (not healthy or self.misses>2):
            raw=-3.5 if speed>.1 else 0.
            reason='degraded_stop'
        a=clip(raw,self.a-.30,self.a+.30)
        steer=clip(.65*remainder(.004-yaw,2*pi),self.last_steer-.045,self.last_steer+.045)
        self.last_steer=steer
        self.a=a
        return dict(a=a,steer=steer,reason=reason,near_right=side,width=width,estimated_m=gap,target=target,v_target=desired)
