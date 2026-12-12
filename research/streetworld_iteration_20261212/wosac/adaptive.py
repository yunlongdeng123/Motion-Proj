"""Second iteration. Retain observed braking and space for a queue, then decay to IDM."""
import numpy as np
from idm import IDM
from dynamics import DT


class Adaptive(IDM):
    def __init__(self,d,seed,token):
        super().__init__(d,seed,token)
        # Confidence in stopping comes from observed braking and a slow leader within
        # the observer's braking horizon. It is never a future stop/traffic annotation.
        gap,v_lead = self.lead(self.init())
        closing = np.maximum(0.,self.v0-v_lead)
        ratio = (self.v0*.9+closing**2/4.+9.)/np.maximum(1.,gap)
        slowing = np.clip((-self.a0-.35)/.95,0.,1.)
        self.confidence = slowing*np.clip(ratio,0.,1.)*self.car
        self.memory = np.clip(1.5+.26*self.r[:,:,6],.75,2.3)
        self.clearance += 1.4*self.confidence
        self.headway += .17*self.confidence

    def longitudinal(self,x,t,gap,lead_v):
        a = super().longitudinal(x,t,gap,lead_v)
        weight = self.confidence * np.exp(-t*DT/self.memory)
        # Preserve prior braking only when it is stronger than the current nominal
        # request. A newly detected hazard can still increase braking immediately.
        return a + weight*np.minimum(0.,self.a0-a)
