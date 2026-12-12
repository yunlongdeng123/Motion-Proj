"""A causal confirmation rule for clipped detections, using only RGB and detector proposals."""
import numpy as np
from rgb_guard import RGBGuard,changes,edge,motion,ov


def covered(a,b):
    x=np.asarray(a["xyxy"])
    y=np.asarray(b["xyxy"])
    area=np.minimum((x[2:]-x[:2]).prod(),(y[2:]-y[:2]).prod())
    common=np.maximum(0,np.minimum(x[2:],y[2:])-np.maximum(x[:2],y[:2])).prod()
    return float(common/max(1.,area))


class ExtraGuard(RGBGuard):
    def __init__(self,mode="extra"):
        super().__init__(mode)

    def accept(self,old,new,p,d,flow):
        if flow is not None:return super().accept(old,new,p,d,flow)
        # Reliable frame-level detections can survive a sparse flow failure when
        # local motion-compensated color remains similar across both regions.
        score=d["score"]
        if d["via"]!="detect" or score is None or score<.65:
            return False,dict(reason="no_flow")
        tests=[]
        for shift in ((0,0),(-6,0),(6,0)):
            m=changes(old,new,p["xyxy"],shift)
            if m:tests.append(m)
        if not tests:return False,dict(reason="insufficient")
        m=min(tests,key=lambda v:v["q80"])
        return m["q80"]<15 and m["changed"]<.12,dict(m,recovery="strong")

    def update(self,imgs,pool):
        prev=self.hist
        old=self.prev_rgb
        gray=self.images
        kept=super().update(imgs,pool)
        if not prev or self.mode=="extra_strong":return kept
        # A newly detected lower fragment may lie inside a much larger previous
        # box despite a low union IoU. Demand independent consistency on both
        # rectangles before accepting its current measured box. Never invent boxes.
        for d in sorted(pool,key=lambda it:-it["score"]):
            if not .30<=d["score"]<.50 or not edge(d):continue
            k=d["cam"]
            if any(o["cam"]==k and edge(o) and covered(o,d)>.45 for o in kept):continue
            priors=[p for p in prev if p["cam"]==k and edge(p) and .12<ov(p,d)<=.35 and covered(p,d)>.7]
            if not priors:continue
            p=max(priors,key=lambda t:covered(t,d))
            flow=motion(gray[k],self.images[k],p)
            if not flow or covered(flow,d)<.7:continue
            a=changes(old[k],imgs[k],p["xyxy"],flow["shift"])
            assert flow["shift"] is not None
            reverse=[-v for v in flow["shift"]]
            b=changes(imgs[k],old[k],d["xyxy"],reverse)
            if not a or not b:continue
            ok=all(v["q80"]<10 and v["changed"]<.05 and v["longest"]<2 for v in (a,b))
            self.audit.append(dict(cam=int(k),predicted=d["xyxy"],previous=p["xyxy"],accepted=ok,
                                   via="partial",confidence=d["score"],data=dict(before=a,after=b)))
            if ok:kept.append(dict(d,age=0,via="partial"))
        self.hist=kept
        return kept
